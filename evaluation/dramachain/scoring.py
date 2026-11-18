"""聚合与评分：L2 → L1 → overall（代码侧重算分，不采信模型自报 overall）。

规则：
  - loss_mask / score=None 的维度不计入任何聚合；
  - 聚合不取简单平均，而用「短板惩罚聚合」(short-board blend)：
      agg = (1-λ)·加权均值 + λ·最差维度分
    使一两个差维度显著拉低整体（木桶效应），避免平均把差维度稀释导致总分偏高。
    λ 由 DRAMACHAIN_AGG_LAMBDA 调（默认 0）：λ=0 退回纯平均、λ=1 退回纯取最差。
  - gate 维度（I-A1 / V-A1 技术质量）不达标 → 压制其所在 L1 上限（门控）；
  - 对抗校验：一致性维度(C1)极高但人景融合度/非贴图(C5)极低 → 一致性打折并告警；
  - overall = 全维度短板惩罚聚合（按轴权重加权）；influence_priority = 拖后腿的轴优先。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dramachain.contract import DimResult, Verdict

# 轴权重（F 输入遵循 / C 内部一致 在短剧里更关键，可调）
AXIS_WEIGHTS = {"Q": 1.0, "F": 1.3, "C": 1.2, "P": 1.0, "E": 0.9}

# gate 维度：不达标(<3)压制其 L1 上限
GATE_DIMS = {"I-A1", "V-A1"}
GATE_FAIL_CAP = 2

# 对抗对：一致性维度 vs 人景融合度/非贴图（同一 L1 内）
ADVERSARIAL_PAIRS = {"V-C1": "V-C5", "MV-C1": "MV-C5", "I-D1": "I-D2", "MI-D1": "MI-D2"}


def _env_float(name: str, default: float) -> float:
    try:
        v = os.environ.get(name)
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


# 短板惩罚系数 λ：整体分向「最差维度」倾斜的程度。全阶段默认 0——纯加权平均、不做短板惩罚。
# 各阶段维度都多、逐维波动大，木桶效应会过度放大个别差维度，λ>0 会系统性压低整体分。
# 需要时用环境变量 DRAMACHAIN_AGG_LAMBDA 改全局默认，或用 reaggregate_verdict 按给定 λ 重算已有结果。
_AGG_LAMBDA = min(1.0, max(0.0, _env_float("DRAMACHAIN_AGG_LAMBDA", 0.0)))


def stage_default_lambda(stage: Optional[str]) -> float:
    """该阶段的默认短板惩罚系数：全阶段统一为 _AGG_LAMBDA（默认 0），不按阶段区分。"""
    return _AGG_LAMBDA


def _avg(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _penalized(scores: Sequence[float], weights: Optional[Sequence[float]] = None,
               lam: Optional[float] = None) -> Optional[float]:
    """短板惩罚聚合：agg = (1-λ)·加权均值 + λ·最差维度分。

    - 最差维度直接拉低整体（木桶效应）；多个差维度还会经均值项叠加而更低。
    - lam=0 → 纯加权平均；lam=1 → 纯取最差。返回浮点（未取整）。
    """
    xs = [float(s) for s in scores]
    if not xs:
        return None
    lam = _AGG_LAMBDA if lam is None else lam
    if weights is None:
        weights = [1.0] * len(xs)
    wsum = sum(weights) or 1.0
    mean = sum(x * w for x, w in zip(xs, weights)) / wsum
    return (1.0 - lam) * mean + lam * min(xs)


def parse_verdict(sample, dim_results: List[Tuple[Dict[str, Any], DimResult]],
                  masked: List[Dict[str, Any]]) -> Verdict:
    lam = stage_default_lambda(getattr(sample, "stage", None))   # 默认 0（纯加权平均）
    # 按 L1 分组
    l1_groups: Dict[str, Dict[str, Any]] = {}
    score_by_key: Dict[str, int] = {}
    for d, r in dim_results:
        if r.score is not None:
            score_by_key[r.k] = r.score
        l1 = d["l1_key"]
        g = l1_groups.setdefault(l1, {"l1_name": d["l1_name"], "axis": d["axis"], "L2": {}})
        g["L2"][r.k] = r

    # 对抗校验：一致性极高(>=5)但人景融合度/非贴图极低(<=2) → 一致性打 1 折标记
    # 档位按 round() 后的分数判定，整数分不受影响
    adversarial_flags: List[str] = []
    for cons_k, var_k in ADVERSARIAL_PAIRS.items():
        cons, var = score_by_key.get(cons_k), score_by_key.get(var_k, 5)
        if cons is not None and round(cons) == 5 and round(var) <= 2:
            r = _find(dim_results, cons_k)
            if r is not None:
                r.score = max(3, (r.score or 5) - 2)
                r.tags = list(set(r.tags + ["疑似刷一致性(静止贴图)"]))
                r.reason += " ⚠对抗校验：人景融合度(非贴图)过低，一致性分下调。"
                score_by_key[cons_k] = r.score
                adversarial_flags.append(cons_k)

    # 计算每个 L1 分（短板惩罚聚合 + gate clamp）
    dims_out: Dict[str, Any] = {}
    for l1_key, g in l1_groups.items():
        l2_scores = [r.score for r in g["L2"].values() if r.score is not None and not r.loss_mask]
        l1_raw = _penalized([float(s) for s in l2_scores], lam=lam) if l2_scores else None
        l1_score = round(l1_raw) if l1_raw is not None else None
        # gate 门控（同样按 round() 后的档位判定）
        for gk in GATE_DIMS:
            if gk in g["L2"] and round(g["L2"][gk].score or 5) < 3 and l1_score is not None:
                l1_score = min(l1_score, GATE_FAIL_CAP)
        dims_out[l1_key] = {
            "l1_name": g["l1_name"], "axis": g["axis"], "L1_score": l1_score,
            "L1_score_raw": round(l1_raw, 3) if l1_raw is not None else None,
            "L2": {k: _dim_to_dict(r) for k, r in g["L2"].items()},
        }

    # loss_mask 维度也写入（N/A）
    for m in masked:
        l1_key = m["l1_key"]
        slot = dims_out.setdefault(l1_key, {"l1_name": m["l1_name"], "axis": m["axis"],
                                            "L1_score": None, "L2": {}})
        slot["L2"][m["k"]] = {"k": m["k"], "name": m["name"], "axis": m["axis"],
                              "tier": m.get("tier"), "score": None, "loss_mask": True,
                              "reason": m.get("reason") or "范式/对话门控 → N/A"}

    overall = _overall(dim_results, lam=lam)
    overall["adversarial_flags"] = adversarial_flags
    overall["needs_human"] = [r.k for _, r in dim_results if r.needs_human]
    return Verdict(dims=dims_out, overall=overall)


def _overall(dim_results: List[Tuple[Dict[str, Any], DimResult]],
             lam: Optional[float] = None) -> Dict[str, Any]:
    lam = _AGG_LAMBDA if lam is None else lam
    # 收集所有有效维度分（附轴），供轴内与全局短板惩罚聚合
    scored: List[Tuple[str, float]] = [
        (r.axis, float(r.score)) for _, r in dim_results
        if r.score is not None and not r.loss_mask]

    by_axis: Dict[str, List[float]] = {}
    for ax, s in scored:
        by_axis.setdefault(ax, []).append(s)
    # 轴内也用短板惩罚聚合（轴内某维度差 → 拉低该轴分）
    axis_scores = {ax: round(_penalized(v, lam=lam), 3) for ax, v in by_axis.items()}

    # 总分：直接对全部维度做短板惩罚聚合（按各维度所属轴的权重加权），
    # 使个别差维度直接拖低总分，而非被轴内/跨轴两级平均稀释。
    if scored:
        vals = [s for _, s in scored]
        weights = [AXIS_WEIGHTS.get(ax, 1.0) for ax, _ in scored]
        overall_raw = _penalized(vals, weights, lam=lam)
        overall_score = round(overall_raw) if overall_raw is not None else None
        overall_mean = round(_avg(vals), 2)          # 全维度简单均分（不加权、不惩罚），2 位小数参考值
    else:
        overall_raw = None
        overall_score = None
        overall_mean = None

    # influence_priority：分越低越靠前（最拖后腿的轴）
    ranked = sorted(axis_scores.items(), key=lambda kv: kv[1])
    influence = [{"rank": i + 1, "axis": ax, "axis_score": sc}
                 for i, (ax, sc) in enumerate(ranked)]
    return {"score": overall_score,
            "score_raw": round(overall_raw, 3) if overall_raw is not None else None,
            "score_mean": overall_mean,
            "axis_scores": axis_scores, "influence_priority": influence,
            "agg": {"method": "shortboard_blend(mean+min)", "lambda": lam}}


def reaggregate_verdict(verdict: Dict[str, Any], lam: Optional[float] = None,
                        stage: Optional[str] = None) -> bool:
    """据已存 L2 分、用给定 λ 就地重算 verdict 的 L1_score/L1_score_raw 与 overall。

    不重调任何模型，纯据已有子维度分做短板惩罚聚合（与 parse_verdict/_overall 同口径）。
    lam=None → 用默认 λ（stage_default_lambda，即 _AGG_LAMBDA，默认 0）；
    否则 clamp 到 [0,1]。返回是否有改动。多模型合并（pipeline.merge_reviews）与按新 λ 重算已有结果
    都复用这一份聚合实现。overall 里 adversarial_flags/needs_human 等字段（评测期写入、与 λ 无关）
    不受影响。"""
    lam = stage_default_lambda(stage) if lam is None else min(1.0, max(0.0, float(lam)))
    dims = verdict.get("dims") or {}
    if not dims:
        return False
    changed = False
    scored: List[Tuple[str, float]] = []
    for l1 in dims.values():
        l2 = l1.get("L2") or {}
        l2_scores = [d.get("score") for d in l2.values()
                     if d.get("score") is not None and not d.get("loss_mask")]
        raw = _penalized([float(s) for s in l2_scores], lam=lam) if l2_scores else None
        new_l1 = round(raw) if raw is not None else None
        for gk in GATE_DIMS:                                  # gate 门控：技术质量 round() 后 <3 压 L1 上限
            g = l2.get(gk)
            if g is not None and round(g.get("score") or 5) < 3 and new_l1 is not None:
                new_l1 = min(new_l1, GATE_FAIL_CAP)
        new_raw = round(raw, 3) if raw is not None else None
        if l1.get("L1_score") != new_l1 or l1.get("L1_score_raw") != new_raw:
            changed = True
        l1["L1_score"], l1["L1_score_raw"] = new_l1, new_raw
        for d in l2.values():
            if d.get("score") is not None and not d.get("loss_mask"):
                scored.append((d.get("axis") or l1.get("axis"), float(d["score"])))

    overall = verdict.setdefault("overall", {})
    by_axis: Dict[str, List[float]] = {}
    for ax, s in scored:
        by_axis.setdefault(ax, []).append(s)
    axis_scores = {ax: round(_penalized(v, lam=lam), 3) for ax, v in by_axis.items()}
    if scored:
        vals = [s for _, s in scored]
        weights = [AXIS_WEIGHTS.get(ax, 1.0) for ax, _ in scored]
        oraw = _penalized(vals, weights, lam=lam)
        oscore = round(oraw) if oraw is not None else None
        omean = round(_avg(vals), 2)                  # 全维度简单均分（不加权、不惩罚），2 位小数参考值
    else:
        oraw = oscore = omean = None
    ranked = sorted(axis_scores.items(), key=lambda kv: kv[1])
    influence = [{"rank": i + 1, "axis": ax, "axis_score": sc}
                 for i, (ax, sc) in enumerate(ranked)]
    # 「有改动」必须把未取整的分与生效 λ 都算上：λ 变化常常只动小数位、取整后的分不变，
    # 若只比取整分就会返回 False，调用方跳过写回，文件里留着旧 λ 下的 score_raw/axis_scores/agg.lambda。
    new_overall = {
        "score": oscore,
        "score_raw": round(oraw, 3) if oraw is not None else None,
        "score_mean": omean,
        "axis_scores": axis_scores,
        "influence_priority": influence,
        "agg": {"method": "shortboard_blend(mean+min)", "lambda": lam},
    }
    if any(overall.get(k) != v for k, v in new_overall.items()):
        changed = True
    overall.update(new_overall)
    return changed


def _find(dim_results, key):
    for _, r in dim_results:
        if r.k == key:
            return r
    return None


def _dim_to_dict(r: DimResult) -> Dict[str, Any]:
    from dramachain.contract import to_jsonable
    return to_jsonable(r)

"""批量评测：读 JSONL → 按模式评测 → 按短剧与子任务落盘。

产物：
  <out>/<drama_id>/subtasks/<stage>__<scope>__<video_model>/result.jsonl
  <out>/<drama_id>/subtasks/<stage>__<scope>__<video_model>/summary.json
  <out>/index.json
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from dramachain import mediaref, scoring
from dramachain.agents.master import review_sample
from dramachain.contract import Review, Sample, failed_dims_error, result_record
from dramachain.judges import get_judge

MODES = ("agentic", "mock")
STAGE_DEFAULT_MODELS: Dict[str, List[str]] = {
    "storyboard": ["gpt-5.6-sol"],
    "image": ["doubao-seed-2.1-pro"],
    "video": ["gemini-3.1-pro-preview"],
    "episode": ["gemini-3.1-pro-preview"],
}
_MEDIA_EXT = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".png", ".jpg", ".jpeg", ".webp",
              ".bmp", ".gif", ".wav", ".mp3", ".m4a", ".flac")


def _resolve_media(obj: Any, base: str) -> Any:
    """把相对媒体路径解析成绝对路径（相对输入文件所在目录）；URL、data URI、绝对路径与找不到的文件不动。"""
    if isinstance(obj, dict):
        return {k: _resolve_media(v, base) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_media(v, base) for v in obj]
    local = mediaref.local_path(obj)
    if local is not None and not os.path.isabs(local) and local.lower().endswith(_MEDIA_EXT):
        cand = os.path.normpath(os.path.join(base, local))
        if os.path.exists(cand):
            return cand
    return obj


def load_samples(path: str) -> List[Sample]:
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".json"):
            data = json.load(f)
            rows = data if isinstance(data, list) else data.get("samples", [])
        else:
            rows = [json.loads(line) for line in f if line.strip()]
    rows = [_resolve_media(r, base) for r in rows]
    try:  # 回填本集人物小传到缺剧本的样本（角色一致性等维度的对照基准）
        from dramachain.judges.agentic import enrich_character_bios
        enrich_character_bios(rows)
    except Exception:  # noqa: BLE001
        pass
    return [Sample.from_dict(r) for r in rows]


def models_for(sample: Sample, models: Optional[List[str]]) -> List[str]:
    return list(models) if models else list(STAGE_DEFAULT_MODELS.get(sample.stage, ["gemini-3.1-pro-preview"]))


def _merge_usage(results: List[Dict[str, Any]], key: str, models: List[str]) -> Dict[str, Any]:
    """合并各模型的一项用量：token 与调用次数累加，模型名记为逗号拼接的模型列表。"""
    usages = [r["review"].get(key) or {} for r in results]
    out = {t: sum(u.get(t) or 0 for u in usages) for t in ("prompt_tokens", "completion_tokens")}
    if any("calls" in u for u in usages):
        out["calls"] = sum(u.get("calls") or 0 for u in usages)
    if any("model" in u for u in usages):
        out["model"] = ",".join(models)
    return out


def merge_reviews(sample: Sample, results: List[Dict[str, Any]], models: List[str]) -> Dict[str, Any]:
    """多模型结果逐维取均分后重新聚合；各模型原始结果放进 review.ensemble。

    某个维度只要有模型评出分就参与平均（含首个成功模型里失败的维度）；理由、证据等其余字段取首个成功的模型。
    用量按全部模型累加，n_subagent_calls 按成功的模型累加；全部模型都失败时整条记为失败。
    """
    ok = [(m, r) for m, r in zip(models, results) if not r["review"].get("execution_failed")]
    base = copy.deepcopy((ok[0][1] if ok else results[0]))
    review = base["review"]
    review["model_marker"] = ",".join(models)
    review["ensemble"] = [{"model": m, "review": r["review"]} for m, r in zip(models, results)]
    for key in ("usage_main_agent", "usage_subagents"):
        review[key] = _merge_usage(results, key, models)
    review["n_subagent_calls"] = sum(r["review"].get("n_subagent_calls") or 0 for _, r in ok)
    if not ok:
        return base
    dims = review["verdict"]["dims"]
    for _, r in ok[1:]:
        for l1_key, group in ((r["review"].get("verdict") or {}).get("dims") or {}).items():
            slot = dims.setdefault(l1_key, {**{k: v for k, v in group.items() if k != "L2"}, "L2": {}})
            for k, d in (group.get("L2") or {}).items():
                slot["L2"].setdefault(k, copy.deepcopy(d))
    for l1_key, group in dims.items():
        for k, d in group["L2"].items():
            per = {}
            for m, r in ok:
                other = (((r["review"]["verdict"].get("dims") or {}).get(l1_key) or {}).get("L2") or {}).get(k) or {}
                if other.get("score") is not None and not other.get("loss_mask"):
                    per[m] = other["score"]
            if per:
                d["score"] = round(sum(per.values()) / len(per), 4)
                d["loss_mask"] = False
                d.setdefault("metrics", {})["ensemble"] = per
    scoring.reaggregate_verdict(review["verdict"], stage=sample.stage)
    # 别的模型补上分的维度不再算失败
    scored = {k for group in dims.values() for k, d in group["L2"].items() if d.get("score") is not None}
    failed = [f for f in review.get("failed_dims") or [] if f.get("k") not in scored]
    if len(failed) != len(review.get("failed_dims") or []):
        review["failed_dims"] = failed
        review["error"] = failed_dims_error(failed) if failed else None
    return base


def _subtask_id(s: Sample) -> str:
    return f"{s.stage}__{s.shot_scope}__{s.video_model or 'model'}"


def _safe_name(name: str) -> str:
    """drama_id、子任务名来自输入数据：落盘前去掉路径分隔符，免得写到输出目录外面；
    改过的名字追加原名的短哈希，免得 a/b 与 a_b 落进同一个目录。原名可用时保持不变。"""
    raw = str(name)
    safe = raw.replace("/", "_").replace("\\", "_").strip()
    if safe in ("", ".", ".."):
        safe = "_"
    if safe == raw:
        return raw
    return f"{safe}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"


async def _guarded(s: Sample, coro) -> Dict[str, Any]:
    """单个样本（或多模型里的单个模型）评测抛异常时记为失败结果，不中断整批。"""
    try:
        return await coro
    except Exception as e:  # noqa: BLE001
        now = datetime.now(timezone.utc).isoformat()
        return result_record(s, Review(execution_failed=True, error=f"{type(e).__name__}: {e}",
                                       ran_at=now, finished_at=now))


async def _aclose_all(objs: Iterable[Any]) -> None:
    for obj in objs:
        aclose = getattr(obj, "aclose", None)
        if aclose:
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass


async def run_pipeline(input_path: str, out_dir: str = "runs", mode: str = "agentic",
                       models: Optional[List[str]] = None, concurrency: int = 4, tool_concurrency: int = 4,
                       stage: Optional[str] = None, samples: Optional[List[Sample]] = None) -> Dict[str, Any]:
    """samples 给出时直接用（调用方已读好），不再读 input_path；stage 过滤照常生效。"""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode} (choose from {', '.join(MODES)})")
    if samples is None:
        samples = load_samples(input_path)
    if stage:
        samples = [s for s in samples if s.stage == stage]
    closers: List[Any] = []                 # 建好一个就登记一个，出错时已建的也会关掉
    try:
        if mode == "mock":
            judge = get_judge("mock")

            def models_of(s: Sample) -> List[str]:
                return ["mock"]

            async def evaluate(s: Sample, ms: List[str]) -> Dict[str, Any]:
                return await _guarded(s, review_sample(s, judge, use_tools=False, model_marker="mock"))
        else:
            # agentic：每个模型只建一个判官；构造时即检查密钥与配置，在评测开始前就报错
            judges: Dict[str, Any] = {}
            for m in dict.fromkeys(m for s in samples for m in models_for(s, models)):
                judges[m] = get_judge("agentic", marker=m)
                closers.append(judges[m])

            def models_of(s: Sample) -> List[str]:
                return models_for(s, models)

            async def evaluate(s: Sample, ms: List[str]) -> Dict[str, Any]:
                results = [await _guarded(s, review_sample(s, judges[m], parallel_tool_concurrency=tool_concurrency,
                                                           model_marker=m)) for m in ms]
                return results[0] if len(results) == 1 else merge_reviews(s, results, ms)

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _one(s: Sample) -> Dict[str, Any]:
            ms = models_of(s)
            async with sem:
                res = await evaluate(s, ms)
            head = {k: v for k, v in res.items() if k != "review"}
            return {**head, "mode": mode, "models": ms, "review": res["review"]}

        rows = await asyncio.gather(*[_one(s) for s in samples])
    finally:
        await _aclose_all(closers)

    grouped: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for s, row in zip(samples, rows):
        grouped[s.drama_id][_subtask_id(s)].append(row)

    index: Dict[str, Any] = {"mode": mode, "total_samples": len(samples), "dramas": []}
    for drama_id, subtasks in grouped.items():
        drama_entry = {"drama_id": drama_id, "subtasks": []}
        for sid, sub_rows in subtasks.items():
            sub_dir = os.path.join(out_dir, _safe_name(drama_id), "subtasks", _safe_name(sid))
            os.makedirs(sub_dir, exist_ok=True)
            with open(os.path.join(sub_dir, "result.jsonl"), "w", encoding="utf-8") as f:
                for r in sub_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary = _summarize(sub_rows)
            with open(os.path.join(sub_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            drama_entry["subtasks"].append({"subtask_id": sid, "dir": sub_dir, **summary})
        index["dramas"].append(drama_entry)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return index


def _summarize(rows: List[dict]) -> Dict[str, Any]:
    valid = [r for r in rows if not r["review"].get("execution_failed")]
    overalls = [((r["review"].get("verdict") or {}).get("overall") or {}).get("score") for r in valid]
    overalls = [o for o in overalls if o is not None]

    def tokens(kind: str) -> int:        # 主 agent + 子 agent
        return sum((r["review"].get(k) or {}).get(kind) or 0
                   for r in rows for k in ("usage_main_agent", "usage_subagents"))

    return {
        "n": len(rows),
        "n_failed": len(rows) - len(valid),
        "avg_overall": round(sum(overalls) / len(overalls), 3) if overalls else None,
        "prompt_tokens": tokens("prompt_tokens"),
        "completion_tokens": tokens("completion_tokens"),
    }

"""确定性启发式 Judge：离线、可复现，用于跑通并演示全链路。

打分由 (prompt_id, dim_key) 的哈希确定，分布偏向 4/5，
低分时按维度的 rubric/tags 生成可信的归因与证据 marker，证据 type 按
stage/scope 取（text / imgbbox / frame / seg / shot / shot_range，同 contract.Marker）。

真实部署时把它替换为 AgenticJudge（见 agentic.py），契约不变。
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List

from .base import Judge, JudgeRequest, JudgeResponse

# 五档分布（含轻微随机性，但由哈希决定 → 可复现）
_SCORE_BUCKETS = [5, 5, 5, 4, 4, 4, 3, 3, 2, 1]


def _h(*parts: str) -> int:
    raw = "::".join(parts).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest(), 16)


def _evidence_type(stage: str, scope: str) -> str:
    if scope == "cross":
        return "shot"
    if stage == "video":
        return "frame"
    if stage == "image":
        return "imgbbox"
    return "text"


class MockJudge(Judge):
    name = "mock"

    async def judge(self, req: JudgeRequest) -> JudgeResponse:
        ts0 = time.time()
        dim = req.dim
        seed = _h(req.sample.prompt_id, dim["k"])
        score = _SCORE_BUCKETS[seed % len(_SCORE_BUCKETS)]

        tier = dim.get("tier", "T2")
        tags: List[str] = []
        markers: List[Dict[str, Any]] = []
        rubric = dim.get("rubric", {})
        anchor = rubric.get(score) or rubric.get(_nearest_anchor(score), "")

        # 低于 5 分必须给归因标签
        if score < 5:
            opts = [t for t in dim.get("tags", []) if t != "其他"] or ["其他"]
            tags = [opts[seed % len(opts)]]
            markers = [self._marker(req, tags, seed)]

        # tier 决定置信度与产物风格
        confidence = {"T1": 0.92, "T2": 0.80, "T3": 0.58}.get(tier, 0.75)
        confidence = round(confidence - (5 - score) * 0.04, 3)

        metrics = self._metrics(dim, score, seed)
        reason = self._reason(dim, score, anchor, tags)

        # 不调模型，用量记 0（保留字段结构）
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "model": f"mock-{tier.lower()}"}

        ts1 = time.time()
        call_rec = {
            "type": "vlm", "name": usage["model"], "attempt": 1,
            "ts_start": ts0, "ts_end": ts1, "duration_ms": round((ts1 - ts0) * 1000, 1),
            "ok": True,
            "request": {"media_kind": "mock（离线确定性，无真实媒体调用）", "n_media": 0,
                        "question": f"[mock] 对维度 {dim['k']} {dim['name']} 按 rubric 哈希定档"},
            "response": {"raw": reason, "score": score, "tags": tags, "reason": reason},
            "usage": usage,
        }

        return JudgeResponse(score=score, confidence=confidence, tags=tags,
                             reason=reason, metrics=metrics, markers=markers, usage=usage,
                             calls=[call_rec])

    # -------------------------------------------------- helpers

    def _marker(self, req: JudgeRequest, tags: List[str], seed: int) -> Dict[str, Any]:
        etype = _evidence_type(req.sample.stage, req.sample.shot_scope)
        m: Dict[str, Any] = {"type": etype, "tags": tags, "note": tags[0] if tags else ""}
        if etype == "frame":
            t = round(0.4 + (seed % 50) / 10.0, 2)
            m.update({"t": t, "frame_index": int(t * 24),
                      "bbox": [{"x": 100 + seed % 300, "y": 120 + seed % 200,
                                "w": 180, "h": 160, "tags": tags}]})
        elif etype == "imgbbox":
            m.update({"bbox": [{"x": 80 + seed % 400, "y": 100 + seed % 300,
                                "w": 220, "h": 200, "tags": tags}]})
        elif etype == "shot":
            shots = req.sample.meta_info.get("cross_shot_videos") or []
            sid = str(shots[seed % len(shots)]["shot_id"]) if shots else str(seed % 4)
            m.update({"shot_id": sid})
        else:  # text / seg
            m.update({"note": f"{tags[0] if tags else '问题'}（见 prompt 对应段落）"})
        return m

    def _metrics(self, dim: Dict[str, Any], score: int, seed: int) -> Dict[str, Any]:
        method = dim.get("method", "")
        norm = round(0.45 + score / 10.0 + (seed % 7) / 100.0, 3)
        out: Dict[str, Any] = {}
        if "DOVER" in method:
            out["dover"] = norm
        if "ArcFace" in method or "DINOv3" in method or "DINOv2" in method or "CIDS" in method:
            out["identity_sim"] = norm
        if "CSD" in method:
            out["style_sim"] = norm
        if "OCR" in method:
            out["ocr_edit_dist"] = round((5 - score) * 0.08, 3)
        if "ASR" in method or "WER" in method:
            out["wer"] = round((5 - score) * 0.06, 3)
        if "SyncNet" in method or "Sync-C" in method:
            out["sync_c"] = round(3 + score, 2)
        if "帧差" in method or "VMBench" in method:
            out["motion_mag"] = round(0.2 + score * 0.12, 3)
        if "SAM" in method or "计数" in method:
            out["satisfied"] = score - 1; out["total"] = 4
        if not out:
            out["vlm_norm_score"] = norm
        return out

    def _reason(self, dim: Dict[str, Any], score: int, anchor: str, tags: List[str]) -> str:
        head = {5: "达标", 4: "基本达标", 3: "中等", 2: "较差", 1: "差"}[score]
        tail = f"；主要问题：{tags[0]}" if tags else ""
        return f"[{dim['k']} {dim['name']}] {head}（{score}分）。判据锚点：{anchor[:48]}…{tail}"


def _nearest_anchor(score: int) -> int:
    return 5 if score >= 4 else (3 if score >= 2 else 1)

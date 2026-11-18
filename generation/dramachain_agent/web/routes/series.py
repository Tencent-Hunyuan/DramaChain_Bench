"""多集连续生成（series）路由.

  POST /api/series            — 提交一个归档的整组连续生成
  POST /api/series/{id}/resume — 续跑系列（复用已完成集、续跑失败集、补跑后续集）
  GET  /api/series            — 列出所有系列及进度
  GET  /api/series/{id}       — 单个系列进度
  GET  /api/series/archives   — 可用归档及其集数（供新建表单下拉）
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import component_file
from ..models import FullProbeAugmentRequest, SeriesCreateRequest
from ..series_runner import (
    augment_full_probe,
    create_series,
    episodes_for_archive,
    find_full_probes,
    full_probe_existing_models,
    list_full_probes,
    list_series,
    load_full_probe,
    load_series,
    resume_full_pipeline_probe,
    resume_series,
    resume_series_combo,
)
from ..helpers import load_all_scripts

router = APIRouter()


class SeriesComboResumeRequest(BaseModel):
    combo: str


@router.get("/api/series/archives")
async def api_series_archives() -> list[dict]:
    """列出所有非空归档及其下剧本数（按 episode 升序的概要），供下拉选择。"""
    by_archive: dict[str, list[dict]] = {}
    for s in load_all_scripts():
        arc = (s.get("archive") or "").strip()
        if not arc:
            continue
        by_archive.setdefault(arc, [])
    out: list[dict] = []
    for arc in sorted(by_archive.keys()):
        eps = episodes_for_archive(arc)
        out.append({
            "archive": arc,
            "count": len(eps),
            "episodes": [
                {
                    "episode": e.get("episode"),
                    "script_id": e["id"],
                    "script_name": e.get("script_name") or e["id"],
                }
                for e in eps
            ],
        })
    return out


def _yaml_name(name: str) -> str:
    return name if name.endswith(".yaml") else f"{name}.yaml"


@router.post("/api/series")
async def api_create_series(req: SeriesCreateRequest) -> dict:
    if req.archive.strip() == "":
        raise HTTPException(400, "请提供归档名称")
    rec = create_series(req)
    return rec


@router.post("/api/series/{series_id}/resume")
async def api_resume_series(series_id: str) -> dict:
    """续跑系列：复用已完成集，续跑失败/未完成集，并补跑因中断而未创建的后续集。"""
    try:
        rec = resume_series(series_id)
    except KeyError:
        raise HTTPException(404, f"系列不存在: {series_id}")
    return rec


@router.post("/api/series/{series_id}/resume-combo")
async def api_resume_series_combo(series_id: str, req: SeriesComboResumeRequest) -> dict:
    """只续跑系列里指定的一个模型组合（续跑失败/未完成集并补跑后续集，不影响其它组合）。"""
    try:
        rec = resume_series_combo(series_id, req.combo)
    except KeyError:
        raise HTTPException(404, f"系列不存在: {series_id}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return rec


@router.get("/api/full-probes")
async def api_list_full_probes() -> list[dict]:
    """列出所有全流程对比（含各段 series_id + 状态）。"""
    return list_full_probes()


@router.get("/api/full-probes/match")
async def api_match_full_probes(archive: str, mode: str = "", strategy: str = "") -> list[dict]:
    """按（归档 + 生成模式[ + 宫格子路线 strategy]）匹配可增补的全流程对比候选。

    ``strategy`` 仅 mode==grid 时生效（grid2v / keyframe2v 区分）。
    必须声明在 ``/api/full-probes/{probe_id}`` 之前，否则 ``match`` 会被当作 probe_id。
    """
    if not (archive or "").strip():
        raise HTTPException(400, "请提供归档名称")
    return find_full_probes(archive, mode, strategy)


@router.get("/api/full-probes/{probe_id}")
async def api_get_full_probe(probe_id: str) -> dict:
    rec = load_full_probe(probe_id)
    if not rec:
        raise HTTPException(404, f"全流程对比不存在: {probe_id}")
    # 附带各阶段已纳入的模型（供「增补模型对比」默认只勾选尚未生成的新模型）。
    out = dict(rec)
    try:
        out["existing_models"] = full_probe_existing_models(rec)
    except Exception:
        out["existing_models"] = {"llm": [], "image": [], "video": []}
    return out


@router.post("/api/full-probes/{probe_id}/resume")
async def api_resume_full_probe(probe_id: str) -> dict:
    """续跑整条全流程对比：复用已完成段、续跑未完成段、补建后续段。"""
    try:
        rec = resume_full_pipeline_probe(probe_id)
    except KeyError:
        raise HTTPException(404, f"全流程对比不存在: {probe_id}")
    return rec


@router.post("/api/full-probes/{probe_id}/augment")
async def api_augment_full_probe(probe_id: str, req: FullProbeAugmentRequest) -> dict:
    """增补模型对比：把新模型按类型并入该 full_probe 的对应阶段（复用固定上游、与第一批并列）。"""
    def _norm(comp_type: str, files: list[str]) -> list[str]:
        out: list[str] = []
        for f in files or []:
            fname = _yaml_name(f)
            component_file(comp_type, fname)
            out.append(fname)
        return out

    models = {
        "llm": _norm("llm", req.llm),
        "image": _norm("image", req.image),
        "video": _norm("video", req.video),
    }
    if not any(models.values()):
        raise HTTPException(400, "请至少选择一个增补模型（LLM / 图像 / 视频）")
    try:
        return augment_full_probe(probe_id, models)
    except KeyError:
        raise HTTPException(404, f"全流程对比不存在: {probe_id}")


@router.get("/api/series")
async def api_list_series() -> list[dict]:
    return list_series()


@router.get("/api/series/{series_id}")
async def api_get_series(series_id: str) -> dict:
    rec = load_series(series_id)
    if not rec:
        raise HTTPException(404, f"系列不存在: {series_id}")
    return rec

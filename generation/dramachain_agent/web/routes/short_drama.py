"""短剧生成（short-drama）路由.

  POST /api/short-drama          — 上传 docx + 集数 n → 拆解 → 建归档 + 分集入库
                                    （可选 run_mode=auto 直接开跑 series）
  GET  /api/short-drama          — 列出所有已拆解短剧
  GET  /api/short-drama/{id}     — 单个短剧记录（全局人物/场景 + 各集）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..short_drama import (
    delete_short_drama,
    list_short_dramas,
    load_short_drama,
    persist_short_drama,
)

log = logging.getLogger(__name__)
router = APIRouter()


class ShortDramaRunRequest(BaseModel):
    """运行一个已拆解的短剧（复用其归档下的分集剧本，不重新拆解）。"""
    run_mode: str = Field(default="review", description="review / auto")
    llm_model: str = Field(default="")
    run_config: dict = Field(default_factory=dict, description="auto 模式：{image, video, style, ...}")

_ALLOWED_EXTS = (".docx",)
_MAX_BYTES = 20 * 1024 * 1024  # 20 MB

# ── 在途去重：避免「相同配置」的短剧拆解被重复提交（LLM 拆解耗时长，用户易重复点击）──
# 签名 = docx 内容哈希 + 集数 + 剧名 + llm + 运行方式。同一签名正在拆解时拒绝重复提交。
_INFLIGHT: set[str] = set()
_INFLIGHT_LOCK = asyncio.Lock()


def _config_signature(data: bytes, episode_count: int, title: str,
                      llm_model: str, run_mode: str) -> str:
    digest = hashlib.sha256(data).hexdigest()[:16]
    return f"{digest}|{episode_count}|{title.strip()}|{llm_model}|{run_mode}"


@router.post("/api/short-drama")
async def api_create_short_drama(
    file: UploadFile = File(...),
    episode_count: int = Form(...),
    title: str = Form(""),
    llm_model: str = Form(""),
    run_mode: str = Form("review"),       # "review" | "auto"
    run_config: str = Form(""),            # auto 模式下的 JSON：{image, video, style, ...}
    style_tag: str = Form(""),             # 入库标记：真人 / 漫剧（供后续批量默认匹配风格预设）
    language_tag: str = Form(""),          # 入库标记：中文 / 英文（供后续批量默认匹配台词语言）
) -> dict:
    # ── 参数校验 ──
    if episode_count < 1 or episode_count > 100:
        raise HTTPException(400, "集数需在 1~100 之间")
    fname = file.filename or "upload.docx"
    if not fname.lower().endswith(_ALLOWED_EXTS):
        raise HTTPException(400, "仅支持 .docx 文件")

    data = await file.read()
    if not data:
        raise HTTPException(400, "上传文件为空")
    if len(data) > _MAX_BYTES:
        raise HTTPException(400, "文件过大（上限 20MB）")

    # ── docx → 纯文本 ──
    from dramachain_agent.utils.docx_text import DocxParseError, extract_docx_text
    try:
        story_text = extract_docx_text(data)
    except DocxParseError as e:
        raise HTTPException(400, f"docx 解析失败：{e}")
    if len(story_text.strip()) < 50:
        raise HTTPException(400, "文档内容过短，无法拆解短剧")

    # ── 复用已拆分结果：相同剧本内容 + 相同集数已拆分过则直接复用，跳过 LLM 重拆 ──
    from ..short_drama import content_signature, find_reusable_short_drama
    content_sig = content_signature(story_text, episode_count)
    reused = find_reusable_short_drama(content_sig)
    if reused is not None:
        log.info("short-drama: 命中已拆分结果，复用 drama_id=%s archive=%s",
                 reused.get("drama_id"), reused.get("archive"))
        record = dict(reused)
        record["reused"] = True
        if run_mode == "auto":
            try:
                cfg = json.loads(run_config) if run_config.strip() else {}
            except json.JSONDecodeError:
                raise HTTPException(400, "run_config 不是合法 JSON")
            series_rec = _kick_off_series(record, llm_model, cfg)
            record["series_id"] = series_rec.get("series_id")
            record["series_status"] = series_rec.get("status")
        return record

    # ── 在途去重：相同配置正在拆解时，拒绝重复提交 ──
    sig = _config_signature(data, episode_count, title, llm_model, run_mode)
    async with _INFLIGHT_LOCK:
        if sig in _INFLIGHT:
            raise HTTPException(409, "相同配置的短剧拆解正在进行中，请勿重复提交")
        _INFLIGHT.add(sig)

    try:
        # ── LLM 拆解 ──
        from ..routes.asset_pool import _build_default_chat_model
        from dramachain_agent.agents.short_drama_decomposer import ShortDramaDecomposer
        try:
            chat_model = _build_default_chat_model(llm_model or None)
        except Exception as e:
            log.exception("short-drama: build chat_model failed")
            raise HTTPException(500, f"构建 LLM 失败：{e}")

        decomposer = ShortDramaDecomposer(chat_model=chat_model)
        try:
            decomposition = await decomposer.decompose(story_text, episode_count)
        except Exception as e:
            log.exception("short-drama: decompose failed")
            raise HTTPException(502, f"拆解失败（LLM）：{e}")

        decomp = decomposition.model_dump()
        if not decomp.get("episodes"):
            raise HTTPException(502, "拆解结果没有任何分集剧本")

        # ── 建归档 + 分集入库 + 存全局池 ──
        record = persist_short_drama(
            decomp, title=(title.strip() or None), source_filename=fname,
            content_sig=content_sig, style_tag=style_tag, language_tag=language_tag,
        )

        # ── 可选：全自动直接开跑 series ──
        if run_mode == "auto":
            try:
                cfg = json.loads(run_config) if run_config.strip() else {}
            except json.JSONDecodeError:
                raise HTTPException(400, "run_config 不是合法 JSON")
            series_rec = _kick_off_series(record, llm_model, cfg)
            record["series_id"] = series_rec.get("series_id")
            record["series_status"] = series_rec.get("status")

        return record
    finally:
        async with _INFLIGHT_LOCK:
            _INFLIGHT.discard(sig)


def _kick_off_series(record: dict, llm_model: str, cfg: dict) -> dict:
    """根据拆解结果建归档后，立即按 series 逐集生成。"""
    from ..models import SeriesCreateRequest
    from ..series_runner import create_series, create_full_pipeline_probe

    # 短剧批量任务默认：开启「时长感知分镜 + 自适应时长 + 时长分桶」（前端未显式传值时生效，
    # 显式传 false 仍可关闭）。分桶规则见 configs/short_drama_duration_tiers.yaml。
    cfg = {**cfg}
    cfg.setdefault("duration_aware_storyboard", True)
    cfg.setdefault("adaptive_duration", True)
    cfg.setdefault("duration_tiering", True)

    llm = cfg.get("llm") or ([llm_model] if llm_model else [])
    image = cfg.get("image") or []
    video = cfg.get("video") or []
    if not llm or not image or not video:
        raise HTTPException(400, "全自动模式需提供 llm / image / video 组件")

    # 短剧批量任务（分阶段）：图像模型对比等「生成可复用 grid 帧、视频仅作占位」的段，统一把占位
    # 视频固定为低 cap 占位模型 → 宫格强制 2×2（4 张），后续视频模型对比里 cap<9 的模型
    # 复用同一份帧不会超参考图上限被拒。判据：grid 模式 + 本段停在 frames（不进视频生成）。
    # （全流程对比 full_probe 的占位由 create_full_pipeline_probe 内部按同样规则处理。）
    if bool(cfg.get("composite_grid_enabled")) and (cfg.get("stop_after_stage") or "").strip() == "frames":
        from ..series_runner import _grid_frame_placeholder_video
        _grid_ph = _grid_frame_placeholder_video()
        if _grid_ph:
            video = [_grid_ph]

    # ── 全流程对比：自动串联「LLM → 图像 → 视频」三段批量任务（各段为独立系列）──
    if (cfg.get("benchmark_dim") or "").strip() == "full":
        if not cfg.get("llm"):
            cfg = {**cfg, "llm": llm}
        probe_rec = create_full_pipeline_probe(record["archive"], record.get("title") or "", cfg)
        # 复用现有「series_id/series_status」回传通道：前端据此判定已开跑并跳转任务页。
        first = (probe_rec.get("stages", {}) or {}).get("llm", {})
        return {
            "series_id": first.get("series_id") or probe_rec.get("probe_id"),
            "status": probe_rec.get("status", "running"),
            "full_probe_id": probe_rec.get("probe_id"),
        }

    req = SeriesCreateRequest(
        archive=record["archive"],
        series_name=record["title"],
        pipeline_type=cfg.get("pipeline_type", "shared"),
        llm=llm,
        image=image,
        video=video,
        style=cfg.get("style", "动漫风格"),
        language=cfg.get("language", ""),
        requirement=cfg.get("requirement", ""),
        export=bool(cfg.get("export", False)),
        generate_report=bool(cfg.get("generate_report", True)),
        keep_shared=bool(cfg.get("keep_shared", True)),
        concurrency=int(cfg.get("concurrency", 1) or 1),
        # 批量任务：逐集复用历史系列产物作为固定前置（三字段齐全才生效）
        reuse_from_series=cfg.get("reuse_from_series"),
        reuse_from_combo=cfg.get("reuse_from_combo"),
        reuse_stage=cfg.get("reuse_stage"),
        adaptive_duration=bool(cfg.get("adaptive_duration", True)),
        duration_aware_storyboard=bool(cfg.get("duration_aware_storyboard", True)),
        max_shot_duration_override=cfg.get("max_shot_duration_override"),
        ref_cap_override=cfg.get("ref_cap_override"),
        duration_tiering=bool(cfg.get("duration_tiering", True)),
        # 生成范式（standard / ff_lf / grid / multiref / smartref）官方原生协议
        composite_grid_enabled=bool(cfg.get("composite_grid_enabled", False)),
        multi_panel_strategy=cfg.get("multi_panel_strategy", "grid2v"),
        multiref_enabled=bool(cfg.get("multiref_enabled", False)),
        smartref_enabled=bool(cfg.get("smartref_enabled", False)),
        ff_lf_mode_enabled=bool(cfg.get("ff_lf_mode_enabled", False)),
        # 单段对比维度（llm/image/video）官方原生协议：create_series 据此把命名补成
        # 「剧本名·阶段标签·时长桶·多集系列」，与全流程对比各段一致。
        benchmark_dim=(cfg.get("benchmark_dim") or None),
        # 截止阶段传递（characters/frames/videos）；多集时 create_series 会拦截 llm_text
        stop_after_stage=(cfg.get("stop_after_stage") or None),
        selection_mode=cfg.get("selection_mode", "manual"),
        judger=cfg.get("judger", "gemini_3_flash.yaml"),
        judger_score_threshold=int(cfg.get("judger_score_threshold", 7)),
        max_judger_iterations=int(cfg.get("max_judger_iterations", 3)),
        max_portrait_iterations=cfg.get("max_portrait_iterations"),
        max_frame_iterations=cfg.get("max_frame_iterations"),
        max_video_iterations=cfg.get("max_video_iterations"),
        judger_retry_candidates=int(cfg.get("judger_retry_candidates", 3)),
    )
    return create_series(req)


@router.post("/api/short-drama/{drama_id}/run")
async def api_run_short_drama(drama_id: str, req: ShortDramaRunRequest) -> dict:
    """复用一个已拆解短剧：review = 已在库（直接返回）；auto = 按所选模型逐集生成。"""
    rec = load_short_drama(drama_id)
    if not rec:
        raise HTTPException(404, f"短剧记录不存在: {drama_id}")

    # 校验归档下仍有剧本（避免记录残留但剧本已删）
    from ..helpers import load_all_scripts
    archive = (rec.get("archive") or "").strip()
    has_scripts = any(
        (s.get("archive") or "").strip() == archive
        for s in load_all_scripts()
    )
    if not has_scripts:
        raise HTTPException(400, f"该拆解记录的分组「{archive}」下已无剧本，无法运行（可重新上传拆解）")

    record = dict(rec)
    record["reused"] = True
    if req.run_mode == "auto":
        series_rec = _kick_off_series(record, req.llm_model, req.run_config or {})
        record["series_id"] = series_rec.get("series_id")
        record["series_status"] = series_rec.get("status")
    return record


@router.get("/api/short-drama/duration-tiers")
async def api_short_drama_duration_tiers() -> dict:
    """短剧批量任务时长分桶配置（configs/short_drama_duration_tiers.yaml）。

    供前端按桶展示「分镜时长 + LLM/图像复用分组」。返回的 ``tiers`` 为空列表表示未启用
    （或文件缺失/解析失败），此时回退按各模型 max(supported_durations) 自动分桶。
    """
    from ..series_runner import _load_duration_tiers
    return {"tiers": _load_duration_tiers()}


@router.get("/api/short-drama")
async def api_list_short_drama() -> list[dict]:
    return list_short_dramas()


@router.get("/api/short-drama/{drama_id}")
async def api_get_short_drama(drama_id: str) -> dict:
    rec = load_short_drama(drama_id)
    if not rec:
        raise HTTPException(404, f"短剧记录不存在: {drama_id}")
    return rec


@router.delete("/api/short-drama/{drama_id}")
async def api_delete_short_drama(drama_id: str) -> dict:
    """删除一条已拆解短剧记录（同时移除其拆解入库的分集剧本）。"""
    res = delete_short_drama(drama_id)
    if not res.get("deleted"):
        raise HTTPException(404, f"短剧记录不存在: {drama_id}")
    return res

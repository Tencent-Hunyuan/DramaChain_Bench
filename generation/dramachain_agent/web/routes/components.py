"""API routes for component configs and script management."""

import base64
import os
import uuid

import yaml
from fastapi import APIRouter, HTTPException, Request, UploadFile, File

from dramachain_agent.paths import BUILTIN_SCRIPT_DATASET

from ..config import COMP_DIR, CUSTOM_SCRIPTS_PATH, SCRIPT_REF_IMAGES_DIR
from ..helpers import load_all_scripts, read_json, write_json
from ..models import (
    ScriptAddRequest,
    ScriptUpdateRequest,
    ArchiveAssignRequest,
    ArchiveRenameRequest,
    ArchiveDissolveRequest,
)

router = APIRouter()


# Keys to hide from component params exposed to the frontend
_HIDDEN_PARAM_KEYS = {
    "apikey", "api_key", "user", "password", "secret",
    "access_token", "refresh_token", "authorization",
    "secret_id", "secret_key",
}
_HIDDEN_INIT_KEYS = _HIDDEN_PARAM_KEYS | {
    "host", "base_url", "max_retries", "retry_delay",
    "api_timeout", "max_concurrent_requests",
}


def _extract_visible_params(cfg: dict) -> dict:
    """Extract non-sensitive params from a component config for frontend display."""
    params = {}
    # inference_params — all visible
    inf = cfg.get("inference_params")
    if isinstance(inf, dict):
        for k, v in inf.items():
            if k.lower() not in _HIDDEN_PARAM_KEYS:
                params[k] = v
    # init_args — only non-hidden keys, skip api_ model markers
    init = cfg.get("init_args")
    if isinstance(init, dict):
        for k, v in init.items():
            if k.lower() in _HIDDEN_INIT_KEYS:
                continue
            # Skip model marker strings (api_xxx) — already shown in api_info
            if isinstance(v, str) and v.startswith("api_"):
                continue
            params[k] = v
    # Top-level simple scalars (e.g. candidate_count, max_requests_per_day)
    # max_reference_images：高级视频模型的多参考图上限，前端据此判断是否显示
    # multiref2v 测试模式。
    for k in ("candidate_count", "max_requests_per_day", "max_requests_per_minute",
              "supported_durations", "max_reference_images"):
        if k in cfg:
            params[k] = cfg[k]
    return params


def _video_supported_modes(cfg: dict) -> list[dict]:
    """按视频组件 init_args 里配置的 *_model 推断「实际可测的模式」。

    缺失对应 marker 的模式不返回（前端据此不展示标签 / 测试行）。
    flf2v：有 flf2v_model → 原生支持；否则若有 refimg2v_model → degraded（pipeline /
    接口测试会用 refimg2v(首帧+尾帧) 降级近似首尾帧）；两者皆无 → 不支持。
    multiref2v：复用 refimg2v_model，且声明了 max_reference_images 才展示。
    """
    init = cfg.get("init_args") or {}
    has_refimg2v = bool(init.get("refimg2v_model"))
    modes: list[dict] = []
    if init.get("t2v_model"):
        modes.append({"mode": "t2v"})
    if init.get("ff2v_model"):
        modes.append({"mode": "ff2v"})
    if init.get("flf2v_model"):
        modes.append({"mode": "flf2v"})
    elif has_refimg2v:
        modes.append({"mode": "flf2v", "degraded": True})
    if has_refimg2v:
        modes.append({"mode": "refimg2v"})
        if cfg.get("max_reference_images"):
            modes.append({"mode": "multiref2v"})
    return modes


# 图像编辑模型按 class_path 声明的参考图上限，下发给前端在组件名旁用 () 注明。
_IMAGE_REF_CAPS_BY_CLASS = {
    "ImageGeneratorOpenAIAPI": 16,
    "ImageGeneratorSeedreamArkAPI": 10,
    "ImageGeneratorNanobananaGoogleAPI": 3,
}


@router.get("/api/components")
async def api_components():
    result = {}
    api_info: dict[str, dict[str, list[str]]] = {}
    comp_params: dict[str, dict[str, dict]] = {}
    video_modes: dict[str, list[dict]] = {}
    image_ref_caps: dict[str, int] = {}
    for comp_type in ("llm", "image", "video", "judger"):
        d = os.path.join(COMP_DIR, comp_type)
        if not os.path.isdir(d):
            result[comp_type] = []
            continue
        files = sorted(
            f for f in os.listdir(d) if f.endswith(".yaml")
        ) if os.path.isdir(d) else []
        result[comp_type] = files
        # Extract model IDs (api_ prefixed markers; provider/model for llm & judger)
        # and visible params from each component config
        type_info: dict[str, list[str]] = {}
        type_params: dict[str, dict] = {}
        for fname in files:
            try:
                with open(os.path.join(d, fname), "r", encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh) or {}
                if comp_type == "video":
                    video_modes[fname] = _video_supported_modes(cfg)
                if comp_type == "image":
                    _cls = str(cfg.get("class_path", ""))
                    for _suffix, _cap in _IMAGE_REF_CAPS_BY_CLASS.items():
                        if _cls.endswith(_suffix):
                            image_ref_caps[fname] = _cap
                            break
                init = cfg.get("init_args") or {}
                apis = []
                for v in init.values():
                    if isinstance(v, str) and v.startswith("api_") and v not in apis:
                        apis.append(v)
                if comp_type in ("llm", "judger") and init.get("model"):
                    apis.append(f"{init.get('provider') or 'openai'}/{init['model']}")
                if apis:
                    type_info[fname] = apis
                # Visible params
                vp = _extract_visible_params(cfg)
                if vp:
                    type_params[fname] = vp
            except Exception:
                pass
        if type_info:
            api_info[comp_type] = type_info
        if type_params:
            comp_params[comp_type] = type_params
    result["api_info"] = api_info
    result["comp_params"] = comp_params
    result["video_modes"] = video_modes
    result["image_ref_caps"] = image_ref_caps
    return result


@router.get("/api/components/{comp_type}/{filename}")
async def api_get_component_config(comp_type: str, filename: str):
    if comp_type not in ("llm", "image", "video", "judger"):
        raise HTTPException(400, "无效的组件类型")
    if not filename.endswith(".yaml"):
        filename += ".yaml"
    filepath = os.path.join(COMP_DIR, comp_type, filename)
    if not os.path.isfile(filepath):
        raise HTTPException(404, f"组件配置不存在: {filename}")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        SENSITIVE_EXACT = {"apikey", "api_key", "password", "secret", "user",
                           "access_token", "refresh_token", "authorization"}
        SENSITIVE_SUFFIX = ("_key", "_secret", "_password", "_token")

        def is_sensitive(k: str) -> bool:
            kl = k.lower()
            return kl in SENSITIVE_EXACT or any(kl.endswith(s) for s in SENSITIVE_SUFFIX)

        def scrub(obj):
            if isinstance(obj, dict):
                return {k: ("***" if is_sensitive(k) else scrub(v)) for k, v in obj.items()}
            if isinstance(obj, list):
                return [scrub(item) for item in obj]
            return obj

        return scrub(cfg)
    except Exception as e:
        raise HTTPException(500, f"读取配置失败: {e}")


@router.get("/api/style-presets")
async def api_style_presets():
    """返回风格预设列表（configs/styles/*.yaml），供前端下拉选择。

    每个预设含 style_text / requirement / allow_photoreal / 推荐模型，前端选中后
    回填风格描述与需求描述输入框。"""
    try:
        from dramachain_agent.interfaces.style_preset import list_style_presets
        return {"presets": [p.model_dump() for p in list_style_presets()]}
    except Exception as e:
        raise HTTPException(500, f"读取风格预设失败: {e}")


@router.get("/api/scripts")
async def api_scripts():
    return load_all_scripts()


@router.post("/api/scripts")
async def api_add_script(req: ScriptAddRequest):
    all_scripts = load_all_scripts()
    if any(s["id"] == req.id for s in all_scripts):
        raise HTTPException(400, f"剧本 ID 已存在: {req.id}")
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    custom.append(req.model_dump())
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True, "id": req.id}


@router.post("/api/scripts/import")
async def api_import_scripts(request: Request):
    try:
        scripts = await request.json()
    except Exception:
        raise HTTPException(400, "JSON 格式错误")
    if not isinstance(scripts, list):
        raise HTTPException(400, "请提供 JSON 数组格式")
    for i, s in enumerate(scripts):
        if not isinstance(s, dict) or "id" not in s or "script" not in s:
            raise HTTPException(400, f"第 {i+1} 条记录缺少 id 或 script 字段")

    all_scripts = load_all_scripts()
    existing_ids = {s["id"] for s in all_scripts}
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    added = 0
    for s in scripts:
        if s["id"] not in existing_ids:
            custom.append(s)
            existing_ids.add(s["id"])
            added += 1
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"added": added, "skipped": len(scripts) - added}


@router.put("/api/scripts/{script_id}")
async def api_update_script(script_id: str, req: ScriptUpdateRequest):
    """Update a script. Custom scripts are updated in place; built-in scripts
    are copied to custom storage on first edit so the original stays untouched."""
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    target = None
    for s in custom:
        if s.get("id") == script_id:
            target = s
            break

    if target is None:
        builtin_path = str(BUILTIN_SCRIPT_DATASET)
        builtin = read_json(builtin_path) or []
        for s in builtin:
            if s.get("id") == script_id:
                target = dict(s)
                custom.append(target)
                break
        if target is None:
            raise HTTPException(404, f"剧本不存在: {script_id}")

    if req.script is not None:
        target["script"] = req.script
    if req.script_name is not None:
        target["script_name"] = req.script_name
    if req.category is not None:
        parts = [p.strip() for p in req.category.split("/") if p.strip()]
        target["category1"] = parts[0] if len(parts) > 0 else ""
        target["category2"] = parts[1] if len(parts) > 1 else ""
        target["category3"] = parts[2] if len(parts) > 2 else ""
    if req.tags is not None:
        target["tags"] = req.tags
    if req.reference_images is not None:
        target["reference_images"] = req.reference_images
    if req.archive is not None:
        target["archive"] = req.archive.strip()
    if req.clear_episode:
        target["episode"] = None
    elif req.episode is not None:
        target["episode"] = req.episode

    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True, "id": script_id}


def _get_or_copy_to_custom(custom: list[dict], script_id: str) -> dict | None:
    """Return the mutable custom-store entry for ``script_id``. Built-in scripts
    are copied into the custom store on first touch so归档 edits不影响原始数据集。
    Returns None if the id doesn't exist anywhere."""
    for s in custom:
        if s.get("id") == script_id:
            return s
    builtin_path = str(BUILTIN_SCRIPT_DATASET)
    builtin = read_json(builtin_path) or []
    for s in builtin:
        if s.get("id") == script_id:
            copy = dict(s)
            custom.append(copy)
            return copy
    return None


@router.post("/api/scripts/archive/assign")
async def api_archive_assign(req: ArchiveAssignRequest):
    """批量把现有剧本移入/移出归档，可选按顺序自动编号集数。"""
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    archive = req.archive.strip()
    updated, missing = 0, []
    for i, sid in enumerate(req.script_ids):
        target = _get_or_copy_to_custom(custom, sid)
        if target is None:
            missing.append(sid)
            continue
        target["archive"] = archive
        if not archive:
            # 移出归档 → 集数失去意义，一并清空
            target["episode"] = None
        elif req.start_episode is not None:
            target["episode"] = req.start_episode + i
        updated += 1
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True, "updated": updated, "missing": missing}


@router.post("/api/scripts/archive/rename")
async def api_archive_rename(req: ArchiveRenameRequest):
    """重命名归档：把所有 archive==old 的剧本改为 new。"""
    old, new = req.old.strip(), req.new.strip()
    if not new:
        raise HTTPException(400, "新归档名不能为空")
    all_scripts = load_all_scripts()
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    updated = 0
    for s in all_scripts:
        if (s.get("archive") or "").strip() == old:
            target = _get_or_copy_to_custom(custom, s.get("id"))
            if target is not None:
                target["archive"] = new
                updated += 1
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True, "updated": updated}


@router.post("/api/scripts/archive/dissolve")
async def api_archive_dissolve(req: ArchiveDissolveRequest):
    """解散归档：把该归档下所有剧本的 archive 置空（剧本保留）。"""
    archive = req.archive.strip()
    all_scripts = load_all_scripts()
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    updated = 0
    for s in all_scripts:
        if (s.get("archive") or "").strip() == archive:
            target = _get_or_copy_to_custom(custom, s.get("id"))
            if target is not None:
                target["archive"] = ""
                target["episode"] = None  # 解散后第x集标签自动取消
                updated += 1
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True, "updated": updated}


@router.delete("/api/scripts/{script_id}")
async def api_delete_script(script_id: str):
    custom = read_json(CUSTOM_SCRIPTS_PATH) or []
    before = len(custom)
    custom = [s for s in custom if s.get("id") != script_id]
    if len(custom) == before:
        raise HTTPException(404, f"自定义剧本不存在: {script_id}")
    write_json(CUSTOM_SCRIPTS_PATH, custom)
    return {"ok": True}


# ── Script Reference Images ──────────────────────────────────

_ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@router.post("/api/script-reference-images/upload")
async def api_upload_script_ref_image(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "upload.png")[1].lower()
    if ext not in _ALLOWED_IMAGE_EXTS:
        raise HTTPException(400, f"不支持的图片格式: {ext}")

    img_id = f"script_ref_{uuid.uuid4().hex[:8]}"
    local_filename = f"{img_id}{ext}"
    local_path = os.path.join(SCRIPT_REF_IMAGES_DIR, local_filename)

    data = await file.read()
    with open(local_path, "wb") as f:
        f.write(data)

    cos_url = ""
    try:
        from dramachain_agent.utils.object_storage import get_upload_dir, storage_enabled, upload_bytes

        if storage_enabled():
            content_type = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".bmp": "image/bmp",
            }.get(ext, "image/png")
            cos_url = upload_bytes(data, get_upload_dir("script_ref_image"), f"{img_id}{ext}", content_type)
    except Exception as e:
        print(f"⚠️ Script ref image upload to object storage failed (will use local): {e}")

    preview_url = f"/media/script_reference_images/{local_filename}"
    return {
        "id": img_id,
        "filename": file.filename or local_filename,
        "cos_url": cos_url,
        "preview_url": preview_url,
    }


@router.delete("/api/script-reference-images/{img_id}")
async def api_delete_script_ref_image(img_id: str):
    if not img_id.startswith("script_ref_"):
        raise HTTPException(400, "无效的参考图 ID")
    deleted = False
    for fname in os.listdir(SCRIPT_REF_IMAGES_DIR):
        if os.path.splitext(fname)[0] == img_id:
            os.remove(os.path.join(SCRIPT_REF_IMAGES_DIR, fname))
            deleted = True
    if not deleted:
        raise HTTPException(404, f"参考图不存在: {img_id}")
    return {"ok": True}

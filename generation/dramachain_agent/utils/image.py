import logging
import os
import requests
import base64
import hashlib
import mimetypes
import time
import uuid
from tenacity import retry
from io import BytesIO

from dramachain_agent.utils.object_storage import StorageDisabledError, get_upload_dir, storage_enabled, upload_bytes


@retry
def download_image(url, save_path):
    try:
        logging.info(f"Downloading image from {url} to {save_path}")

        response = requests.get(url, stream=True)
        response.raise_for_status() # Check for HTTP errors

        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=1024):
                file.write(chunk)
        logging.info(f"Image downloaded successfully to {save_path}")

    except Exception as e:
        logging.error(f"Error downloading image: {e}")
        raise e


_IMAGE_SIGNATURES = [
    (b'\xff\xd8\xff',          'image/jpeg'),
    (b'\x89PNG\r\n\x1a\n',    'image/png'),
    (b'GIF87a',               'image/gif'),
    (b'GIF89a',               'image/gif'),
    (b'RIFF',                 'image/webp'),   # RIFF....WEBP
    (b'BM',                   'image/bmp'),
]


def _sniff_image_mime(header: bytes) -> str | None:
    """Return the image MIME type implied by the first 16 bytes, or None if unknown."""
    for sig, mime in _IMAGE_SIGNATURES:
        if header.startswith(sig):
            # Special check for WEBP: RIFF header must also contain WEBP
            if sig == b'RIFF' and b'WEBP' not in header:
                continue
            return mime
    return None


def _detect_image_mime(file_path: str) -> str:
    """Detect the real MIME type of an image by reading its file header magic bytes.

    This avoids mismatches where the file extension says .png but the actual
    content is JPEG (or vice-versa), which causes Anthropic API to reject the
    request with an invalid_request_error.
    """
    try:
        with open(file_path, 'rb') as f:
            mime = _sniff_image_mime(f.read(16))
        if mime:
            return mime
    except Exception:
        pass
    # Fallback to extension-based guess
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type or 'application/octet-stream'


def image_path_to_b64(image_path, mime: bool = True) -> str:
    with open(image_path, 'rb') as image_file:
        b64 = base64.b64encode(image_file.read()).decode('utf-8')

    if mime:
        mime_type = _detect_image_mime(image_path)
        return f"data:{mime_type};base64,{b64}"

    return b64


def resolve_image_ref(image_ref: str, mime: bool = True) -> str:
    """
    将图像引用统一转换为可直接传入图像 API 的字符串。

    支持三种输入格式：
    - http:// / https:// URL   → 原样传递
    - data:...;base64,...      → 已是 base64 Data URI，原样传递
    - 本地文件路径             → 读取文件并转为 base64 Data URI

    Args:
        image_ref: 图像引用，可以是 URL、Data URI 或本地路径
        mime:      本地文件转 base64 时是否附加 MIME 前缀（默认 True）

    Returns:
        可直接传入图像 API 的字符串（URL 或 Data URI）
    """
    if image_ref.startswith(("http://", "https://")):
        return image_ref
    if image_ref.startswith("data:"):
        return image_ref

    return image_path_to_b64(image_ref, mime=mime)


# ------------------------------------------------------------
# Image reference → public URL helper (optional object storage)
# ------------------------------------------------------------
#
# `resolve_image_ref` (above) returns full-size base64 data URIs for local
# paths. With object storage configured, local images are uploaded and sent
# as public URLs instead:
#   1. 数 MB base64 串堆到 body 里可能撞反向代理的 body 上限（~10 MB）触发 HTTP 413
#   2. 部分服务的内容安全策略对 base64 内联图的扫描比 HTTP URL 更严
#
# 统一入口：`resolve_image_ref_to_url(path, upload_dir=...)`
#   - URL/data URI → passthrough
#   - 未配置对象存储 → 直接返回 base64 data URI（strict 模式报错）
#   - 本地路径 → 带重试地上传对象存储 → 返回 https URL，命中缓存复用
#   - 上传重试耗尽 → 回退到 full-size base64 data URI（不破坏存储暂时不可用场景）
#
# LLM 多模态调用通过 `resolve_image_ref_for_llm` 薄封装 delegate 过来，
# 生图/生视频 generator 直接用 `resolve_image_ref_to_url`。

# 路径级缓存：key = (abs_path, mtime_ns, size, upload_dir)
# 快速路径，命中后连文件都不用读。比旧 _llm_agent_image_url_cache（只按 abs_path）
# 更健壮：HITL 原地编辑 portrait 文件保持路径不变时，mtime 变化自动失效
_upload_cache: dict = {}

# 内容级缓存：key = (sha256, upload_dir)
# 路径级未命中时按 bytes 内容去重——不同路径但 bytes 相同的图（如 front.png 被
# 拷贝到多个 shot 目录）只上传一次。需先读文件算 hash，故仅在路径缓存 miss 时介入。
_content_cache: dict = {}

# 每个 upload_dir 逻辑名对应的远端目录，get_upload_dir 一次即可
_dir_resolved: dict = {}

# 对象存储上传重试配置
_UPLOAD_MAX_RETRY = 3
_UPLOAD_RETRY_BASE = 1.0  # 指数退避底数：1s → 2s → 4s


def invalidate_llm_agent_image_cache(image_path: str) -> None:
    """清除指定 abs_path 的所有上传缓存 entry（不限 upload_dir）。

    保留旧函数名，实际清除 _upload_cache 里 match abs_path 的所有 key；
    同时清除该文件当前内容对应的内容级缓存 entry，避免原地编辑后命中旧 URL。
    """
    abs_path = os.path.abspath(image_path)
    keys_to_drop = [k for k in _upload_cache if k[0] == abs_path]
    for k in keys_to_drop:
        _upload_cache.pop(k, None)

    try:
        with open(abs_path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        for k in [k for k in _content_cache if k[0] == sha]:
            _content_cache.pop(k, None)
    except OSError:
        pass


def storage_upload_b64_with_retry(img_b64: str, dir_name: str, filename: str) -> str:
    """带 3 次指数退避重试的对象存储图像上传。返回 public_url；全部失败后 raise 最后一次异常。

    未配置对象存储时直接抛 ``StorageDisabledError``，不重试。
    公共入口，给需要"自己做预处理"（如 AutoJudger 压缩图像）的调用方复用重试逻辑。
    一般生图/视频参考图建议直接用 ``resolve_image_ref_to_url``，自动处理路径/URL/
    data URI 三种输入并复用全局缓存。
    """
    if not storage_enabled():
        raise StorageDisabledError("object storage is disabled (storage.backend = none)")
    data = base64.b64decode(img_b64)
    # 调用方的文件名后缀只是命名约定（可能与内容不符），Content-Type 以实际 bytes 为准
    mime = _sniff_image_mime(data[:16]) or mimetypes.guess_type(filename)[0] or "image/png"
    last_exc: Exception | None = None
    for attempt in range(1, _UPLOAD_MAX_RETRY + 1):
        try:
            return upload_bytes(data, dir_name, filename, mime)
        except Exception as e:
            last_exc = e
            if attempt < _UPLOAD_MAX_RETRY:
                wait_s = _UPLOAD_RETRY_BASE * (2 ** (attempt - 1))
                logging.warning(
                    "Object storage upload retry %d/%d in %.1fs (%s: %s)",
                    attempt, _UPLOAD_MAX_RETRY, wait_s,
                    type(e).__name__, str(e)[:120],
                )
                time.sleep(wait_s)
            else:
                logging.warning(
                    "Object storage upload retry %d/%d failed (%s: %s)",
                    attempt, _UPLOAD_MAX_RETRY,
                    type(e).__name__, str(e)[:120],
                )
    assert last_exc is not None
    raise last_exc


def resolve_image_ref_to_url(
    image_ref: str,
    upload_dir: str = "video_ref_image",
    *,
    strict: bool = False,
) -> str:
    """把图像引用解析成可直接放进生成/理解请求 body 的字符串，配置了对象存储时优先公网 URL。

    - URL (http/https) / data URI → passthrough
    - 未配置对象存储：``strict=False``（默认）直接返回 base64 data URI；
      ``strict=True`` 抛 RuntimeError（给只接受公网 URL 的调用方用）
    - 本地路径 → 带重试地上传对象存储（3 次指数退避）→ 返回 https URL
    - 上传重试全部失败：``strict=False`` 回退 base64 data URI 保证流程不崩；
      ``strict=True`` 直接 raise 最后一次异常
    - 同一文件路径命中缓存（key = abs_path + mtime + size + upload_dir）则复用 URL

    Args:
        image_ref:  URL / data URI / 本地路径
        upload_dir: global.yaml ``storage.upload_dirs`` 里的目录逻辑名（默认 "video_ref_image"；
                    LLM 调用方传 "llm_agent_image"）
        strict:     True 时不回退 base64，未配置存储或上传失败直接 raise（仅 URL-only API 用）
    """
    if image_ref.startswith(("http://", "https://")):
        return image_ref
    if image_ref.startswith("data:"):
        return image_ref

    abs_path = os.path.abspath(image_ref)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image file not found: {abs_path}")

    if not storage_enabled():
        if strict:
            raise RuntimeError(
                "This generator requires publicly reachable image URLs; "
                "configure object storage (storage.backend=s3)"
            )
        logging.debug("Object storage disabled; sending %s inline as base64", abs_path)
        return image_path_to_b64(abs_path)

    # 缓存 key 含 mtime + size，原地编辑文件会自动失效重新上传
    try:
        st = os.stat(abs_path)
        cache_key = (abs_path, int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), st.st_size, upload_dir)
    except OSError:
        cache_key = None

    if cache_key is not None:
        cached = _upload_cache.get(cache_key)
        if cached:
            return cached

    with open(abs_path, "rb") as f:
        raw_bytes = f.read()
    mime_type = _detect_image_mime(abs_path)
    img_b64 = base64.b64encode(raw_bytes).decode("utf-8")

    # 内容级去重：路径缓存未命中，但若同内容（同 upload_dir）此前已上传，直接复用。
    # 覆盖"不同路径 / mtime/size 变化但 bytes 相同"的重复上传场景。
    content_key = (hashlib.sha256(raw_bytes).hexdigest(), upload_dir)
    content_cached = _content_cache.get(content_key)
    if content_cached:
        if cache_key is not None:
            _upload_cache[cache_key] = content_cached
        return content_cached

    try:
        from datetime import datetime

        dir_path = _dir_resolved.get(upload_dir)
        if dir_path is None:
            dir_path = get_upload_dir(upload_dir)
            _dir_resolved[upload_dir] = dir_path

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        basename = os.path.splitext(os.path.basename(abs_path))[0]
        # 防撞：项目里大量使用 "front.png" / "side.png" / "back.png" 等同名文件
        # （不同角色 / 不同 shot 共享 basename）。并发 asyncio.gather 上传时，
        # 若落到同一微秒 + 同 basename 会生成完全相同的 Object Key，
        # 第二次 PutObject 会覆盖第一次的 bytes，导致 pipeline 静默喂错图。
        # 加入 8 字符 uuid 后缀后碰撞概率降至 ~2^-32，实际可忽略。
        unique_id = uuid.uuid4().hex[:8]
        filename = f"refimg_{ts}_{unique_id}_{basename}.png"

        url = storage_upload_b64_with_retry(img_b64, dir_path, filename)
        if cache_key is not None:
            _upload_cache[cache_key] = url
        _content_cache[content_key] = url
        logging.info(
            "Ref image uploaded to object storage (upload_dir=%s): %s -> %s (%.1f KB)",
            upload_dir, abs_path, url, len(raw_bytes) / 1024,
        )
        return url
    except Exception as e:
        if strict:
            # 只接受公网 URL 的 API 不接受 base64，直接把最终异常冒泡给应用层重试，
            # 不做 base64 回退。
            raise
        logging.warning(
            "Object storage upload unavailable after retries (%s: %s); falling back to full-size base64 for %s",
            type(e).__name__, str(e)[:120], abs_path,
        )

    return f"data:{mime_type};base64,{img_b64}"


def resolve_image_ref_for_llm(image_ref: str) -> str:
    """LLM 多模态专用入口（薄封装）。

    和 `resolve_image_ref_to_url(ref, upload_dir="llm_agent_image")` 完全等价；
    保留此函数名以保持与 LLM 调用方（selectors、多模态 script）的向后兼容。
    """
    return resolve_image_ref_to_url(image_ref, upload_dir="llm_agent_image")


def pil_to_b64(image, mime: bool = True) -> str:
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    if mime:
        return f"data:image/png;base64,{b64}"

    return b64


def save_base64_image(b64_string, save_path):
    # If the base64 string has a data URL prefix, remove it
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]

    with open(save_path, 'wb') as image_file:
        image_file.write(base64.b64decode(b64_string))


# ── Script Reference Image utilities ──────────────────────────


def load_script_reference_images(working_dir: str) -> list[dict]:
    """Load script reference images manifest from working_dir/script_reference_images.json.
    Returns list of dicts with keys: id, filename, cos_url, local_path.
    Returns empty list if manifest doesn't exist or is invalid."""
    import json
    manifest_path = os.path.join(working_dir, "script_reference_images.json")
    if not os.path.isfile(manifest_path):
        return []
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[WARN] Failed to load script_reference_images.json: {e}")
        return []
    if not isinstance(data, list):
        print(f"[WARN] script_reference_images.json is not a list, ignoring")
        return []
    return [item for item in data if isinstance(item, dict)]


async def rewrite_script_image_refs(
    chat_model,
    script: str,
    reference_images: list[dict],
) -> str:
    """Use LLM multimodal call to identify and replace all references to uploaded
    reference images in the script with standardized script_reference_image_N format.
    
    This is called at the very beginning of _run_pipeline(), before any agent.
    The LLM sees both the images and the script text, so it can understand references
    like 'Image 0', '图片1', '第一张参考图', '那张城市夜景', etc.
    
    Returns the rewritten script. Falls back to original script on error.
    """
    if not reference_images:
        return script
    
    n = len(reference_images)
    
    system_prompt = f"""你是一个文本标准化助手。用户上传了 {n} 张参考图片（编号从 0 到 {n-1}），并在剧本中用各种方式引用它们。

你的任务：
1. 仔细阅读剧本文本和提供的参考图片
2. 找出剧本中所有对参考图片的引用（可能是 "Image 0"、"图片1"、"第一张图"、"第二张参考图"、"那张城市夜景" 等任意写法）
3. 将每个引用替换为标准格式 script_reference_image_N（N 是 0 开始的索引）
4. 除了替换图片引用之外，不要修改剧本的任何其他内容（包括标点、换行、空格等）
5. 直接输出替换后的完整剧本文本，不要添加任何解释、前缀或后缀

注意：如果剧本中没有引用任何参考图片，原样输出剧本即可。"""
    
    user_content = []
    user_content.append({
        "type": "text",
        "text": f"以下是用户上传的 {n} 张参考图片："
    })
    
    for i, img in enumerate(reference_images):
        user_content.append({
            "type": "text",
            "text": f"参考图片 {i} (script_reference_image_{i}):"
        })
        ref = img.get("cos_url", "") or img.get("local_path", "")
        if ref:
            user_content.append({
                "type": "image_url",
                "image_url": {"url": resolve_image_ref_for_llm(ref)}
            })
    
    user_content.append({
        "type": "text",
        "text": f"以下是需要标准化的剧本文本：\n\n{script}"
    })
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    
    try:
        response = await chat_model.ainvoke(messages)
        result = response if isinstance(response, str) else response.content
        if isinstance(result, list):
            result = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in result
            )
        if not isinstance(result, str):
            result = str(result)
        result = result.strip()
        if not result or len(result) < len(script) * 0.3:
            print(f"⚠️ rewrite_script_image_refs: LLM output too short, falling back to original")
            return script
        return result
    except Exception as e:
        print(f"⚠️ rewrite_script_image_refs failed: {e}, using original script")
        return script


def build_multimodal_script_content(
    script_text: str,
    reference_images: list[dict],
    wrap_tag: str = "SCRIPT",
) -> "list[dict] | str":
    """Build OpenAI-style multimodal content list from script text + reference images.
    
    If reference_images is empty/None, returns plain text string (fully backward compatible).
    Otherwise returns a list of content dicts with image_url entries built from each
    image's remote URL (``cos_url``) or local file,
    with labels using script_reference_image_N (not Image N) to avoid confusion
    with pipeline-internal Image N references.
    """
    if not reference_images:
        return f"<{wrap_tag}>\n{script_text}\n</{wrap_tag}>" if wrap_tag else script_text
    
    content = []
    content.append({
        "type": "text",
        "text": "[Script Reference Images]\nThe following images were uploaded as references with the script. "
                "The script text uses script_reference_image_N to refer to them.\n"
    })
    
    for i, img in enumerate(reference_images):
        content.append({
            "type": "text",
            "text": f"script_reference_image_{i}:"
        })
        ref = img.get("cos_url", "") or img.get("local_path", "")
        if ref:
            try:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": resolve_image_ref_for_llm(ref)}
                })
            except FileNotFoundError:
                content.append({
                    "type": "text",
                    "text": f"(⚠️ image unavailable: file not found)"
                })
                print(f"[WARN] build_multimodal_script_content: script_reference_image_{i} "
                      f"ref={ref!r} not found")
        else:
            content.append({
                "type": "text",
                "text": f"(⚠️ image unavailable: no cos_url and no local_path)"
            })
            print(f"[WARN] build_multimodal_script_content: script_reference_image_{i} "
                  f"has no cos_url and no local_path")
    
    if wrap_tag:
        content.append({"type": "text", "text": f"<{wrap_tag}>\n{script_text}\n</{wrap_tag}>"})
    else:
        content.append({"type": "text", "text": script_text})
    
    return content


def extract_script_ref_image_indices(text: str) -> list[int]:
    """Extract all script_reference_image_N indices from text.
    Uses regex on the standardized identifier (safe because this is LLM output, not user text).

    LLM 输出 / Storyboard / HITL 都可能把字段写成 None（例如 small variation
    的 shot 没有 lf_desc）。这里做 None / 空串兜底，下游统一拿到空列表，避免
    `re.findall(..., None)` 抛 ``TypeError: expected string or bytes-like object``。
    """
    import re
    if not text:
        return []
    return sorted(set(int(m) for m in re.findall(r'script_reference_image_(\d+)', text)))


def get_script_ref_image_urls(indices: list[int], ref_images: list[dict]) -> list[tuple[str, str]]:
    """Return (url_or_local_path, label) tuples for the given reference image indices."""
    pairs = []
    for idx in indices:
        if 0 <= idx < len(ref_images):
            url = ref_images[idx].get("cos_url", "") or ref_images[idx].get("local_path", "")
            if url:
                pairs.append((url, f"script_reference_image_{idx}"))
    return pairs


def strip_script_ref_image_tags(text: str) -> str:
    """Remove ``script_reference_image_N`` markers and surrounding artefacts.

    Video prompts should not reference script images because the video model
    never receives the actual image data.  Cleaning the text avoids confusing
    the model with dangling references.

    None / 空串安全：上游 motion_desc 等字段在某些路径上可能为 None，这里
    统一返回空串，避免 ``re.sub(..., None)`` 抛 TypeError。
    """
    import re
    if not text:
        return ""
    cleaned = re.sub(r'script_reference_image_\d+', '', text)
    cleaned = re.sub(r'参考\s*[、，,]', '', cleaned)
    cleaned = re.sub(r'[、，,]{2,}', '、', cleaned)
    return cleaned.strip()

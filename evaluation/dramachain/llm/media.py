"""Media utilities —— MIME 推断 + URL 下载成 data URI.

典型用法:
    from dramachain.llm.media import download_as_data_uri
    data_uri = await download_as_data_uri(client, "https://.../foo.mp4")
    # -> "data:video/mp4;base64,..."

默认接入了进程级 ``DataUriCache`` (SQLite on disk), 跨 run / 跨 marker 共享 ——
同一个 URL 全局只下载一次. 测试需要绕开时传 ``use_cache=False`` 或注入自定义
``DataUriCache`` 实例.
"""
from __future__ import annotations

import base64
import xml.etree.ElementTree as ET
import zlib
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from .data_uri_cache import DataUriCache


_VIDEO_EXT_TO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".3gp": "video/3gpp",
    ".3gpp": "video/3gpp",
}


def _valid_png(content: bytes) -> bool:
    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    seen_ihdr = False
    seen_idat = False
    idat_parts: list[bytes] = []
    while offset < len(content):
        if offset + 12 > len(content):
            return False
        length = int.from_bytes(content[offset:offset + 4], "big")
        chunk_type = content[offset + 4:offset + 8]
        data_start = offset + 8
        data_end = data_start + length
        chunk_end = data_end + 4
        if chunk_end > len(content):
            return False
        chunk_data = content[data_start:data_end]
        expected_crc = int.from_bytes(content[data_end:chunk_end], "big")
        if zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF != expected_crc:
            return False

        if not seen_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                return False
            if (
                int.from_bytes(chunk_data[:4], "big") <= 0
                or int.from_bytes(chunk_data[4:8], "big") <= 0
            ):
                return False
            seen_ihdr = True
        elif chunk_type == b"IHDR":
            return False

        if chunk_type == b"IDAT":
            seen_idat = True
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            if length != 0 or not seen_idat or chunk_end != len(content):
                return False
            try:
                return bool(zlib.decompress(b"".join(idat_parts)))
            except zlib.error:
                return False
        offset = chunk_end
    return False


_JPEG_SOF_MARKERS = {
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
}


def _valid_jpeg(content: bytes) -> bool:
    if len(content) < 10 or not content.startswith(b"\xff\xd8"):
        return False
    offset = 2
    seen_sof = False
    while offset < len(content):
        if content[offset] != 0xFF:
            return False
        while offset < len(content) and content[offset] == 0xFF:
            offset += 1
        if offset >= len(content):
            return False
        marker = content[offset]
        offset += 1
        if marker == 0xD9:
            return False
        if marker in range(0xD0, 0xD8) or marker == 0x01:
            continue
        if offset + 2 > len(content):
            return False
        length = int.from_bytes(content[offset:offset + 2], "big")
        if length < 2 or offset + length > len(content):
            return False
        segment_end = offset + length
        if marker in _JPEG_SOF_MARKERS:
            if length < 7:
                return False
            height = int.from_bytes(content[offset + 3:offset + 5], "big")
            width = int.from_bytes(content[offset + 5:offset + 7], "big")
            if width <= 0 or height <= 0:
                return False
            seen_sof = True
        elif marker == 0xDA:
            if not seen_sof:
                return False
            eoi = content.rfind(b"\xff\xd9")
            if eoi < segment_end:
                return False
            return not content[eoi + 2:].strip(b"\x00\t\r\n ")
        offset = segment_end
    return False


def _skip_gif_sub_blocks(content: bytes, offset: int) -> int | None:
    while offset < len(content):
        size = content[offset]
        offset += 1
        if size == 0:
            return offset
        if offset + size > len(content):
            return None
        offset += size
    return None


def _valid_gif(content: bytes) -> bool:
    if len(content) < 14 or content[:6] not in (b"GIF87a", b"GIF89a"):
        return False
    if (
        int.from_bytes(content[6:8], "little") <= 0
        or int.from_bytes(content[8:10], "little") <= 0
    ):
        return False
    packed = content[10]
    offset = 13
    if packed & 0x80:
        offset += 3 * (2 ** ((packed & 0x07) + 1))
    seen_image = False
    while offset < len(content):
        block_type = content[offset]
        offset += 1
        if block_type == 0x3B:
            return seen_image and offset == len(content)
        if block_type == 0x21:
            if offset >= len(content):
                return False
            offset += 1
            next_offset = _skip_gif_sub_blocks(content, offset)
            if next_offset is None:
                return False
            offset = next_offset
            continue
        if block_type != 0x2C or offset + 9 > len(content):
            return False
        descriptor = content[offset:offset + 9]
        offset += 9
        if (
            int.from_bytes(descriptor[4:6], "little") <= 0
            or int.from_bytes(descriptor[6:8], "little") <= 0
        ):
            return False
        if descriptor[8] & 0x80:
            offset += 3 * (2 ** ((descriptor[8] & 0x07) + 1))
        if offset >= len(content):
            return False
        offset += 1
        next_offset = _skip_gif_sub_blocks(content, offset)
        if next_offset is None:
            return False
        offset = next_offset
        seen_image = True
    return False


def _valid_webp(content: bytes) -> bool:
    if (
        len(content) < 20
        or not content.startswith(b"RIFF")
        or content[8:12] != b"WEBP"
        or int.from_bytes(content[4:8], "little") + 8 != len(content)
    ):
        return False
    offset = 12
    seen_image = False
    while offset < len(content):
        if offset + 8 > len(content):
            return False
        chunk_type = content[offset:offset + 4]
        chunk_size = int.from_bytes(content[offset + 4:offset + 8], "little")
        data_end = offset + 8 + chunk_size
        if data_end > len(content):
            return False
        if chunk_type in (b"VP8 ", b"VP8L", b"ANMF"):
            seen_image = True
        offset = data_end + (chunk_size % 2)
    return seen_image and offset == len(content)


def _valid_svg(content: bytes) -> bool:
    upper = content[:4096].upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        return False
    try:
        root = ET.fromstring(content)
    except (ET.ParseError, ValueError):
        return False
    return root.tag.rsplit("}", 1)[-1].lower() == "svg"


def infer_mime(url: str) -> str:
    """按 URL 扩展名推断 MIME. image 和 video 都识别; 兜底 image/jpeg.

    兜底是 image/jpeg 而非 application/octet-stream —— 无扩展名的媒体 URL 大多是图片.
    """
    lower = url.lower().split("?")[0]
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".svg"):
        return "image/svg+xml"
    for ext, mime in _VIDEO_EXT_TO_MIME.items():
        if lower.endswith(ext):
            return mime
    return "image/jpeg"


def _response_mime(response: httpx.Response, url: str) -> str:
    content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type.startswith(("image/", "video/")):
        return content_type
    return infer_mime(url)


async def _fetch_url_bytes(
    client: httpx.AsyncClient,
    url: str,
    max_bytes: int | None = None,
) -> tuple[str, bytes]:
    async with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        content_length = resp.headers.get("content-length")
        if max_bytes is not None and content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = None
            if declared_size is not None and declared_size > max_bytes:
                raise ValueError(
                    f"image download exceeds maximum size of {max_bytes} bytes: "
                    f"{declared_size}"
                )

        content = bytearray()
        async for chunk in resp.aiter_bytes():
            if max_bytes is not None and len(content) + len(chunk) > max_bytes:
                raise ValueError(
                    f"image download exceeds maximum size of {max_bytes} bytes"
                )
            content.extend(chunk)
        return _response_mime(resp, url), bytes(content)


async def _fetch_and_encode(
    client: httpx.AsyncClient,
    url: str,
    max_bytes: int | None = None,
) -> str:
    """Plain (uncached) download + base64 encode. Single source of truth for the wire op."""
    mime, content = await _fetch_url_bytes(client, url, max_bytes=max_bytes)
    b64 = base64.b64encode(content).decode()
    return f"data:{mime};base64,{b64}"


async def download_as_data_uri(
    client: httpx.AsyncClient,
    url: str,
    *,
    use_cache: bool = True,
    cache: "DataUriCache | None" = None,
    max_bytes: int | None = None,
) -> str:
    """下载 URL 并转成 data URI, MIME 按扩展名推断 (image/* 或 video/*).

    用于: 后端只接受 base64 多模态输入的 provider (模型配置 download_images=True),
    在 build_request 前把 URL 批量下成 data URI.

    参数:
        client: httpx.AsyncClient —— 调用方自带的客户端; cache 模块本身不持有 client.
        use_cache: 默认 True. 命中本地 SQLite 时跳过网络.
        cache: 显式注入 DataUriCache 实例 (用于测试隔离). 不传则使用模块级单例.
    """
    # 已经是 data URI 的直接原样返回, 不要再当 URL 去 HTTP GET.
    # 这类 URL 通常是已内联的本地图片, base64 体积可达数 MB,
    # 远超 httpx 的 MAX_URL_LENGTH (64KB) 上限, 直接 client.get 会抛 InvalidURL("URL too long"); 同时也避免污染 SQLite 缓存.
    if url and url.lstrip().startswith("data:"):
        return url.strip()

    if use_cache and cache is None:
        # Lazy import — avoids importing aiosqlite at module load for users who pass
        # use_cache=False everywhere.
        try:
            from .data_uri_cache import _default_cache
        except ImportError:  # 未装 aiosqlite：退化为不缓存
            use_cache = False
        else:
            cache = await _default_cache()

    if not use_cache:
        return await _fetch_and_encode(client, url, max_bytes=max_bytes)
    return await cache.get_or_fetch(client, url, max_bytes=max_bytes)


_IMAGE_VALIDATORS = {
    "image/png": _valid_png,
    "image/jpeg": _valid_jpeg,
    "image/gif": _valid_gif,
    "image/webp": _valid_webp,
    "image/svg+xml": _valid_svg,
}


def _sniff_image_mime(content: bytes, declared: str | None = None) -> str | None:
    """按字节识别图片 MIME：先验 declared，再逐个试其余类型；都不是图片返回 None。"""
    validator = _IMAGE_VALIDATORS.get(declared)
    if validator is not None and validator(content):
        return declared

    for sniffed, check in _IMAGE_VALIDATORS.items():
        if sniffed != declared and check(content):
            return sniffed

    return None

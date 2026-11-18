"""图像 IO + 共享工具函数.

所有工具公用：
- `open_image_from_ctx`：根据 img_idx 或显式 path/URL 从 ToolContext.images 读图
- `file_to_data_uri`：本地文件 → data:image/png;base64,... URI
- `save_output_png`：把 PIL.Image 存到 ctx.work_dir 并返回路径
- `cap_image_size`：若图像最长边 > 2048px，按比例缩放（避免 data URI 过大）
- `normalize_bbox_xyxy_0_1000`：把 0-1000 归一化 bbox 转像素坐标
- `smart_resize`：借鉴 qwen-agent image_zoom_in 的 pixel-factor 最小 / 最大像素约束
- `load_font_with_cjk_fallback`：探测系统 CJK 字体；让 draw_bbox / count_marker 等工具
  支持中文 label 不出豆腐块
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import httpx
from PIL import Image, ImageFont

from dramachain import mediaref

if TYPE_CHECKING:
    from PIL import ImageDraw


logger = logging.getLogger(__name__)


# ── 图像大小约束 ─────────────────────────────────────────────────────────
MAX_OUTPUT_LONG_EDGE = 2048
"""工具产出图像的最大长边（像素）。超过则等比缩放，避免 data URI > 10MB。"""

# qwen-agent image_zoom_in_reason 的 smart_resize 参数
ZOOM_IMAGE_FACTOR = 28
ZOOM_MIN_PIXELS = 100 * 28 * 28
ZOOM_MAX_PIXELS = 1280 * 28 * 28


def _iter_candidate_paths(value: str) -> Iterable[str]:
    """把可能的输入形态（URL / 本地路径 / file://）展开成候选路径。"""
    if not isinstance(value, str):
        return
    yield value
    local = mediaref.local_path(value)
    if local and local != value:
        yield local


# 视频扩展名白名单（与 video_tools._VIDEO_EXTS 一致）
# 用于 open_image_from_ctx 的 fast-fail：image_* 工具拿到视频路径时给一个可操作的错误，
# 而不是让 PIL 走完一遍 IO + try-open 再抛模糊的「无法解析为图像」。
_VIDEO_EXTS_GUARD: frozenset[str] = frozenset(
    {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".flv"}
)


def open_image_from_ctx(
    images: list[str],
    img_idx: int | None = None,
    image_arg: str | None = None,
    timeout: float = 30.0,
) -> Image.Image:
    """从 ToolContext.images 或显式参数取图。

    优先级：`image_arg`（显式传入路径 / URL）> `img_idx`（索引 images 列表）> 默认 img_idx=0
    本地路径直接 PIL.open；URL 用 httpx 同步下载到内存再 PIL.open。

    Raises
    ------
    ValueError
        索引越界 / 传入值无法解析为图像。
    """
    candidate: str | None = None

    if image_arg is not None and isinstance(image_arg, str) and image_arg.strip():
        candidate = image_arg.strip()
    elif img_idx is not None:
        try:
            idx = int(img_idx)
        except (TypeError, ValueError) as e:
            raise ValueError(f"img_idx 不是整数: {img_idx!r}") from e
        if not (0 <= idx < len(images)):
            raise ValueError(
                f"img_idx={idx} 越界；当前可见图像数={len(images)}"
            )
        candidate = images[idx]
    else:
        if not images:
            raise ValueError("ToolContext.images 为空且未显式传入 image 参数")
        candidate = images[0]

    # 视频扩展名 fast-fail（在任何 IO 前）：image_* 工具拿到视频路径时，给一个
    # **可操作**的错误（明确告知 LLM 这是视频不是图），而不是让 PIL 抛模糊的
    # 「无法解析为图像」。常见误用场景：ctx.images 里有视频路径占位（给视频工具用），
    # LLM 按"原图 idx=0"直觉调 image_zoom_in_tool_reason 等工具就会撞上来。
    if not candidate.startswith(("http://", "https://", "data:")):
        ext = Path(candidate.split("?", 1)[0]).suffix.lower()
        if ext in _VIDEO_EXTS_GUARD:
            hint = (
                f"img_idx 拿到的是视频路径而不是图像（路径: {candidate[:120]}，扩展名 {ext}）。"
                f"该索引是视频路径占位（给 video_extract_frame / video_ocr_frame 等视频工具用），"
                f"不是图。请改用指向图像的 img_idx；需要视频画面时先用 video_extract_frame 抽帧。"
            )
            raise ValueError(hint)

    # URL：下载到内存
    if candidate.startswith(("http://", "https://")):
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(candidate)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")

    # data URI（必须在本地文件检查之前判定，否则 Path(data_uri).exists() 会因字符串
    # 超过 PATH_MAX 抛 OSError: [Errno 36] File name too long）
    if candidate.startswith("data:") and "," in candidate:
        _, b64 = candidate.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

    # 本地文件
    for p in _iter_candidate_paths(candidate):
        try:
            pth = Path(p)
            if pth.exists():
                return Image.open(pth).convert("RGB")
        except OSError:
            # 防御：候选路径过长 / 包含非法字符时 exists() 可能抛 OSError，跳过即可
            continue

    raise ValueError(f"无法解析为图像: {candidate[:120]}")


def file_to_data_uri(image_path: str | Path) -> str:
    """本地文件 → data URI。PNG 默认；其他后缀按 mime 映射。"""
    p = Path(image_path)
    suffix = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(suffix, "image/png")
    data = p.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def cap_image_size(
    img: Image.Image, max_long_edge: int = MAX_OUTPUT_LONG_EDGE
) -> Image.Image:
    """若长边超过 max_long_edge，等比缩放。保持原图不变（返回新对象）。"""
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge:
        return img
    scale = max_long_edge / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def save_output_png(
    img: Image.Image,
    work_dir: Path,
    step: int,
    tool_name: str,
    *,
    cap_size: bool = True,
) -> Path:
    """把 PIL.Image 存到 `work_dir/step_<step>_<tool>.png`，返回绝对路径。"""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if cap_size:
        img = cap_image_size(img)
    safe_tool = tool_name.replace("/", "_")
    path = work_dir / f"step_{step:02d}_{safe_tool}.png"
    img.save(path, format="PNG", optimize=True)
    return path.resolve()


def normalize_bbox_xyxy_0_1000(
    bbox: list[int | float], img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """把 0-1000 归一化 bbox 转换为整数像素坐标；输出 (x1, y1, x2, y2) clamp 到图像边界。

    若坐标顺序颠倒（x1>x2 或 y1>y2），自动交换。
    """
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        raise ValueError(f"bbox 必须是长度 4 的列表: {bbox!r}")
    x1n, y1n, x2n, y2n = (float(v) for v in bbox)
    x1n, x2n = sorted([x1n, x2n])
    y1n, y2n = sorted([y1n, y2n])
    x1 = max(0, min(img_w, int(round(x1n / 1000.0 * img_w))))
    x2 = max(0, min(img_w, int(round(x2n / 1000.0 * img_w))))
    y1 = max(0, min(img_h, int(round(y1n / 1000.0 * img_h))))
    y2 = max(0, min(img_h, int(round(y2n / 1000.0 * img_h))))
    if x2 <= x1:
        x2 = min(img_w, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h, y1 + 1)
    return x1, y1, x2, y2


def smart_resize(
    h: int, w: int,
    factor: int = ZOOM_IMAGE_FACTOR,
    min_pixels: int = ZOOM_MIN_PIXELS,
    max_pixels: int = ZOOM_MAX_PIXELS,
) -> tuple[int, int]:
    """借鉴 qwen-agent 的 smart_resize：把 (h, w) 规整到 factor 的倍数，并约束总像素区间。

    返回 (new_h, new_w)。
    """
    # 向上取整到 factor 倍数
    def round_by_factor(n: int, f: int) -> int:
        return max(f, int(round(n / f)) * f)

    h_bar = round_by_factor(h, factor)
    w_bar = round_by_factor(w, factor)
    total = h_bar * w_bar
    if total > max_pixels:
        beta = (h * w / max_pixels) ** 0.5
        h_bar = max(factor, int(h / beta) // factor * factor)
        w_bar = max(factor, int(w / beta) // factor * factor)
    elif total < min_pixels:
        beta = (min_pixels / (h * w)) ** 0.5
        h_bar = int(h * beta // factor + 1) * factor
        w_bar = int(w * beta // factor + 1) * factor
    return h_bar, w_bar


def short_hash(data: bytes, n: int = 8) -> str:
    """工具日志里给输入产物做一个短哈希，方便人工对账。"""
    return hashlib.sha1(data).hexdigest()[:n]


# ── 字体加载（draw_bbox / count_marker 等画字工具共用）──────────────────────
#
# DejaVuSans 与 ImageFont.load_default() 都不含中文字形，中文 label 会变成豆腐块（空白方块）；
# 故先探测系统已装的 CJK 字体（按优先级试候选路径），失败再退化到 DejaVu / 默认。
#
# 部署侧建议（任一即可让中文 label 正常）：
#   - Debian/Ubuntu:  apt install fonts-noto-cjk    或   fonts-wqy-zenhei
#   - CentOS/RHEL:    yum install wqy-zenhei-fonts / google-noto-cjk-fonts / google-droid-fonts
#   - 显式指定字体: 设环境变量 DRAMACHAIN_CJK_FONT_PATH=/abs/path/to/some.ttf
#   - CJK 字体不含 ASCII glyph 时的 Latin 兜底字体: DRAMACHAIN_LATIN_FONT_PATH=/abs/path/to/latin.ttf
#
# 探测结果在模块级缓存（`_RESOLVED_CJK_FONT_PATH`），避免每次画图都做 IO 扫描。

# 候选 CJK 字体绝对路径（按优先级试，第一个 isfile 的就用）。覆盖 Debian/Ubuntu/
# CentOS/RHEL/macOS 常见安装位置。
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    # Debian / Ubuntu
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    # CentOS / RHEL
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/adobe-source-han-sans/SourceHanSansSC-Regular.otf",
    "/usr/share/fonts/google-droid-fonts/DroidSansFallback.ttf",
    "/usr/share/fonts/fandol/FandolHei-Regular.otf",
    "/usr/share/fonts/cjkuni-uming/uming.ttc",
    # macOS（本地 dev 也兼容）
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
)

# 非 CJK 兜底字体名（PIL 会在 fontconfig 字体目录里搜索；中文仍会变方块，但 ASCII 仍可读）
_FALLBACK_FONT_NAMES: tuple[str, ...] = (
    "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf",
)

# 探测结果缓存：None = 还没解析；str = 找到的 CJK 字体路径；False = 扫过但都没找到
_RESOLVED_CJK_FONT_PATH: "str | None | bool" = None


def _resolve_cjk_font_path() -> "str | None":
    """探测系统 CJK 字体路径；找到一个就缓存返回。

    优先级：``$DRAMACHAIN_CJK_FONT_PATH`` > 候选列表逐项 isfile()。
    都没有 → 返回 None 并打 warning（之后绘字会退化成 DejaVu，中文显示为方块）。
    """
    global _RESOLVED_CJK_FONT_PATH
    if _RESOLVED_CJK_FONT_PATH is not None:
        # 已经探测过 —— True/str 直接返回路径，False 表示扫过没找到
        return _RESOLVED_CJK_FONT_PATH if isinstance(_RESOLVED_CJK_FONT_PATH, str) else None

    override = os.environ.get("DRAMACHAIN_CJK_FONT_PATH", "").strip()
    if override and os.path.isfile(override):
        _RESOLVED_CJK_FONT_PATH = override
        logger.info("[font] 用 DRAMACHAIN_CJK_FONT_PATH 指定的 CJK 字体: %s", override)
        return override

    for path in _CJK_FONT_CANDIDATES:
        if os.path.isfile(path):
            _RESOLVED_CJK_FONT_PATH = path
            logger.info("[font] 解析到 CJK 字体: %s", path)
            return path

    _RESOLVED_CJK_FONT_PATH = False
    logger.warning(
        "[font] 未找到任何 CJK 字体（draw_bbox / count_marker 的中文 label 会显示为空白方块）。"
        "请安装 fonts-noto-cjk / wqy-zenhei / google-droid-fonts 等任一，"
        "或设置 DRAMACHAIN_CJK_FONT_PATH=/abs/path/to/your.ttf 显式指定。"
    )
    return None


def _try_load_latin_font(size: int) -> "ImageFont.FreeTypeFont | None":
    """尽力加载一个**有 ASCII glyph 覆盖**的 Latin 字体（DejaVuSans 等）.

    只在系统 CJK 字体（如 DroidSansFallback）**不含** Latin glyphs 时才需要 ——
    用作 `MixedCJKLatinFont` 的 ASCII 兜底。找不到时返回 None（让 mixed font 整体
    退化到单字体，ASCII 渲染会变 tofu，但至少 CJK 仍可见）。
    """
    explicit_latin = os.environ.get("DRAMACHAIN_LATIN_FONT_PATH", "").strip()
    if explicit_latin and os.path.isfile(explicit_latin):
        try:
            return ImageFont.truetype(explicit_latin, size=size)
        except (OSError, IOError):
            pass

    # 常见 Latin 字体绝对路径 + PIL 全局 lookup（fontconfig 时也兼容）
    paths = [
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/google-droid-fonts/DroidSans.ttf",
    ]
    for p in paths:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except (OSError, IOError):
                continue
    for name in _FALLBACK_FONT_NAMES:
        try:
            return ImageFont.truetype(name, size=size)
        except (OSError, IOError):
            continue
    return None


# 已知**同时包含 CJK + 完整 Latin glyph** 的 CJK 字体文件名子串（不区分大小写）.
# 命中其中任一 → 单字体即可正确渲染中英文混排，不需要额外 Latin 兜底。
# 不命中（如 DroidSansFallback / FandolHei 等"CJK-only fallback"）→ 必须叠 Latin 字体,
# 否则 ASCII 显示成 .notdef tofu。
_CJK_FONTS_WITH_LATIN_COVERAGE: tuple[str, ...] = (
    "notosanscjk",      # NotoSansCJK-*.ttc / .otf —— 含完整 Latin
    "noto sans cjk",
    "sourcehansans",    # Source Han Sans —— 含完整 Latin
    "source han sans",
    "wqy-zenhei",       # 文泉驿正黑 —— 含 Latin
    "wqy-microhei",     # 文泉驿微米黑
    "wqy zen hei",
    "pingfang",         # macOS PingFang
    "stheiti",          # macOS STHeiti
)


def _font_has_ascii_glyphs(font: "ImageFont.FreeTypeFont") -> bool:
    """判定 CJK 字体是否有真正的 ASCII glyph（vs 仅 `.notdef` tofu）.

    用字体文件名做白名单匹配 —— 比基于像素 / bbox 的启发式更稳：
    - DroidSansFallback、FandolHei、cjkuni-uming 等 fallback-only 字体 → 返回 False
      （需叠 Latin 字体）
    - NotoSansCJK / wqy / SourceHanSans / PingFang 等 → 返回 True（自身够用）
    """
    try:
        path = (getattr(font, "path", "") or "").lower()
        return any(kw in path for kw in _CJK_FONTS_WITH_LATIN_COVERAGE)
    except Exception:
        return False  # 不确定 → 保守地叠 Latin 字体（多一次加载开销但渲染正确）


class MixedCJKLatinFont:
    """复合字体：CJK 字符走 CJK 字体，ASCII 字符走 Latin 字体（如需要）.

    解决 DroidSansFallback 等"CJK-only"字体把 ASCII 渲染成 tofu 的坑（DroidSansFallback.ttf
    不含真正 ASCII glyph，只有 .notdef 方框；而 DejaVuSans 不含 CJK glyph）。
    本类在 draw_text/getbbox 时按字符派发,
    让中文+数字+字母混排的 label 都能正确显示。

    若 CJK 字体本身已有 ASCII 覆盖（NotoSansCJK / wqy-zenhei 等都有），则
    `latin` 字段为 None，所有字符走 `cjk`，零开销。
    """

    def __init__(self, cjk_font: "ImageFont.FreeTypeFont",
                 latin_font: "ImageFont.FreeTypeFont | None",
                 size: int) -> None:
        self.cjk = cjk_font
        self.latin = latin_font  # None 表示 cjk 已含 ASCII，不需要 fallback
        self.size = size

    def _font_for(self, ch: str) -> "ImageFont.FreeTypeFont":
        # ASCII（含 0-9 / A-Z / a-z / 空格 / 标点）→ Latin 字体（若有）；其它走 CJK
        if self.latin is not None and ord(ch) < 0x80:
            return self.latin
        return self.cjk

    def getbbox(self, text: str) -> tuple[int, int, int, int]:
        """计算 mixed-font 渲染后的紧致 bbox（左上 x0,y0；右下 x1,y1）.

        与单字体 ImageFont.getbbox 同样的语义：(x0, y0, x1, y1)，y 含 baseline 上下空间。
        每个字符按其归属字体取宽，纵向 max-extent 取所有字符并集（保 baseline 对齐）。
        """
        if not text:
            return (0, 0, 0, 0)
        cursor_x = 0
        y_top = float("inf")
        y_bot = float("-inf")
        x_first = None
        for ch in text:
            f = self._font_for(ch)
            cb = f.getbbox(ch)
            if x_first is None:
                x_first = cursor_x + cb[0]
            y_top = min(y_top, cb[1])
            y_bot = max(y_bot, cb[3])
            cursor_x += cb[2] - cb[0]
        # 把 y 取整避免后续传给 PIL 的 rectangle 时出现非整数边
        return (int(x_first or 0), int(y_top), int(cursor_x), int(y_bot))

    def draw_text(self, draw: "ImageDraw.ImageDraw", xy: tuple[int, int],
                  text: str, fill) -> None:
        """逐字符 draw，自动按字符切换字体."""
        x, y = xy
        for ch in text:
            f = self._font_for(ch)
            draw.text((x, y), ch, font=f, fill=fill)
            cb = f.getbbox(ch)
            x += cb[2] - cb[0]


def load_font_with_cjk_fallback(size: int) -> "MixedCJKLatinFont":
    """加载支持中英文混排的字体（按字符自动分派 CJK / Latin）.

    返回 :class:`MixedCJKLatinFont` —— `getbbox(text)` / `draw_text(draw, xy, text, fill)`
    两个方法替代直接的 `font.getbbox` / `draw.text(..., font=font)`。

    探测优先级：
    1. CJK 字体：``$DRAMACHAIN_CJK_FONT_PATH`` > `_CJK_FONT_CANDIDATES` 列表（NotoSansCJK / wqy /
       SourceHanSans / DroidSansFallback / FandolHei 等）
    2. Latin 字体：仅当 CJK 字体**没有真 ASCII glyph**（用 `_font_has_ascii_glyphs` 启发式
       判断）时才加载额外 Latin 字体（DejaVuSans / Liberation / DroidSans 等）。这样
       中文+数字+字母混排的 label 不会出现"中文 OK 但 ASCII 是 tofu"的乱码。
    3. 全部找不到 → 用 ImageFont.load_default()（极小 bitmap），不再 mix。

    返回值不是 PIL 字体对象 —— 调用方需用
    `font.getbbox(text)` 和 `font.draw_text(draw, xy, text, fill)`，不能用
    `draw.text(..., font=font, fill=...)`（PIL 不认识 MixedCJKLatinFont）。
    """
    cjk_path = _resolve_cjk_font_path()
    cjk_font: "ImageFont.FreeTypeFont | None" = None
    if cjk_path:
        try:
            cjk_font = ImageFont.truetype(cjk_path, size=size)
        except (OSError, IOError) as e:
            logger.warning("[font] 加载 CJK 字体 %s 失败: %s；继续降级", cjk_path, e)

    if cjk_font is None:
        # 没 CJK 字体 → 退到任意可用字体，不 mix（中文还是 tofu，但至少英文可读）
        for name in _FALLBACK_FONT_NAMES:
            try:
                cjk_font = ImageFont.truetype(name, size=size)
                return MixedCJKLatinFont(cjk_font, latin_font=None, size=size)
            except (OSError, IOError):
                continue
        # 极端兜底
        default_font = ImageFont.load_default()
        return MixedCJKLatinFont(default_font, latin_font=None, size=size)

    # 有 CJK 字体 —— 检查是否还需要 Latin fallback
    if _font_has_ascii_glyphs(cjk_font):
        # CJK 字体本身已含真 ASCII（NotoSansCJK / wqy 等都覆盖），不需要 mix
        return MixedCJKLatinFont(cjk_font, latin_font=None, size=size)

    # CJK 字体只有 .notdef tofu 给 ASCII（如 DroidSansFallback），需要 Latin 兜底
    latin_font = _try_load_latin_font(size)
    if latin_font is None:
        logger.warning(
            "[font] CJK 字体 %s 不含 ASCII glyph 且找不到 Latin 兜底字体；"
            "数字/字母仍会显示为 tofu。装 dejavu-sans-fonts / liberation-sans-fonts 即可解决。",
            getattr(cjk_font, "path", "?"),
        )
    return MixedCJKLatinFont(cjk_font, latin_font=latin_font, size=size)

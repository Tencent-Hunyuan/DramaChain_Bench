"""API routes for concatenating final videos across multiple tasks (拼接多集).

Lets the user pick several tasks' ``final_video.mp4`` outputs and stitch them
into one video, optionally prepending a black title card (e.g. 《第一集》,
white text on black) before each episode.
"""

import asyncio
import json
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ..config import CONCAT_OUTPUT_DIR, child_path
from ..helpers import (
    is_hidden_batch_entry,
    iter_task_metas,
    load_meta,
    read_json,
    refresh_status,
    rel,
    write_json,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# CJK-capable font for title cards (preferred order). FandolSong-Bold reads as
# a more refined "宋体" episode title; FandolHei-Bold is a clean sans fallback.
# Final fallback is Droid Sans Fallback; None → clear error surfaced to UI.
_FONT_CANDIDATES = [
    "/usr/share/fonts/fandol/FandolSong-Bold.otf",
    "/usr/share/fonts/fandol/FandolHei-Bold.otf",
    "/usr/share/fonts/fandol/FandolHei-Regular.otf",
    "/usr/share/fonts/google-droid-fonts/DroidSansFallback.ttf",
]


def _resolve_title_font() -> str | None:
    for f in _FONT_CANDIDATES:
        if os.path.isfile(f):
            return f
    return None


# ── Saved-output index (persist stitched videos with a renameable name) ──

_INDEX_PATH = os.path.join(CONCAT_OUTPUT_DIR, "_index.json")


def _load_index() -> list[dict]:
    data = read_json(_INDEX_PATH)
    return data if isinstance(data, list) else []


def _save_index(items: list[dict]) -> None:
    write_json(_INDEX_PATH, items)


def _iter_subtask_dirs(batch_dir: str):
    """Yield (subtask_name, subtask_dir) for real subtasks under a batch_dir."""
    if not batch_dir or not os.path.isdir(batch_dir):
        return
    for entry in sorted(os.listdir(batch_dir)):
        sd = os.path.join(batch_dir, entry)
        if not os.path.isdir(sd):
            continue
        if entry.startswith("_shared__") or entry.startswith(".") or is_hidden_batch_entry(entry):
            continue
        yield entry, sd


@router.get("/api/concat/videos")
async def api_list_concat_videos(favorites_only: bool = Query(default=False)):
    """List every available final video across all (non-archived) tasks.

    Returns a flat list of selectable clips, each tied to a task + subtask.
    When ``favorites_only`` is set, only favorited tasks are included.
    """
    items: list[dict] = []
    for tid, meta in iter_task_metas(include_deleted=False):
        if meta.get("status") in ("archived",):
            continue
        if favorites_only and not meta.get("favorited"):
            continue
        bd = meta.get("batch_dir")
        if not bd or not os.path.isdir(bd):
            continue
        task_name = meta.get("task_name") or tid
        subtask_clips = []
        for sname, sd in _iter_subtask_dirs(bd):
            fvp = os.path.join(sd, "final_video.mp4")
            if os.path.isfile(fvp):
                subtask_clips.append({
                    "subtask_name": sname,
                    "video_url": rel(fvp),
                    "size_mb": round(os.path.getsize(fvp) / (1024 * 1024), 2),
                    "mtime": int(os.path.getmtime(fvp)),
                })
        if subtask_clips:
            items.append({
                "task_id": tid,
                "task_name": task_name,
                "submitted_at": meta.get("submitted_at"),
                "status": meta.get("status"),
                "favorited": bool(meta.get("favorited")),
                "clips": subtask_clips,
            })
    # newest tasks first
    items.sort(key=lambda t: t.get("submitted_at") or "", reverse=True)
    return {"tasks": items}


class ConcatItem(BaseModel):
    task_id: str
    subtask_name: str
    title: str | None = None  # black title card text; empty/None → no card


class ConcatRequest(BaseModel):
    items: list[ConcatItem]
    add_title_cards: bool = True
    title_duration: float = 2.5
    output_name: str | None = None


def _resolve_clip_path(item: ConcatItem) -> str:
    """Resolve and validate a clip's final_video.mp4 path (must stay inside the task's batch dir)."""
    meta = refresh_status(load_meta(item.task_id))
    bd = meta.get("batch_dir")
    if not bd or not os.path.isdir(bd):
        raise HTTPException(404, f"任务 {item.task_id} 的工作目录不存在")
    sd = child_path(os.path.normpath(bd), item.subtask_name, "子任务名称")
    fvp = os.path.join(sd, "final_video.mp4")
    if not os.path.isfile(fvp):
        raise HTTPException(404, f"子任务 {item.subtask_name} 无 final_video.mp4")
    return fvp


def _bundled_ffmpeg() -> str | None:
    """The ffmpeg binary moviepy ships (imageio-ffmpeg) — it has libx264,
    unlike the host's /usr/bin/ffmpeg. Prefer it for the concat re-encode."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _ffprobe_video_info(path: str) -> dict:
    """Return {w, h, fps_token, fps, duration, has_audio} via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("未找到 ffprobe")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe 失败: {out.stderr[:300]}")
    data = json.loads(out.stdout or "{}")
    w = h = None
    fps_token = "25/1"
    has_audio = False
    for st in data.get("streams", []):
        ctype = st.get("codec_type")
        if ctype == "video" and w is None:
            w = st.get("width")
            h = st.get("height")
            rfr = st.get("r_frame_rate") or st.get("avg_frame_rate") or "25/1"
            if rfr and rfr != "0/0":
                fps_token = rfr
        elif ctype == "audio":
            has_audio = True
    if not w or not h:
        raise RuntimeError("ffprobe 未能解析视频分辨率")
    try:
        num, _, den = fps_token.partition("/")
        fps_val = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps_val = 25.0
    try:
        duration = float(data.get("format", {}).get("duration") or 0.0)
    except (ValueError, TypeError):
        duration = 0.0
    return {"w": int(w), "h": int(h), "fps_token": fps_token,
            "fps": round(fps_val, 3), "duration": duration, "has_audio": has_audio}


def _render_title_png(text: str, w: int, h: int, font_path: str, out_png: str) -> None:
    """Render white, centered, word-wrapped title text on a black W×H PNG.

    Vertical centering uses the font's ascent/descent so glyphs are never
    clipped, and CJK characters get subtle letter-spacing for a title look.
    """
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_size = max(40, int(h / 8))
    font = ImageFont.truetype(font_path, font_size)
    char_gap = max(2, int(font_size * 0.14))   # inter-character spacing
    line_gap = int(font_size * 0.32)           # inter-line spacing
    max_width = w * 0.84

    def _char_w(ch: str) -> float:
        return font.getlength(ch)

    def _line_w(s: str) -> float:
        if not s:
            return 0.0
        return sum(_char_w(c) for c in s) + char_gap * (len(s) - 1)

    # Wrap: honor explicit newlines, then greedily wrap each paragraph.
    lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        cur = ""
        for ch in para:
            if cur and _line_w(cur + ch) > max_width:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        lines.append(cur)

    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    total_h = line_h * len(lines) + line_gap * max(0, len(lines) - 1)
    y = (h - total_h) // 2
    for line in lines:
        cx = (w - _line_w(line)) / 2
        for ch in line:
            # anchor "la": x is the glyph's left edge, y is the ascender top —
            # so each line occupies exactly ascent+descent and is never cut.
            draw.text((cx, y), ch, font=font, fill=(255, 255, 255), anchor="la")
            cx += _char_w(ch) + char_gap
        y += line_h + line_gap
    img.save(out_png)


def _run_concat_ffmpeg(resolved: list[dict], add_title_cards: bool,
                       title_duration: float, out_path: str) -> dict:
    """Stitch videos in a SINGLE native ffmpeg pass (scale/pad/fps normalize +
    concat filter). Far faster than moviepy's per-frame Python pipe.

    ``resolved`` is a list of {"path": abs_mp4, "title": str|None}.
    """
    exe = _bundled_ffmpeg()
    if not exe:
        raise RuntimeError("未找到可用的 ffmpeg")
    font = _resolve_title_font()

    infos = [_ffprobe_video_info(r["path"]) for r in resolved]
    if not infos:
        raise RuntimeError("没有可用的视频片段")
    target_w, target_h = infos[0]["w"], infos[0]["h"]
    fps_token = infos[0]["fps_token"]
    target_fps = infos[0]["fps"]
    title_dur = max(0.5, float(title_duration or 2.5))

    tmpdir = tempfile.mkdtemp(prefix="concat_", dir=CONCAT_OUTPUT_DIR)
    try:
        input_args: list[str] = []
        chains: list[str] = []
        seg_labels: list[str] = []
        total_duration = 0.0
        idx = 0  # ffmpeg input index counter

        def _add_video_norm(in_idx: int, seg: int):
            chains.append(
                f"[{in_idx}:v]scale={target_w}:{target_h}:"
                f"force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"setsar=1,fps={fps_token},format=yuv420p[v{seg}]"
            )

        seg = 0
        for r, info in zip(resolved, infos):
            title = (r.get("title") or "").strip()
            # ── optional title card ──
            if add_title_cards and title:
                if not font:
                    raise RuntimeError(
                        "未找到可用的中文字体，无法生成标题卡片。"
                        "请在服务器安装中文字体或关闭标题卡片选项。"
                    )
                card_png = os.path.join(tmpdir, f"card_{seg}.png")
                _render_title_png(title, target_w, target_h, font, card_png)
                input_args += ["-loop", "1", "-t", f"{title_dur}", "-i", card_png]
                card_v_idx = idx; idx += 1
                input_args += ["-f", "lavfi", "-t", f"{title_dur}",
                               "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
                card_a_idx = idx; idx += 1
                _add_video_norm(card_v_idx, seg)
                chains.append(
                    f"[{card_a_idx}:a]aformat=sample_rates=44100:"
                    f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{seg}]"
                )
                seg_labels.append(seg)
                total_duration += title_dur
                seg += 1

            # ── the episode video ──
            input_args += ["-i", r["path"]]
            ep_idx = idx; idx += 1
            _add_video_norm(ep_idx, seg)
            if info["has_audio"]:
                chains.append(
                    f"[{ep_idx}:a]aformat=sample_rates=44100:"
                    f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{seg}]"
                )
            else:
                dur = info["duration"] or 1.0
                input_args += ["-f", "lavfi", "-t", f"{dur}",
                               "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
                sil_idx = idx; idx += 1
                chains.append(
                    f"[{sil_idx}:a]aformat=sample_rates=44100:"
                    f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{seg}]"
                )
            seg_labels.append(seg)
            total_duration += info["duration"]
            seg += 1

        n_seg = seg
        concat_inputs = "".join(f"[v{s}][a{s}]" for s in range(n_seg))
        chains.append(f"{concat_inputs}concat=n={n_seg}:v=1:a=1[outv][outa]")
        filter_complex = ";".join(chains)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass

        cmd = [exe, "-y", *input_args,
               "-filter_complex", filter_complex,
               "-map", "[outv]", "-map", "[outa]",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k",
               "-movflags", "+faststart",
               out_path]

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60 * 60)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg 拼接失败: {proc.stderr[-800:]}")
        if not os.path.isfile(out_path):
            raise RuntimeError("ffmpeg 完成但未生成输出文件")

        return {"width": target_w, "height": target_h, "fps": target_fps,
                "duration": round(total_duration, 2)}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_concat(resolved: list[dict], add_title_cards: bool,
                title_duration: float, out_path: str) -> dict:
    """Dispatch: native ffmpeg single-pass (fast), moviepy fallback on error.

    ``resolved`` is a list of {"path": abs_mp4, "title": str|None}.
    """
    try:
        return _run_concat_ffmpeg(resolved, add_title_cards, title_duration, out_path)
    except Exception as e:
        # A missing-font / no-video error should surface, but tooling problems
        # (ffprobe/ffmpeg quirks) fall back to the slower moviepy path.
        logger.warning("ffmpeg 拼接路径失败，回退 moviepy: %s", e)
        return _run_concat_moviepy(resolved, add_title_cards, title_duration, out_path)


def _run_concat_moviepy(resolved: list[dict], add_title_cards: bool,
                        title_duration: float, out_path: str) -> dict:
    """Fallback moviepy concatenation (slower; full re-encode via frame pipe)."""
    from moviepy import (
        ColorClip,
        CompositeVideoClip,
        TextClip,
        VideoFileClip,
        concatenate_videoclips,
    )

    font = _resolve_title_font()

    opened: list = []  # everything we must close in finally
    try:
        video_clips: list = []
        for r in resolved:
            clip = VideoFileClip(r["path"])
            opened.append(clip)
            video_clips.append(clip)

        if not video_clips:
            raise ValueError("没有可用的视频片段")

        target_w, target_h = video_clips[0].size
        target_fps = video_clips[0].fps or 24
        title_dur = max(0.5, float(title_duration or 2.5))
        font_size = max(36, int(target_h / 9))

        sequence: list = []
        for r, clip in zip(resolved, video_clips):
            title = (r.get("title") or "").strip()
            if add_title_cards and title:
                if not font:
                    raise RuntimeError(
                        "未找到可用的中文字体，无法生成标题卡片。"
                        "请在服务器安装中文字体或关闭标题卡片选项。"
                    )
                bg = ColorClip(size=(target_w, target_h), color=(0, 0, 0),
                               duration=title_dur)
                opened.append(bg)
                txt = TextClip(
                    font=font,
                    text=title,
                    font_size=font_size,
                    color="white",
                    method="caption",
                    size=(int(target_w * 0.8), None),
                    text_align="center",
                ).with_duration(title_dur).with_position("center")
                opened.append(txt)
                card = CompositeVideoClip([bg, txt]).with_fps(target_fps)
                opened.append(card)
                sequence.append(card)

            c = clip
            cw, ch = c.size
            if cw != target_w or ch != target_h:
                c = c.resized((target_w, target_h))
                opened.append(c)
            if c.fps and c.fps != target_fps:
                c = c.with_fps(target_fps)
                opened.append(c)
            sequence.append(c)

        final = concatenate_videoclips(sequence, method="compose")
        opened.append(final)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass

        final.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            preset="veryfast",
            fps=target_fps,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
            logger=None,
        )
        duration = float(getattr(final, "duration", 0) or 0)
        return {"width": target_w, "height": target_h, "fps": target_fps,
                "duration": round(duration, 2)}
    finally:
        for c in opened:
            try:
                c.close()
            except Exception:
                pass


@router.post("/api/concat/run")
async def api_run_concat(req: ConcatRequest):
    """Concatenate the selected final videos (with optional title cards)."""
    if not req.items:
        raise HTTPException(400, "请至少选择一个视频片段")
    if len(req.items) > 50:
        raise HTTPException(400, "一次最多拼接 50 个片段")

    resolved: list[dict] = []
    for item in req.items:
        path = _resolve_clip_path(item)
        resolved.append({"path": path, "title": item.title})

    out_id = uuid.uuid4().hex[:12]
    out_path = os.path.join(CONCAT_OUTPUT_DIR, f"concat_{out_id}.mp4")

    try:
        info = await asyncio.to_thread(
            _run_concat, resolved, req.add_title_cards,
            req.title_duration, out_path,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("视频拼接失败")
        raise HTTPException(500, f"拼接失败: {e}")

    if not os.path.isfile(out_path):
        raise HTTPException(500, "拼接完成但未生成输出文件")

    # Persist a renameable record so the user can view it later.
    name = (req.output_name or "").strip() or f"多集拼接 {datetime.now().strftime('%m-%d %H:%M')}"
    name = name[:100]
    record = {
        "id": out_id,
        "name": name,
        "file": os.path.basename(out_path),
        "video_url": rel(out_path),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "clip_count": len(resolved),
        "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
        "items": [{"task_id": it.task_id, "subtask_name": it.subtask_name,
                   "title": it.title or ""} for it in req.items],
        **info,
    }
    index = _load_index()
    index.append(record)
    _save_index(index)

    return {"ok": True, **record}


# ── Saved-output management ──────────────────────────────────

@router.get("/api/concat/outputs")
async def api_list_concat_outputs():
    """List previously stitched videos (newest first), dropping missing files."""
    index = _load_index()
    out: list[dict] = []
    changed = False
    for rec in index:
        fpath = os.path.join(CONCAT_OUTPUT_DIR, rec.get("file", ""))
        if not rec.get("file") or not os.path.isfile(fpath):
            changed = True  # prune stale records
            continue
        out.append(rec)
    if changed:
        _save_index(out)
    out.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return {"outputs": out}


class RenameOutputRequest(BaseModel):
    name: str


@router.post("/api/concat/outputs/{out_id}/rename")
async def api_rename_concat_output(out_id: str, req: RenameOutputRequest):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(400, "名称不能为空")
    if len(name) > 100:
        raise HTTPException(400, "名称不能超过 100 字符")
    index = _load_index()
    found = None
    for rec in index:
        if rec.get("id") == out_id:
            rec["name"] = name
            found = rec
            break
    if not found:
        raise HTTPException(404, "拼接视频不存在")
    _save_index(index)
    return {"ok": True, "id": out_id, "name": name}


@router.delete("/api/concat/outputs/{out_id}")
async def api_delete_concat_output(out_id: str):
    index = _load_index()
    kept: list[dict] = []
    removed = None
    for rec in index:
        if rec.get("id") == out_id:
            removed = rec
        else:
            kept.append(rec)
    if not removed:
        raise HTTPException(404, "拼接视频不存在")
    fpath = os.path.join(CONCAT_OUTPUT_DIR, removed.get("file", ""))
    fpath_norm = os.path.normpath(fpath)
    if fpath_norm.startswith(os.path.normpath(CONCAT_OUTPUT_DIR) + os.sep) and os.path.isfile(fpath_norm):
        try:
            os.remove(fpath_norm)
        except OSError as e:
            logger.warning("删除拼接文件失败: %s", e)
    _save_index(kept)
    return {"ok": True}

"""视频关键帧提取（可选上传对象存储）。

供 Judger 和其他 "视频 → 多帧图片" 降级路径调用。
"""

from __future__ import annotations

import base64
import datetime
import logging
import os
import tempfile
import urllib.request

from dramachain_agent.utils.object_storage import get_upload_dir, storage_enabled, upload_bytes


def extract_video_frames_as_urls(
    video_path_or_url: str,
    max_frames: int = 8,
    force_base64: bool = False,
) -> list[str]:
    """从视频中均匀提取关键帧，压缩为 JPEG。

    - 配置了对象存储时上传并返回 HTTP URL（适合需要外链的 VLM）。
    - 未配置对象存储或 ``force_base64=True`` 时直接返回 ``data:image/jpeg;base64,...``。
    - 上传失败的单帧会回退为 base64 data URI。

    用于不支持视频输入的模型（如 Claude），把视频转成一组图片输入送进 VLM。
    """
    import cv2

    use_storage = not force_base64 and storage_enabled()
    frame_dir = get_upload_dir("judger_frame") if use_storage else ""

    is_url = video_path_or_url.startswith(("http://", "https://"))
    local_path = video_path_or_url
    tmp_path: str | None = None

    if is_url:
        suffix = ".mp4"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp.close()
        tmp_path = tmp.name
        try:
            urllib.request.urlretrieve(video_path_or_url, tmp_path)
            local_path = tmp_path
        except Exception as e:
            logging.warning("无法下载视频 URL 用于帧提取: %s — %s", video_path_or_url[:120], e)
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return []

    cap = cv2.VideoCapture(local_path)
    if not cap.isOpened():
        logging.warning("无法打开视频进行帧提取: %s", local_path[:120])
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return []

    n = min(max_frames, total_frames)
    indices = [int(i * (total_frames - 1) / max(n - 1, 1)) for i in range(n)]
    if len(indices) != len(set(indices)):
        indices = sorted(set(indices))

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    video_id = os.path.splitext(os.path.basename(video_path_or_url))[0][:40]

    frame_urls: list[str] = []
    for frame_seq, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        if not use_storage:
            frame_urls.append(f"data:image/jpeg;base64,{b64}")
            continue

        filename = f"frame_{ts}_{video_id}_{frame_seq}.png"
        try:
            url = upload_bytes(buf.tobytes(), frame_dir, filename, "image/jpeg")
        except Exception as e:
            logging.warning("Object storage upload failed for extracted frame %d: %s", frame_seq, e)
            url = None

        if url:
            frame_urls.append(url)
        else:
            frame_urls.append(f"data:image/jpeg;base64,{b64}")

    cap.release()
    if tmp_path:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    url_count = sum(1 for u in frame_urls if u.startswith("http"))
    logging.info(
        "从视频提取了 %d 帧 (%d 远端 URL, %d base64): %s",
        len(frame_urls), url_count, len(frame_urls) - url_count,
        video_path_or_url[:80],
    )
    return frame_urls

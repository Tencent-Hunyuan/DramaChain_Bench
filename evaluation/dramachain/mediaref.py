"""媒体引用解析：判断一个媒体引用是否指向本地文件。

样本里的媒体可以写远端 URL（http/https）、data URI、本地路径或 file:// URI；
各处统一用 local_path 取本地路径，免得各写一套前缀判断、边界行为不一致。
"""
from __future__ import annotations

import urllib.parse
from typing import Any, Optional


def local_path(ref: Any) -> Optional[str]:
    """返回媒体引用对应的本地文件路径；远端 URL、data URI 与非字符串返回 None。

    file:// URI（含 file://localhost/…）按 URL 规则解析并还原 %xx 转义，指向别的主机的返回 None；
    不带协议的引用原样当路径；其它 scheme:// 引用一律视为远端。
    不检查文件是否存在，需要时由调用方 os.path.isfile。
    """
    if not isinstance(ref, str) or not ref:
        return None
    head = ref[:8].lower()                      # 只看开头：data URI 可能上百 MB，不整串转小写
    if head.startswith("file:"):
        try:
            parts = urllib.parse.urlsplit(ref)
        except ValueError:
            return None
        if parts.netloc.lower() not in ("", "localhost"):
            return None
        return urllib.parse.unquote(parts.path) or None
    if head.startswith(("http://", "https://", "data:")) or "://" in ref:
        return None
    return ref

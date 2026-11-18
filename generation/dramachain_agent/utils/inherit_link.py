"""Hardlink-with-copy-fallback helper for cross-task asset inheritance.

The materialization layer in ``pipelines/inherited_assets.py`` and
``shared_batch.py``'s artifact copying both want the same primitive:

  1. Try ``os.link(src, dst)`` — instant, zero disk space, source can be
     deleted later without affecting the destination (hardlink semantics).

  2. Fall back to ``shutil.copy2(src, dst)`` when:
     - ``OSError`` with ``errno=EXDEV`` (cross-filesystem)
     - ``OSError`` with ``errno=EPERM`` (filesystem doesn't allow hardlinks,
       e.g. some FUSE mounts)
     - The destination already exists (idempotent — hardlink would refuse but
       we want to leave the existing file alone).

The fallback is logged at INFO level so users diagnosing magnified disk usage
can find out why a particular task didn't get hardlinks.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
from typing import Literal

log = logging.getLogger(__name__)

LinkMethod = Literal["hardlink", "copy", "skipped"]


def link_or_copy(src: str, dst: str, *, overwrite: bool = False) -> LinkMethod:
    """Materialize ``src`` at ``dst`` via hardlink if possible, copy otherwise.

    Args:
        src: existing source file path.
        dst: destination path. Parent directory will be created.
        overwrite: if False (default) and dst already exists, return "skipped"
            without touching anything. Idempotent. If True, an existing dst is
            replaced.

    Returns:
        "hardlink" / "copy" / "skipped".

    Raises:
        FileNotFoundError: if ``src`` does not exist.
        OSError: for failures other than EXDEV/EPERM (e.g. permission denied
            on the destination directory).
    """
    if not os.path.exists(src):
        raise FileNotFoundError(f"link_or_copy: source does not exist: {src}")

    if os.path.exists(dst):
        if not overwrite:
            return "skipped"
        # User asked to overwrite. Best-effort remove (leaves dirs alone — caller
        # should not pass a directory as dst).
        try:
            os.remove(dst)
        except IsADirectoryError:
            raise OSError(f"link_or_copy: dst is a directory, refusing to overwrite: {dst}")

    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # 1) Try hardlink (fast path)
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
            # Not a "fall back" condition — re-raise.
            raise
        log.info(
            "link_or_copy: os.link failed (errno=%d, %s); falling back to copy2: %s -> %s",
            e.errno,
            errno.errorcode.get(e.errno, "?"),
            src,
            dst,
        )

    # 2) Fall back to copy2 (preserves mtime/permissions)
    shutil.copy2(src, dst)
    return "copy"


def link_or_copy_tree(src_dir: str, dst_dir: str, *, overwrite: bool = False) -> dict[str, int]:
    """Recursively materialize a directory tree.

    All regular files under ``src_dir`` are linked or copied into ``dst_dir``,
    preserving the relative structure. Directories are created as plain
    directories (never hardlinked).

    Returns a counter dict::

        {"hardlink": N, "copy": M, "skipped": K}

    Symlinks are followed (treated as their targets) — this matches the
    pipeline's expectation that on-disk assets are real files.
    """
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"link_or_copy_tree: source is not a directory: {src_dir}")

    counts = {"hardlink": 0, "copy": 0, "skipped": 0}
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        target_root = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(target_root, exist_ok=True)

        for fname in files:
            src_path = os.path.join(root, fname)
            dst_path = os.path.join(target_root, fname)
            method = link_or_copy(src_path, dst_path, overwrite=overwrite)
            counts[method] += 1

    return counts


__all__ = ["link_or_copy", "link_or_copy_tree", "LinkMethod"]

"""Per-task stdout/stderr tee for parallel pipeline runs.

When ``batch.run_single_task`` is invoked concurrently via
``asyncio.gather`` (``--parallel >= 2``), every task's ``print()`` and
``logging`` output interleaves on the single subprocess stdout, making it
impossible to split the unified log per-subtask post-hoc by regex. This
module installs an idempotent wrapper on ``sys.stdout`` / ``sys.stderr``
that routes each write to BOTH:

  1. the original process-level stream (the unified ``{task_id}.log`` the
     web server already collects), unchanged, and
  2. an additional per-task file resolved at write time via
     ``contextvars.ContextVar`` — so each asyncio Task's writes land in its
     own ``working_dir/run.log`` while still appearing in the unified log.

``contextvars`` are copied automatically by ``asyncio.create_task``, so a
``redirect_task_to_file()`` set inside one task does not leak to its
siblings even though they share the same underlying ``sys.stdout`` object.

The Tee must be installed BEFORE any module calls ``logging.basicConfig``
— otherwise the ``StreamHandler`` captures the un-wrapped reference and
bypasses the per-task file.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import sys
from typing import IO, Optional


_task_log_file: contextvars.ContextVar[Optional[IO]] = contextvars.ContextVar(
    "_task_log_file", default=None
)


class _TeeStream:
    """Stream wrapper: writes pass through to ``base`` and additionally to
    a per-task file resolved via the ``_task_log_file`` ContextVar."""

    def __init__(self, base: IO):
        self._base = base

    def write(self, data) -> int:
        n = self._base.write(data)
        f = _task_log_file.get()
        if f is not None:
            try:
                f.write(data)
                f.flush()
            except Exception:
                pass
        return n

    def flush(self) -> None:
        try:
            self._base.flush()
        except Exception:
            pass
        f = _task_log_file.get()
        if f is not None:
            try:
                f.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        try:
            return self._base.isatty()
        except Exception:
            return False

    def fileno(self):
        return self._base.fileno()

    def __getattr__(self, name):
        return getattr(self._base, name)


def install_tee() -> None:
    """Wrap ``sys.stdout`` / ``sys.stderr`` once. Safe to call repeatedly."""
    if not isinstance(sys.stdout, _TeeStream):
        sys.stdout = _TeeStream(sys.stdout)
    if not isinstance(sys.stderr, _TeeStream):
        sys.stderr = _TeeStream(sys.stderr)


def _same_file(a_fileno: int, b_fileno: int) -> bool:
    try:
        sa, sb = os.fstat(a_fileno), os.fstat(b_fileno)
        return sa.st_ino == sb.st_ino and sa.st_dev == sb.st_dev
    except OSError:
        return False


@contextlib.contextmanager
def redirect_task_to_file(path: str, mode: str = "a"):
    """Within this asyncio Task only, also write stdout/stderr to ``path``.

    If the process-level stdout already targets the same physical file
    (e.g. the parent launched this subprocess with stdout redirected to
    the same per-subtask ``run.log``), skip opening — every line would
    otherwise appear twice.
    """
    install_tee()
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    except OSError:
        pass

    try:
        f = open(path, mode, encoding="utf-8", buffering=1)
    except OSError:
        yield None
        return

    try:
        base = sys.stdout._base if isinstance(sys.stdout, _TeeStream) else sys.stdout
        if hasattr(base, "fileno") and _same_file(f.fileno(), base.fileno()):
            f.close()
            yield None
            return
    except Exception:
        pass

    token = _task_log_file.set(f)
    try:
        yield f
    finally:
        _task_log_file.reset(token)
        try:
            f.flush()
            f.close()
        except Exception:
            pass

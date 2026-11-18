"""命令行：``dramachain-agent export`` / ``python -m dramachain_agent.export``。

退出码：0 已写出样本；1 没有可导出的样本（不写文件，已有的输出文件保持原样）；2 参数、输入路径或
输出路径有误（含输出文件已存在而没给 ``--overwrite``、输出位置不可写）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import List, Optional, Sequence

from .layout import ExportInputError
from .rules import CONTENT_TYPES, PARADIGMS
from .samples import STAGE_CHOICES, ExportOptions, ExportResult, ExportUsageError, export_samples

_SCOPE_ORDER = [("storyboard", "single"), ("image", "single"), ("image", "cross"), ("video", "single"),
                ("video", "cross"), ("episode", "single")]


def _positive_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {text}")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dramachain-agent export",
        description="Turn generation run directories into evaluation samples (JSONL) for DramaChain Bench.")
    p.add_argument("--runs", nargs="+", required=True, metavar="PATH",
                   help="batch directories, single run directories, or directories that contain batch "
                        "directories (searched recursively); _shared__* directories are skipped")
    p.add_argument("--out", required=True, metavar="FILE", help="output JSONL file")
    p.add_argument("--stage", choices=STAGE_CHOICES,
                   help="stage to export (default: per batch, the stage of the first component that varies: "
                        "LLM -> storyboard, image -> image, video -> video and episode; all stages otherwise)")
    p.add_argument("--paradigm", choices=PARADIGMS,
                   help="paradigm written into every sample (default: from the run configuration, "
                        "per shot from the shot files)")
    p.add_argument("--content-type", choices=CONTENT_TYPES,
                   help="content type of every sample (default: from keywords in style.txt, else anime)")
    p.add_argument("--drama-id", metavar="ID",
                   help="drama id of every sample; only for runs of a single script (default: the script id)")
    p.add_argument("--episode", type=_positive_int, metavar="N",
                   help="episode number of every sample; only for runs of a single script "
                        "(default: _ep<N> at the end of the script id, else 1)")
    p.add_argument("--relative", action="store_true",
                   help="write media paths relative to the directory of --out instead of absolute")
    p.add_argument("--limit", type=_positive_int, metavar="N", help="write at most N samples")
    p.add_argument("--overwrite", action="store_true", help="replace FILE if it exists")
    return p


def _output_problem(out: str, overwrite: bool) -> Optional[str]:
    """输出位置不可用的原因（一行说明）；可用时返回 None。"""
    if os.path.isdir(out):
        return f"--out is a directory: {out}"
    if os.path.exists(out) and not overwrite:
        return f"{out} exists (pass --overwrite to replace it)"
    parent = os.path.dirname(out) or "."
    while not os.path.exists(parent):
        parent = os.path.dirname(parent)
    if not os.path.isdir(parent):
        return f"cannot create the output directory: {parent} is not a directory"
    if not os.access(parent, os.W_OK | os.X_OK):
        return f"cannot write to {parent}"
    return None


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _write_jsonl(path: str, samples: List[dict]) -> None:
    """先写同目录临时文件再替换：中途失败不留半截输出；权限按当前 umask 设成常规新建文件的样子。"""
    out_dir = os.path.dirname(path) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".export-", suffix=".jsonl.part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        os.chmod(tmp, 0o666 & ~_current_umask())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _print_report(result: ExportResult) -> None:
    err = sys.stderr
    for rep in result.batches:
        where = rep.path or "(runs given on their own)"
        stages = ",".join(rep.stages) if rep.stages else "none"
        print(f"batch {where}: {rep.runs} run(s), stages {stages} [{rep.reason}]", file=err)
    for warning in result.warnings:
        print(f"warning: {warning}", file=err)
    print(f"samples: {len(result.samples)}", file=err)
    keys = _SCOPE_ORDER + sorted(k for k in result.counts if k not in _SCOPE_ORDER)
    for stage, scope in keys:
        if result.counts.get((stage, scope)):
            print(f"  {stage}/{scope}: {result.counts[(stage, scope)]}", file=err)
    if result.truncated:
        print(f"  dropped by --limit: {result.truncated}", file=err)
    if result.skips:
        print("skipped:", file=err)
        for reason, n in sorted(result.skips.items()):
            print(f"  {reason}: {n}", file=err)
    if result.notes:
        print("notes:", file=err)
        for note, n in sorted(result.notes.items()):
            if n:
                print(f"  {note}: {n}", file=err)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out = os.path.abspath(args.out)
    problem = _output_problem(out, args.overwrite)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    opts = ExportOptions(stage=args.stage, paradigm=args.paradigm, content_type=args.content_type,
                         drama_id=args.drama_id, episode=args.episode,
                         relative_to=os.path.dirname(out) if args.relative else None, limit=args.limit)
    try:
        result = export_samples(args.runs, opts)
    except (ExportInputError, ExportUsageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_report(result)
    if not result.samples:
        kept = f"; {out} left unchanged" if os.path.exists(out) else ""
        print(f"nothing written: no samples to export{kept}", file=sys.stderr)
        return 1
    try:
        _write_jsonl(out, result.samples)
    except OSError as e:
        print(f"error: cannot write {out}: {e.strerror or e}", file=sys.stderr)
        return 2
    print(f"wrote {len(result.samples)} sample(s) to {out}", file=sys.stderr)
    return 0

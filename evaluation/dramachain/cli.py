"""命令行入口：python -m dramachain <命令>。

  run     批量评测（--mode agentic | mock）
  models  列出预设判官模型及其密钥是否已设置
  schema  查看维度体系
  dims    对一条样本做门控，列出启用与屏蔽的维度
  prompt  打印某个维度的判分 prompt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional

from dramachain import _tmpdir
from dramachain.contract import Sample
from dramachain.llm import gateway, registry
from dramachain.pipeline import MODES, STAGE_DEFAULT_MODELS, load_samples, models_for, run_pipeline
from dramachain.schema import STAGE_DIMS, get_schema, masked_dims, select_active_dims

STAGES = tuple(STAGE_DIMS)
# prompt 预览用的最小合成样本的示例题面（预览不带媒体与取证结果）
_PREVIEW_PROMPT = "中景，程默在柜台后擦拭茶盏，听见门响后抬头望向门口，说：“欢迎光临。”"


def _fail(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 2


def _positive_int(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {text}")
    return n


def _split_models(text: Optional[str]) -> Optional[List[str]]:
    models = list(dict.fromkeys(m.strip() for m in (text or "").split(",") if m.strip()))
    return models or None


def _sample_from_json(text: str, **defaults: Any) -> Sample:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"--sample is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError("--sample must be a JSON object")
    if not data.get("prompt_id"):
        data["prompt_id"] = "cli_sample"
    for k, v in defaults.items():
        data.setdefault(k, v)
    return Sample.from_dict(data)


def _agentic_preflight(markers: Iterable[str]) -> List[str]:
    """逐个检查要用的判官模型：未知模型、模型配置文件有误、缺密钥、适配器不支持的配置。返回错误信息，空表示都能用。"""
    errors: List[str] = []
    for m in markers:
        try:
            config = registry.resolve(m)
        except registry.ConfigError as e:            # 配置文件坏了，所有模型都受影响，报一次即可
            return [str(e)]
        except ValueError as e:                      # 未知模型；消息里带已知模型列表
            errors.append(str(e))
            continue
        if not gateway.available(m):
            errors.append(f"missing credentials for {m}: set {config.get('api_key_env')}")
            continue
        try:
            gateway.get_call_handles(m)
        except ValueError as e:
            errors.append(str(e))
    return errors


def _cmd_run(args) -> int:
    models = _split_models(args.model)
    try:
        samples = load_samples(args.input)
    except (OSError, ValueError, TypeError) as e:
        return _fail(f"cannot load samples from {args.input}: {e}")
    if args.stage:
        samples = [s for s in samples if s.stage == args.stage]
    if not samples:
        return _fail(f"no samples to evaluate in {args.input}" + (f" for stage {args.stage}" if args.stage else ""))
    if models and args.mode != "agentic":
        print(f"warning: --model only applies to agentic mode; ignored in {args.mode} mode", file=sys.stderr)

    if args.mode == "agentic":
        errors = _agentic_preflight(dict.fromkeys(m for s in samples for m in models_for(s, models)))
        if errors:
            return _fail("\n".join(errors))

    index = asyncio.run(run_pipeline(
        args.input, out_dir=args.out, mode=args.mode, models=models, concurrency=args.concurrency,
        tool_concurrency=args.tool_concurrency, stage=args.stage, samples=samples))
    print(f"done: {index['total_samples']} samples, mode={index['mode']}")
    for d in index["dramas"]:
        for st in d["subtasks"]:
            print(f"  [{st['subtask_id']}] n={st['n']} failed={st['n_failed']} avg={st['avg_overall']}")
    print(f"index: {os.path.join(args.out, 'index.json')}")
    return 0


def _cmd_models(args) -> int:
    try:
        entries = registry.list_models()
    except registry.ConfigError as e:
        return _fail(str(e))
    rows = []
    for e in entries:
        env = e["api_key_env"]
        key = f"{'set' if e['key_set'] else 'missing'} ({env})" if env else "none"
        rows.append([e["marker"], str(e["adapter"]), str(e["model"]), f"key: {key}",
                     f"video: {'yes' if e['supports_video'] else 'no'}"])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]) - 1)] if rows else []
    for r in rows:
        print("  ".join([c.ljust(w) for c, w in zip(r, widths)] + [r[-1]]))
    print("stage defaults (agentic): "
          + ", ".join(f"{st}={','.join(ms)}" for st, ms in STAGE_DEFAULT_MODELS.items()))
    print(f"custom models: {registry.OPENAI_COMPAT_PREFIX}<model_id> (reads OPENAI_BASE_URL / OPENAI_API_KEY), "
          "or a JSON file in DRAMACHAIN_MODELS_FILE")
    return 0


def _cmd_schema(args) -> int:
    sch = get_schema()
    if args.stage:
        dims = sch["stage_dims"].get(args.stage, [])
        n_l2 = sum(len(l1["L2"]) for l1 in dims)
        print(f"stage={args.stage}: {len(dims)} L1 groups / {n_l2} L2 dimensions")
        for l1 in dims:
            print(f"  [{l1['key']}] {l1['name']} (axis {l1['axis']}, scope={l1['scope']})")
            for l2 in l1["L2"]:
                pgate = f" paradigms={l2['paradigms']}" if l2.get("paradigms") else ""
                dlg = " dialogue" if l2.get("dialogue") else ""
                multi = " multi-image" if l2.get("needs_multi_img") else ""
                print(f"      - {l2['k']} {l2['name']} [{l2['tier']}]{pgate}{dlg}{multi}")
    else:
        for stage, dims in sch["stage_dims"].items():
            n_l2 = sum(len(l1["L2"]) for l1 in dims)
            print(f"  {stage}: {len(dims)} L1 / {n_l2} L2")
    return 0


def _cmd_dims(args) -> int:
    """给定一条样本（JSON），打印门控后启用与屏蔽的维度。"""
    try:
        s = _sample_from_json(args.sample)
    except ValueError as e:
        return _fail(str(e))
    active = [d["k"] for d in select_active_dims(s)]
    masked = [d["k"] for d in masked_dims(s, active)]
    print(f"sample={s.prompt_id} stage={s.stage} scope={s.shot_scope} paradigm={s.paradigm}")
    print(f"active ({len(active)}): {', '.join(active)}")
    print(f"masked ({len(masked)}): {', '.join(masked)}")
    return 0


def _stage_dim(stage: str, key: str) -> Optional[Dict[str, Any]]:
    """在该阶段全部维度里找叶子维度，字段与 select_active_dims 的返回一致。"""
    for l1 in STAGE_DIMS.get(stage, []):
        for l2 in l1["L2"]:
            if l2["k"] == key:
                return {"stage": stage, "l1_key": l1["key"], "l1_name": l1["name"], "scope": l1["scope"],
                        "naDim": l1.get("naDim", False), **l2}
    return None


def _cmd_prompt(args) -> int:
    from dramachain.judges.agentic import NO_MEDIA_KIND, build_judge_prompt
    from dramachain.judges.base import JudgeRequest

    dim = _stage_dim(args.stage, args.dim)
    if dim is None:
        return _fail(f"unknown dimension {args.dim} for stage {args.stage} "
                     f"(list them with: python -m dramachain schema --stage {args.stage})")
    if args.sample:
        try:
            sample = _sample_from_json(args.sample, stage=args.stage)
        except ValueError as e:
            return _fail(str(e))
        if sample.stage != args.stage:
            return _fail(f"--sample has stage={sample.stage} but --stage is {args.stage}")
    else:
        sample = Sample(prompt_id="prompt_preview", stage=args.stage, paradigm="fflf2v", shot_scope=dim["scope"],
                        prompt=_PREVIEW_PROMPT, meta_info={"has_dialogue": True})
    # 优先用门控后的维度定义；被门控掉（范式、多图等不适用）时退回该阶段的原始定义
    dim = next((d for d in select_active_dims(sample) if d["k"] == args.dim), dim)
    req = JudgeRequest(sample=sample, dim=dim, evidence={}, media=None)
    print(build_judge_prompt(req, media_kind=NO_MEDIA_KIND))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dramachain",
        description="DramaChain Bench: score short-drama generation with an agentic judge (default) "
                    "or offline mock scores.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="evaluate a file of samples")
    pr.add_argument("--input", required=True, help="samples as JSONL (or a .json list / {\"samples\": [...]})")
    pr.add_argument("--out", default="runs", help="output directory (default: runs)")
    pr.add_argument("--mode", default="agentic", choices=MODES,
                    help="agentic (default) or mock (offline self-check, calls no model)")
    pr.add_argument("--model", metavar="M1[,M2]",
                    help="judge model(s) for agentic mode; several models are averaged per dimension "
                         "(default: per-stage preset, see `dramachain models`)")
    pr.add_argument("--stage", choices=STAGES, help="only evaluate samples of this stage")
    pr.add_argument("--concurrency", type=_positive_int, default=4, help="samples evaluated in parallel (default: 4)")
    pr.add_argument("--tool-concurrency", type=_positive_int, default=4,
                    help="evidence tools run in parallel per sample (default: 4)")
    pr.set_defaults(func=_cmd_run)

    pm = sub.add_parser("models", help="list preset judge models and whether their API keys are set")
    pm.set_defaults(func=_cmd_models)

    ps = sub.add_parser("schema", help="show the dimension system")
    ps.add_argument("--stage", choices=STAGES)
    ps.set_defaults(func=_cmd_schema)

    pd = sub.add_parser("dims", help="show which dimensions apply to a sample after gating")
    pd.add_argument("--sample", required=True, help="sample as a JSON string")
    pd.set_defaults(func=_cmd_dims)

    pp = sub.add_parser("prompt", help="print the judge prompt of one dimension")
    pp.add_argument("--stage", required=True, choices=STAGES)
    pp.add_argument("--dim", required=True, help="leaf dimension key, e.g. I-A1")
    pp.add_argument("--sample", help="sample as a JSON string (default: a minimal synthetic sample)")
    pp.set_defaults(func=_cmd_prompt)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    gateway.load_env()
    _tmpdir.init()          # .env 里的 DRAMACHAIN_TMPDIR 也要生效，所以放在 load_env 之后
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

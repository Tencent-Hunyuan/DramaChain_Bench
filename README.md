# DramaChain Bench

DramaChain Bench is an end-to-end benchmark for AI short-drama generation; this repository holds the production pipeline that generates the candidate items and the evaluation framework that scores them.

[Paper](https://arxiv.org/abs/2609.00646) · [Project page](https://dramachain-bench.github.io) · [中文说明](README_zh.md)

## What's in this repository

- **[`generation/`](generation/README.md): DramaChain Agent**, the production pipeline from the paper. It turns a script into characters, a storyboard, keyframes, shot videos and an edited episode, with pluggable LLM, image and video models. For the benchmark it produces the candidates of one production stage at a time with a *shared-stage fork*: everything upstream of the stage under comparison runs once and is shared, and only that stage forks per model, so all candidates of an item get identical inputs. `dramachain-agent export` turns the resulting run directories into evaluation samples.
- **[`evaluation/`](evaluation/README.md): the evaluation framework** (package `dramachain`). It scores storyboards, keyframes, shot videos and finished episodes on one dimension system of five axes at six granularities. Scoring is done by the **DramaChain Agentic Judge**: a judge model rates each dimension against a rubric with evidence from perception and analysis tools. An offline mock mode checks a setup without calling any model.

- **[`generation/benchmark_scripts/`](generation/README.md#benchmark-scripts): the 20 benchmark scripts**, the source scripts DramaChain Bench was built from (one `.docx` per drama, 10 episodes each; the benchmark uses episodes 1–3).

Not included: the human annotation system described in the paper, and the benchmark's generated items, annotations and scores. Besides the benchmark scripts, the examples are synthetic: three scripts in `generation/examples/` and nine samples in `evaluation/examples/`.

## Workflow

```text
┌──────────────────────────┐
│ script_dataset.json      │  scripts
└────────────┬─────────────┘
             │  dramachain-agent shared    upstream stages run once per script,
             ▼                             the compared stage forks per model
┌──────────────────────────┐
│ <batch_dir>/<run_dir>/   │  one run directory per model combination and script
└────────────┬─────────────┘
             │  dramachain-agent export    samples of the compared stage
             ▼
┌──────────────────────────┐
│ outputs/samples.jsonl    │  evaluation samples
└────────────┬─────────────┘
             │  python -m dramachain run   agentic judge or mock
             ▼
┌──────────────────────────┐
│ outputs/eval/            │  scores: per-sample reviews and per-model summaries
└──────────────────────────┘
```

## Quickstart

You need Python 3.12 (the generation package supports 3.12 and 3.13, the evaluation package 3.10 and newer), FFmpeg on `PATH`, and API keys for the models you use.

**1. Install both packages.** One environment works for both:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ./generation      # DramaChain Agent
pip install -e ./evaluation      # evaluation framework; add [perception] for the evidence tools
```

The Web workbench and S3 object storage need extras of the generation package: run `uv sync --extra web --extra s3` or `pip install -e ".[web,s3]"` in `generation/`. Keep the generation package editable (`-e`, or `uv sync` in `generation/`): it reads `configs/` and `examples/` from the `generation/` directory next to its code. After a regular (wheel) install, set `DRAMACHAIN_AGENT_HOME` to the repository's `generation/` directory; without it, `batch`, `shared` and `web` exit with status 2 and a one-line error. Each package can also live in its own environment; `generation/` ships a `uv.lock` for `uv sync`. The package READMEs describe the options.

**2. Set the API keys.**

```bash
cp generation/.env.example generation/.env    # keys of the generation models
cp evaluation/.env.example evaluation/.env    # keys of the judge models
```

`dramachain-agent` reads `generation/.env` from any directory; `python -m dramachain` reads `.env` in the current directory, so run it from `evaluation/`.

**3. Generate candidates** with the example shared-stage batch:

```bash
cd generation
dramachain-agent shared --config examples/shared_batch.yaml
```

It runs the synthetic script `sample_001` with a fixed LLM (`gpt_5_5`) and image model (`nano_banana_2`) in the standard first/last-frame paradigm, and forks at the video stage into one branch per video model (`veo_3_1` and `seedance_2_5`). It needs `OPENAI_API_KEY`, `GEMINI_API_KEY` and `ARK_API_KEY` ([component table](generation/README.md#shipped-components)). The batch directory is printed at start-up; by default it is `generation/.working_dir/batch_runs/<task_name>_<8 hex chars>/`.

**4. Export evaluation samples** (use your batch directory's name):

```bash
dramachain-agent export --runs .working_dir/batch_runs/demo_shared_1a2b3c4d --out outputs/samples.jsonl
```

The video model is the component that varies, so the export writes shot-video, episode-video and finished-episode samples for each video model to `generation/outputs/samples.jsonl`.

**5. Evaluate**, first offline, then with real judges:

```bash
cd ../evaluation
python -m dramachain run --input ../generation/outputs/samples.jsonl --mode mock --out outputs/eval_mock
python -m dramachain run --input ../generation/outputs/samples.jsonl --mode agentic --out outputs/eval
```

Mock mode loads every sample and gives deterministic scores without calling a model, which checks the setup. Agentic mode uses the default judge of each stage (`gemini-3.1-pro-preview` for video and episode samples, so it needs `GEMINI_API_KEY`); `--model` chooses other judges and `python -m dramachain models` shows which keys are set. For images and videos, the agentic judge also runs evidence tools, which need the `perception` extra and model weights ([evaluation/README.md](evaluation/README.md#installation)). Results are written to `outputs/eval/<drama_id>/subtasks/<stage>__<shot_scope>__<model>/` under `evaluation/`, with per-sample reviews in `result.jsonl` and averages in `summary.json`; `outputs/eval/index.json` summarises the run.

Without API keys, the evaluation side can still be tried on its synthetic samples: `python -m dramachain run --input examples/samples.jsonl --mode mock --out outputs/mock` in `evaluation/`.

## Repository structure

```text
.
├── README.md  README_zh.md
├── LICENSE                  Apache-2.0, for everything except generation/
├── generation/              DramaChain Agent (MIT)
│   ├── README.md  README_zh.md  LICENSE
│   ├── pyproject.toml  uv.lock  .env.example
│   ├── configs/             global.yaml, styles/, components/{llm,image,video,judger}/, duration tiers
│   ├── examples/            script_dataset.json (3 synthetic scripts), batch.yaml, shared_batch.yaml
│   ├── benchmark_scripts/   the 20 benchmark scripts (.docx)
│   ├── docs/                shared-stage batches, run layout, AutoJudger, selection files, export
│   ├── dramachain_agent/    package: CLI, pipeline, agents, generator clients, web/, export/
│   └── tests/
└── evaluation/              evaluation framework (Apache-2.0)
    ├── README.md  README_zh.md  LICENSE
    ├── pyproject.toml  requirements.txt  requirements-perception.txt  .env.example
    ├── dramachain/          package: CLI, dimension schema, agents and evidence tools, judges, LLM adapters
    ├── docs/                prompt_assembly.md
    ├── examples/            synthetic samples, demo-media script
    └── tests/
```

## Acknowledgement

The generation part is adapted from [HKUDS/ViMax](https://github.com/HKUDS/ViMax).

## License

Apache-2.0 ([LICENSE](LICENSE)) for everything except `generation/`, which is under the MIT License ([generation/LICENSE](generation/LICENSE)).

The model weights used by the evaluation's evidence tools are not part of this repository and keep their own licenses. Models under restrictive licenses (YOLO, DINOv3) are off by default, and some non-commercial or unlicensed models are not included; see [Third-party models and licenses](evaluation/README.md#third-party-models-and-licenses).

## Citation

```bibtex
@article{shi2026dramachain,
  title         = {DramaChain Bench: An End-to-End Benchmark for Short-Drama Generation From Production Pipeline and Annotation System to Validated Automated Evaluation},
  author        = {Shi, Haoyuan and Chen, Mingtao and Jiang, Shuo and Chen, Ziyan and
                   Sheng, Xuyi and Liu, Yiming and Zhang, Ying and Wang, Miao and
                   Lu, Jianxiang and Lu, Fanyang and Lu, Songyuanyi and Wu, Xiele and
                   Hu, Zhichao and Liu, Yuhong and Xuan, Richeng},
  journal       = {arXiv preprint arXiv:2609.00646},
  eprint        = {2609.00646},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  year          = {2026}
}
```

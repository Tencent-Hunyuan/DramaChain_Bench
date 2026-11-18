# DramaChain Bench — Evaluation Framework

The evaluation framework of DramaChain Bench. It scores each stage of AI short-drama production (storyboard, keyframes, shot videos, finished episode) on one dimension system. Scoring is done by an agentic judge, the DramaChain Agentic Judge.

[Paper](https://arxiv.org/abs/2609.00646) · [Project page](https://dramachain-bench.github.io) · [中文说明](README_zh.md) · [Repository overview](../README.md)

## What's inside

**Dimension system.** Five axes are instantiated at six granularities. Each leaf dimension has a five-level rubric, a closed list of attribution tags and, for most dimensions, a checklist the judge works through item by item. List the dimensions with `python -m dramachain schema` (add `--stage video` for one stage).

| Axis | Meaning |
|---|---|
| Q | visual quality |
| F | input fidelity: follow the upstream input without dropping, distorting or inventing |
| C | internal consistency across time, shots and episodes |
| P | generation plausibility: physically and logically sound, executable downstream |
| E | cinematic expressiveness |

| Granularity | `stage` | `shot_scope` | Content under evaluation |
|---|---|---|---|
| Storyboard | `storyboard` | `single` | the generated storyboard script (text) |
| Single keyframe | `image` | `single` | generated keyframes, character sheets or grid images of one shot |
| Episode keyframes | `image` | `cross` | all keyframes of an episode |
| Single-shot video | `video` | `single` | one shot video |
| Episode video | `video` | `cross` | all shot videos of an episode |
| Finished drama | `episode` | `single` | the edited episode |

Dimensions are gated per sample: some apply only to certain input paradigms (`fflf2v`, `grid2v`, `keyframe2v`, `multiref2v`), some only when there is dialogue, and some only when there are several images to compare. See which dimensions apply to a sample with `python -m dramachain dims`.

**Agentic mode (default).** A master agent gates the dimensions. It also makes one model call that drops dimensions that clearly do not apply to the content (for example, text stability when there is no text on screen). Each remaining dimension goes to a sub-agent. The sub-agent runs the evidence tools routed from the dimension's method: small perception models, OCR / ASR, and text analysis for storyboards. The judge model then scores the dimension against the rubric and checklist, with the tool readouts and the media in front of it. For many dimensions it may also call tools over several rounds (zoom in, draw boxes, extract a frame or an audio clip) before it decides. Scores are aggregated in code from L2 dimensions to L1 groups and an overall score. `--model a,b` runs several judge models and averages them per dimension.

```text
sample ─► master agent: gate by paradigm / dialogue / image count
          + one planning call: drop dimensions that clearly do not apply
             │
             ▼  one sub-agent per dimension, in parallel
   ┌──────────────────────────────────────────────────────────────┐
   │ evidence tools routed by the dimension's method              │
   │   perception models · OCR / ASR · storyboard text analysis   │
   │                        ▼                                     │
   │ judge model: rubric + checklist + tool readouts + media      │
   │   ↻ optional tool rounds: zoom-in, boxes, frames, audio      │
   │                        ▼                                     │
   │ score 1-5 · tags · reason · evidence markers                 │
   └──────────────────────────────────────────────────────────────┘
             │
             ▼
   aggregate L2 → L1 → overall        (--model a,b: mean per dimension)
```

**Mock mode.** An offline self-check. It gives deterministic scores, calls no model and runs no evidence tools.

## Installation

Python 3.10 or newer. All commands in this README run from the `evaluation/` directory of the repository:

```bash
cd evaluation
pip install -e .                       # core: CLI, both modes
pip install -e ".[perception]"         # evidence-tool packages (torch, timm, insightface, ...)
bash dramachain/agents/models/download.sh   # evidence-tool weights, public sources (default set)
```

Install ffmpeg / ffprobe for video samples, for example `apt-get install ffmpeg` or `conda install -c conda-forge ffmpeg`. If they are not on `PATH`, set `DRAMACHAIN_FFMPEG` / `DRAMACHAIN_FFPROBE`.

The core install runs every mode. Agentic evaluation of images and videos also runs evidence tools, which need the `perception` extra and the weights. Without them, each tool reports "not available" and the judge scores from the media alone (see [graceful degradation](#evidence-tools-and-graceful-degradation)); results are more reliable with them installed. [`dramachain/agents/models/MANIFEST.md`](dramachain/agents/models/MANIFEST.md) lists every model, where its weights come from and what it serves.

**Models under restrictive licenses are off by default. Check the license yourself before you enable one.** The YOLO detection and pose tools (Ultralytics, AGPL-3.0) need `pip install ultralytics` and `download.sh --with-yolo`. DINOv3 (DINOv3 License) needs `download.sh --with-dinov3`. While either is missing, the evidence that needs it is left out rather than computed with another model, and the run logs a reminder once. See [Third-party models and licenses](#third-party-models-and-licenses).

## Configuration

```bash
cp .env.example .env    # then fill in the keys of the judge models you use
```

API keys are read only from environment variables, at request time. `.env` in the working directory (or the file named by `DRAMACHAIN_ENV_FILE`) is loaded at startup; it never overrides a variable that is already set.

Preset judge models for agentic mode (`python -m dramachain models` shows which keys are set):

| Preset | API | Key | Base URL (optional) | Video input |
|---|---|---|---|---|
| `gemini-3.1-pro-preview` | Gemini API | `GEMINI_API_KEY` | `GEMINI_BASE_URL` | native |
| `gpt-5.6-sol` | OpenAI Responses API | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | frames |
| `claude-fable-5` | Anthropic Messages API | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` | frames |
| `doubao-seed-2.1-pro` | Volcengine Ark Responses API | `ARK_API_KEY` | `ARK_BASE_URL` | native |

Default judge per stage: `storyboard` → `gpt-5.6-sol`, `image` → `doubao-seed-2.1-pro`, `video` and `episode` → `gemini-3.1-pro-preview`. `--model` overrides this for the whole run.

Base URLs follow the vendor SDK conventions. `OPENAI_BASE_URL` includes `/v1` (default `https://api.openai.com/v1`; a local vLLM server would be `http://localhost:8000/v1`). `ARK_BASE_URL` includes `/api/v3` (default `https://ark.cn-beijing.volces.com/api/v3`). `GEMINI_BASE_URL` and `ANTHROPIC_BASE_URL` have no version segment. **The `gpt-5.6-sol` preset and `openai-compatible:<model_id>` both read `OPENAI_BASE_URL` / `OPENAI_API_KEY`.** Pointing `OPENAI_BASE_URL` at a local server therefore reroutes the `gpt-5.6-sol` preset too.

**Custom judge models.** Any OpenAI-compatible chat-completions server works as `openai-compatible:<model_id>`. It is sent images (frames for videos), and an API key is optional:

```bash
python -m dramachain run --input examples/samples_local.jsonl --stage storyboard --model openai-compatible:Qwen/Qwen2.5-VL-72B-Instruct --out runs/local
```

For more control, put a JSON object `{name: config}` in a file and point `DRAMACHAIN_MODELS_FILE` at it. An entry adds a model, or replaces the preset of the same name. The fields are `adapter` (`openai_compat`, `openai_responses`, `google` or `anthropic`), `model` (the vendor's model id), `base_url`, `base_url_env` (an environment variable that overrides `base_url`), `endpoint` (request path), `api_key_env` (the environment variable holding the key; omit it for servers without auth), `supports_video` (send videos natively instead of frames) and `download_images` (inline media as data URIs; needed for public APIs and local files). `timeout`, `max_tokens`, `stream`, `extra_body` and `cache_control` are passed to the adapter as they are.

```json
{
  "qwen2.5-vl-local": {
    "adapter": "openai_compat",
    "model": "Qwen/Qwen2.5-VL-72B-Instruct",
    "base_url": "http://localhost:8001/v1",
    "endpoint": "/chat/completions",
    "supports_video": false,
    "download_images": true,
    "timeout": 3600
  }
}
```

```bash
export DRAMACHAIN_MODELS_FILE=models.json
python -m dramachain models
python -m dramachain run --input examples/samples_local.jsonl --stage storyboard --model qwen2.5-vl-local --out runs/custom
```

Other optional environment variables:

| Variable | Effect |
|---|---|
| `DRAMACHAIN_ENV_FILE` | `.env` file to load (default `./.env`) |
| `DRAMACHAIN_MODELS_FILE` | JSON file with custom judge models (see above) |
| `DRAMACHAIN_CACHE_DIR` | cache for downloaded media (default `~/.cache/dramachain`) |
| `DRAMACHAIN_TMPDIR` | directory for temporary files such as transcoded videos and crops (default: system temp) |
| `DRAMACHAIN_CALL_RETRIES`, `DRAMACHAIN_CALL_RETRY_WAIT` | attempts per model call (default 3) and seconds between them (default 10); only transport errors, 408, 429 and 5xx are retried. The agentic judge retries such a failed call up to twice more on top, so the retries stack: with the defaults, a call that keeps failing is sent up to 3 × 3 = 9 times before its dimension is marked failed |
| `DRAMACHAIN_VLM_CONCURRENCY` | maximum number of judge model calls in flight per sample and judge model (default: 3 × `--tool-concurrency`, at least 16). With `--concurrency N`, up to N times as many calls run at once |
| `DRAMACHAIN_VIDEO_PAYLOAD_MB` | budget for all media inlined into one judge request, in MB of encoded (base64) size (default 90). Videos are transcoded down a resolution ladder until the videos plus the images sent with them fit |
| `DRAMACHAIN_MEDIA_PAYLOAD_MB` | budget for the images of one judge request, in MB of encoded size (default 32); larger image sets are downscaled |
| `DRAMACHAIN_MASTER_PLAN` | `0` turns off the planning call that drops non-applicable dimensions |
| `DRAMACHAIN_AGENTIC_ZOOM` | `0` turns off the judge's multi-round tool use |
| `DRAMACHAIN_AGG_LAMBDA` | short-board blend used for L1, axis and overall scores: (1 − λ) · weighted mean + λ · worst dimension; default 0, a plain weighted mean |
| `DRAMACHAIN_OCR_ENGINE` | `rapidocr` (default) or `paddle` (install `paddleocr` and `paddlepaddle` or `paddlepaddle-gpu` separately) |
| `DRAMACHAIN_CJK_FONT_PATH` | CJK font used when tools draw labels on images |
| `DRAMACHAIN_QWEN_OMNI_URL` | optional Qwen3-Omni inference service. The consistency tools send it `POST <url>/inference` with qwen-omni-utils style `messages` (images as data URIs plus a text prompt) and read the answer from `{"text": ...}`. It is used to group frames and images by scene, and people and speakers by identity. When unset, the evaluation model does the grouping, with DINOv3 similarity as the last fallback |
| `DRAMACHAIN_FFMPEG`, `DRAMACHAIN_FFPROBE` | ffmpeg / ffprobe binaries when they are not on `PATH` |

Media is inlined into the judge request as base64, which is 4/3 of the file size. Providers cap the inline size of a request (the Gemini API accepts up to 100 MB of inline data), and the defaults above stay under that limit with room for the prompt. Lower both budgets for providers whose request limit is smaller.

## Quick start

```bash
# offline self-check: no model calls, no evidence tools
python -m dramachain run --input examples/samples.jsonl --mode mock --out runs/mock

# local demo media (needs ffmpeg), then the agentic judge with the per-stage default models
bash examples/make_demo_media.sh
python -m dramachain run --input examples/samples_local.jsonl --mode agentic --out runs/agentic

# storyboard samples only, two judge models averaged per dimension
python -m dramachain run --input examples/samples_local.jsonl --mode agentic --stage storyboard --model gpt-5.6-sol,claude-fable-5 --out runs/storyboard

# the full judge prompt of one dimension
python -m dramachain prompt --stage image --dim I-A1
```

The agentic run over all of `samples_local.jsonl` calls three providers, one default model per stage. Use `--stage` or `--model` to limit it to the keys you have. The run checks keys before it starts and names the missing variable. Other useful commands:

```bash
python -m dramachain models
python -m dramachain schema --stage video
python -m dramachain dims --sample '{"stage": "video", "paradigm": "fflf2v", "shot_scope": "single", "meta_info": {"has_dialogue": false}}'
python -m dramachain run --input examples/samples_local.jsonl --stage video --concurrency 2 --tool-concurrency 2 --out runs/video
```

`--concurrency` is the number of samples evaluated in parallel; `--tool-concurrency` is the number of evidence tools run in parallel per sample. See `python -m dramachain run --help` for all flags.

## Input format

One sample per line in a JSONL file (a `.json` file with a list, or with `{"samples": [...]}`, also works). [`examples/samples.jsonl`](examples/samples.jsonl) has one sample of every kind.

| Field | Meaning |
|---|---|
| `prompt_id` | unique id (required) |
| `stage` | `storyboard`, `image`, `video` or `episode` |
| `shot_scope` | `single` (default) or `cross` (all shots of an episode) |
| `paradigm` | input paradigm: `fflf2v` (first/last frame), `grid2v` (grid image), `keyframe2v`, `multiref2v` (multiple references) |
| `prompt` | `storyboard`: the generated storyboard script, which is the content under evaluation. Other stages: the generation input (instruction or shot description); the content under evaluation is the media |
| `reference_urls` | reference images (character sheets, first/last frames, storyboard grid). For `image` samples without `meta_info.output_frames`, these are the generated images themselves |
| `video_res_url` | the generated video (`video`, `episode`) |
| `video_model` | name of the generator under test; used in output directory names |
| `meta_info` | per-stage extras, see below |

Useful `meta_info` fields:

| Field | Stage | Use |
|---|---|---|
| `drama_id`, `episode` | all | `drama_id` groups the output. Together with `episode`, it links the character bios of a script to the image and video samples of the same episode |
| `script` | `storyboard`, `episode` | the original script, the ground truth the output is compared against. A section headed `【人物小传】` (character bios) is extracted and given to the character-consistency dimensions of the same episode |
| `output_frames` | `image` | the generated keyframes of a shot (`gen_refs` is accepted too) |
| `ref_inputs_ordered` | `image` | the condition images the generator received (character, scene and prop sheets), with optional `ref_input_labels`; `kf_inputs` (`{"char": [...], "scene": [...], ...}`) is accepted too |
| `cross_frames` | `image` / `cross` | all keyframes of the episode |
| `cross_shot_videos` | `video` / `cross` | the shot videos in order: `[{"shot_id": "0", "url": "..."}, ...]` |
| `has_dialogue` | `video` | gates the audio-visual groups (`V-E`, `MV-E`), which are evaluated only when there is dialogue. A `false` is double-checked against the prompt and script: text that marks spoken lines (「」, 『』, or a speech verb with a colon such as `说：` / `says:`) overrides it |
| `content_type`, `elem_kind`, `elem_name`, `shot_id` | any | descriptive, for your own bookkeeping; the judges do not read them |

Media can be given as an `http(s)` URL, an absolute path, a `file://` URI, or a path relative to the JSONL file. [`examples/samples_local.jsonl`](examples/samples_local.jsonl) uses relative paths into `examples/media/`.

## Samples from generation runs

`dramachain-agent export`, part of DramaChain Agent in [`../generation/`](../generation/), turns its run directories into a samples file in this format. It writes samples of the granularities above (storyboards, keyframes and character sheets, shot videos, episode keyframes and videos, finished episodes) for the stage being compared, with the model under evaluation in `video_model`. See [`../generation/docs/export.md`](../generation/docs/export.md).

```bash
dramachain-agent export --runs ../generation/.working_dir/batch_runs/demo_shared_1a2b3c4d --out generated.jsonl
python -m dramachain run --input generated.jsonl --mode mock --out runs/generated_mock
```

`dramachain-agent` comes with the generation package (`pip install -e ../generation`); both packages can be installed in one Python 3.12 environment.

## Output format

```text
runs/<name>/
├── index.json                  # mode, sample count, per-drama and per-subtask summaries
└── <drama_id>/subtasks/<stage>__<shot_scope>__<video_model>/
    ├── result.jsonl            # one record per sample
    └── summary.json            # n, n_failed, avg_overall, prompt_tokens, completion_tokens
```

Each record holds the sample identifiers (`prompt_id`, `stage`, `paradigm`, `shot_scope`, `video_model`, `drama_id`), `mode`, `models`, and `review`. The main fields of `review`:

| Field | Content |
|---|---|
| `verdict.dims[<L1>].L1_score` | score of an L1 group: with the default settings, the rounded mean of its L2 scores, capped at 2 when technical quality (`I-A1` / `V-A1`) is below 3 |
| `verdict.dims[<L1>].L2[<k>]` | one leaf dimension: `score` (1-5; fractional for multi-model means), `loss_mask` (N/A), `tags`, `reason`, `markers` (evidence locations: text span, image box, frame, segment, shot, shot range), `tool_calls` (evidence that went into the prompt), `api_calls` (every tool and model call in order, including skipped tools and the reason), `metrics` |
| `verdict.overall` | `score` (with the default settings, the axis-weighted mean over all dimensions, rounded), `score_raw`, `axis_scores` |
| `active_dims`, `masked_dims`, `master_plan` | dimensions evaluated, dimensions gated out, and the planning call's decisions |
| `failed_dims`, `error`, `execution_failed` | dimensions that produced no score and why; `execution_failed` marks a sample that could not be scored because of errors (see below) |
| `usage_main_agent`, `usage_subagents` | token usage of the planning call and of the judging calls |
| `ensemble` | multi-model runs: `[{"model": ..., "review": ...}]`, each model's own review |

A judge call that fails (for example, the model server is unreachable) leaves its dimension in `failed_dims` without a score, and `error` reads `N dimension(s) failed: K1, K2`. When the video of a video sample cannot be downloaded, judges that take video still receive its URL, but a frame-only judge has nothing to look at: its dimensions fail with `video unavailable: download failed`, and reference images are never scored in place of the video.

A sample is marked `execution_failed` when no dimension could be scored because of errors, that is, some dimension failed and none got a score. Its verdict is kept for inspection when some dimensions returned a result (for example, the others were N/A). A sample is also marked failed, without a verdict, when nothing could be evaluated: it has no applicable dimension, or every sub-agent raised an error. A sample whose dimensions are all N/A is not failed, and neither is a sample with at least one scored dimension; its failed dimensions are still listed in `failed_dims`. Failed samples are counted in `n_failed` in `summary.json`.

The token totals in `usage_*` and `summary.json` count the planning call and the judging calls only. Model calls made before judging (target confirmation, object detection, event probe) are logged with their usage in each dimension's `api_calls` but are not added up. The storyboard text-analysis tools are not counted at all. Treat the totals as a lower bound, not the full cost.

## Evidence tools and graceful degradation

Each dimension's method routes it to evidence tools. Examples: `quality_metric` (DOVER, OpenCV), `identity_sim` (ArcFace, Re-ID, DINOv3), `style_csd` (CSD), `asr_wer` (faster-whisper, DNSMOS, Resemblyzer), `syncnet`, `ocr_track` (RapidOCR). Storyboard dimensions use text-analysis tools that call the judge model itself. The full model ↔ tool ↔ dimension table is in [`MANIFEST.md`](dramachain/agents/models/MANIFEST.md).

A missing model never fails the evaluation, and no proxy metric is made up in its place. The only substitutes are the deliberate fallbacks listed below (model variants, ASR model sizes, grouping sources):

- **A tool that cannot run reports "not available".** This applies to a missing package or weights file, a model that fails to load, and an inference error. The tool is recorded in the dimension's `api_calls` as skipped, with the reason (for example `tool error: ModuleNotFoundError: No module named 'insightface'`). Its output never reaches the prompt, and the judge scores the dimension from the media alone. The dimension is not counted as failed. The first failure of each tool is logged once as a warning.
- **The same applies when there is nothing to measure.** Examples are a single image without a reference, a sample without video, and VideoPhy-2 when it is not installed. Identity matching across shots and episodes is switched off by design, for accuracy.
- **Without `ultralytics` or DINOv3** (the default), the tools that need them report "not available" or leave those fields out, and a reminder is logged once. No other model stands in for them (see [Third-party models and licenses](#third-party-models-and-licenses)).
- **Fallbacks inside a tool.** With `ultralytics` installed, SAM2.1 falls back to MobileSAM and YOLO26 to YOLOv8n. Without Re-ID weights, `identity_sim` uses DINOv3 body features. The ASR tool takes faster-whisper `large-v3`, then `large-v3-turbo`, then `small`, whichever weights it finds first. Scene and identity grouping uses Qwen3-Omni when `DRAMACHAIN_QWEN_OMNI_URL` is set, otherwise the evaluation model, with DINOv3 similarity as the last fallback.
- **Without ffmpeg**, the judge's video tools are removed from its tool list.

A core-only install therefore evaluates media mostly from the judge's own reading. Results are more reliable with the `perception` extra and the `download.sh` weights installed, because the judge then gets measured evidence and reference bands as well.

`python -m dramachain.agents.tools.perception` tries to load every perception backend and prints OK / FAIL for each.

**GPU.** Without a GPU, everything runs on CPU. When torch sees CUDA devices, the torch-based tools use them and spread the dimensions round-robin over the GPUs. `DRAMACHAIN_DEVICE` pins a device (`cpu`, or `cuda:N`, which also turns the round-robin off) and `DRAMACHAIN_GPUS` caps how many GPUs are used. The ONNX tools (InsightFace, DNSMOS) stay on CPU unless `DRAMACHAIN_ORT_DEVICE=gpu`. ASR (faster-whisper, int8) runs on CPU, because loading it on the GPU in the same process as torch crashes. A GPU is recommended for video: DOVER and CSD are slow on CPU, and so is SAM2.1 if you enable the YOLO tools.

## Directory layout

Inside `evaluation/`:

```text
dramachain/
├── cli.py              # python -m dramachain run | models | schema | dims | prompt
├── pipeline.py         # batch runs, output layout, multi-model averaging
├── contract.py         # Sample / Review / Verdict data contract
├── scoring.py          # L2 → L1 → overall aggregation
├── schema/             # dimension system: rubrics, checklists, tags, methods, gating
├── agents/             # master agent and per-dimension sub-agents
│   ├── tools/          # evidence tools, perception backends, the judge's agent tools
│   └── models/         # download.sh and MANIFEST.md; perception weights are downloaded here
├── judges/             # agentic judge and mock judge
└── llm/                # provider adapters, model registry, media handling
docs/prompt_assembly.md # how a judge prompt is put together
examples/               # sample files and the demo-media script
tests/
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests
```

## Third-party models and licenses

The model weights are not part of this repository and are not covered by its Apache-2.0 license. `download.sh` fetches them from their upstream sources, and each keeps its own license; several allow only non-commercial or research use. Check the license of every model you use in [`MANIFEST.md`](dramachain/agents/models/MANIFEST.md#licenses-of-the-weights), especially for commercial work.

Models whose licenses restrict use are either opt-in or not included:

| Model | License | In this release |
|---|---|---|
| YOLO26 / YOLOv8 detection and pose (with SAM2.1 / MobileSAM) | AGPL-3.0 | opt-in: `pip install ultralytics`, `download.sh --with-yolo` |
| DINOv3 ViT-L/16 | DINOv3 License | opt-in: `download.sh --with-dinov3` |
| MUSIQ, NIMA, TOPIQ-NR (pyiqa) | non-commercial | not included |
| ImageBind | CC BY-NC-SA 4.0 (code), CC BY-NC 4.0 (weights) | not included |
| RAFT optical flow (torchvision weights) | no license published for the weights | not included |

Without these models, technical and aesthetic quality come from DOVER and the judge model, motion smoothness and magnitude from OpenCV frame differences read together with the shot cuts, and audio-visual sync from SyncNet and the judge model. Without `ultralytics`, the pose and framing tools (`axis_check`, `body_structure`, `framing_check`) report "not available", and `identity_sim` works on whole frames instead of per-person crops. Without DINOv3, `identity_sim` reports only its face part, `frame_follow` reports SSIM without `dino_to_ref_mean`, and `dino_ref_sim` is left out. A missing opt-in model is never replaced by another one; the run logs a reminder once that says how to enable it.

## Citation

If you use DramaChain Bench, please cite the paper; the BibTeX entry is in the [repository README](../README.md#citation).

## License

Apache-2.0. See [LICENSE](LICENSE).

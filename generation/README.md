# DramaChain Agent

DramaChain Agent is the short-drama production pipeline of DramaChain Bench: a multi-agent system that turns a script into characters, a storyboard, keyframes, shot videos and an edited episode, with pluggable LLM, image and video models.

[Paper](https://arxiv.org/abs/2609.00646) · [Project page](https://dramachain-bench.github.io) · [中文说明](README_zh.md) · [Repository overview](../README.md)

## What it does

A run takes one script and one LLM, image and video component, and goes through five stages. Each stage writes its artifacts to the run directory and is skipped when they already exist, so runs can be resumed and stopped after any stage.

1. **LLM text.** Extract the characters (and, in grid and multiref paradigms, the key scenes and props), design the storyboard, expand every shot into a detailed shot description, group the shots by camera and estimate shot durations.
2. **Characters and reference elements.** Front, side and back portraits of every visible character; reference images of the key scenes and props (grid and multiref paradigms).
3. **Frames.** Keyframes of every shot: first (and last) frames, a composite grid or independent keyframes, depending on the paradigm. Multiref paradigms skip this stage.
4. **Clips.** One video clip per shot from the video model.
5. **Final video.** The clips concatenated into `final_video.mp4`, plus reports.

The paradigm decides what a clip is generated from:

| Paradigm | Switch in the config | Clip input | Evaluation label |
|---|---|---|---|
| standard | every switch off, including `composite_grid: {enabled: false}` | first frame, plus a last frame when the shot needs one | `fflf2v` |
| ff_lf | `ff_lf_mode: {enabled: true}` and `composite_grid: {enabled: false}` | as standard | `fflf2v` |
| grid2v | `composite_grid: {enabled: true}` | panels cut from a 2×2 or 3×3 composite grid | `grid2v` |
| keyframe2v | `composite_grid: {enabled: true, strategy: keyframe2v}` | 2 to 9 independently generated keyframes | `keyframe2v` |
| multiref | `multiref: {enabled: true}` | portraits and scene/prop reference images | `multiref2v` |
| smartref | `smartref: {enabled: true}` | as multiref, plus a continuation frame from the parent shot's clip | `multiref2v` |

At most one switch takes effect: if several are on, the first of `smartref`, `multiref`, `composite_grid`, `ff_lf_mode` wins and the others are turned off. ff_lf differs from standard only at camera changes, where it references the parent shot's frame instead of rendering a transition clip. A missing `composite_grid` block counts as enabled, so a config without one runs grid2v, which needs a video model with at least 4 reference-image slots. The example configs therefore write out all four switches, all off as shipped (the standard paradigm, which works with every video model listed in them); their comments list the options. [docs/run_layout.md](docs/run_layout.md#paradigms) shows which files each paradigm writes.

For DramaChain Bench, `dramachain-agent shared` produces the candidates of one stage at a time: the upstream stages run once per script and are shared, and only the stage under comparison forks per model, so all candidates of an item get identical inputs. `dramachain-agent export` then writes them as samples for the evaluation framework in [`../evaluation/`](../evaluation/).

## Installation

Python 3.12 or 3.13, and FFmpeg on `PATH` (the final video is assembled with MoviePy, and the Web workbench calls `ffmpeg` and `ffprobe` directly).

```bash
cd generation
uv sync                          # core; add --extra web and/or --extra s3
# or with pip
pip install -e .                 # core
pip install -e ".[web,s3]"       # with the Web workbench and S3 object storage
```

With uv, run commands as `uv run dramachain-agent ...` or activate `.venv` first. The `web` extra (FastAPI, Uvicorn, python-multipart) is needed only by `dramachain-agent web`; the `s3` extra (boto3) only by object storage.

Install from the repository in editable mode as above (`uv sync` also installs the project editable). DramaChain Agent looks for `configs/`, `examples/`, `.env` and its default `.working_dir/` in the directory that contains its package, which is `generation/` in a checkout. A regular (wheel) install has no `configs/` or `examples/` next to the package; in that case set `DRAMACHAIN_AGENT_HOME` to the repository's `generation/` directory. Without `configs/`, `batch`, `shared` and `web` exit with status 2 and a one-line error that points to `DRAMACHAIN_AGENT_HOME`.

`dramachain-agent` has four subcommands: `batch`, `shared`, `web` and `export`; `dramachain-agent <command> --help` lists the options. CLI messages, the Web UI and most prompts are in Chinese; the example scripts are in Chinese and English.

## Configuration

### API keys and environment variables

```bash
cp .env.example .env    # in generation/; fill in the keys of the providers you use
```

`generation/.env` is loaded when a command starts, from whatever directory you run it; variables already set in the environment take precedence. `.env.example` groups the variables into model provider keys, object storage, generation options and the Web UI. Keep comments on their own lines: a `# ...` after an empty value may be read as the value. Keys are never read from YAML files: each component names its environment variable in `api_key_env`. A missing LLM or judger key fails when a run starts; a missing image or video key fails at the first call to that model.

| Variable | Use |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`, `ARK_API_KEY`, `MOONSHOT_API_KEY`, `ZHIPUAI_API_KEY`, `MINIMAX_API_KEY` | provider keys; see [Shipped components](#shipped-components) |
| `DRAMACHAIN_AGENT_STORAGE_BACKEND`, `S3_BUCKET`, `S3_REGION`, `S3_ENDPOINT_URL`, `S3_PUBLIC_URL_BASE`, `S3_KEY_PREFIX` | object storage, see [Object storage](#object-storage) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | S3 credentials (or any other source of the standard AWS credential chain) |
| `DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE` | `1` / `true` / `yes` / `on`: scene and prop reference prompts follow the style (illustration wording and anti-photorealism constraints for non-live-action styles); `0` (the default) keeps one wording for every style, so image models stay comparable |
| `DRAMACHAIN_AGENT_WEB_PASSWORD` | Web workbench password; empty means no login, and `web` then refuses to start with a non-loopback `--host` |
| `DRAMACHAIN_AGENT_ALLOWED_HOSTS` | comma-separated host names the Web workbench accepts in addition to `localhost`, `127.0.0.1` and `::1` (the default); `*` turns the host check off |
| `DRAMACHAIN_AGENT_WORK_DIR` | Web workbench work directory (default `generation/.working_dir`; relative values are resolved against `generation/`) |
| `DRAMACHAIN_AGENT_HOME` | directory holding `configs/`, `examples/`, `.env` and the default `.working_dir/` (default `generation/`); set it in the environment, not in `.env`, because it decides where `.env` is read from |

### `configs/global.yaml`

It holds only the object-storage settings (see [Object storage](#object-storage)). Pipeline and AutoJudger settings are per batch.

### Component YAMLs

`configs/components/{llm,image,video,judger}/` hold one YAML file per model. Batches refer to them by file name or by path. The file stem becomes part of the run directory name and is the model name in exported samples. A video component, for example (`configs/components/video/veo_3_1.yaml`):

```yaml
class_path: dramachain_agent.tools.VideoGeneratorVeoGoogleAPI   # generator class
candidate_count: 1                  # candidates per clip
max_reference_images: 3             # reference-image slots of the model
supported_durations: [4, 6, 8]      # clip lengths the model accepts, in seconds
inference_params:                   # passed to every generation call
  duration_seconds: 4
  aspect_ratio: '16:9'
  resolution: '720p'
init_args:                          # constructor arguments of the class
  model: veo-3.1-generate-preview
  api_key_env: GEMINI_API_KEY       # environment variable that holds the key
  poll_interval: 10.0
  api_timeout: 1800
max_requests_per_minute: 10         # rate limits, per run
max_requests_per_day: 10000
```

- `class_path` is the generator class in `dramachain_agent.tools`. LLM components always use `LLMVLMGenerator`; judger components have no `class_path`.
- `init_args` are the constructor arguments: `model`, `base_url` (not taken by the Gemini API image and video classes), `api_key_env`, timeouts, retries and `max_concurrent_requests`; unknown keys are ignored. LLM and judger components add `provider` (`openai` for any OpenAI-compatible API, `anthropic` or `gemini`) and optional `supports_temperature`, `temperature`, `max_tokens`, `max_tokens_param`, `extra_body` (for example `reasoning_effort` or `thinking`), `extra_headers` and `json_mode`.
- `candidate_count` is the number of candidates per keyframe (image) or clip (video); image components may set `character_candidate_count` for portraits. An integer `seed` in `inference_params` becomes `seed + k` for candidate *k*.
- Video components also declare `flf2v_supported` (default `true`), `max_reference_images` and `supported_durations`. Shot durations are snapped to `supported_durations`, and for the Seedance, Wan and MiniMax classes the storyboard is planned for the longest supported clip.
- Rate limits and `max_concurrent_requests` apply per run, so `--parallel N` multiplies them by N.

To add a model, copy a YAML of the same provider, change `init_args.model` (and `base_url` / `api_key_env` if needed) and refer to the new file by name.

### Shipped components

LLMs (`configs/components/llm/`):

| File | Model | API | Key |
|---|---|---|---|
| `claude_opus_4_8.yaml` | Claude Opus 4.8 | Anthropic | `ANTHROPIC_API_KEY` |
| `deepseek_v4_1_flash.yaml` | DeepSeek V4.1 Flash | DeepSeek (OpenAI-compatible) | `DEEPSEEK_API_KEY` |
| `doubao_seed_2_0_pro.yaml` | Doubao Seed 2.0 Pro | Volcengine Ark | `ARK_API_KEY` |
| `gemini_3_1_pro.yaml` | Gemini 3.1 Pro Preview | Gemini API | `GEMINI_API_KEY` |
| `glm_5_1.yaml` | GLM-5.1 | Zhipu (OpenAI-compatible) | `ZHIPUAI_API_KEY` |
| `gpt_5_5.yaml` | GPT-5.5 | OpenAI | `OPENAI_API_KEY` |
| `kimi_k2_6.yaml` | Kimi K2.6 | Moonshot (OpenAI-compatible) | `MOONSHOT_API_KEY` |
| `qwen3_8_max.yaml` | Qwen 3.8 Max | Alibaba Cloud DashScope | `DASHSCOPE_API_KEY` |

Image models (`configs/components/image/`):

| File | Model | API | Key |
|---|---|---|---|
| `gpt_image_2.yaml` | GPT Image 2 | OpenAI Images | `OPENAI_API_KEY` |
| `gpt_image_2_5_sunburst.yaml` | GPT Image 2.5 Sunburst | OpenAI Images | `OPENAI_API_KEY` |
| `nano_banana_2.yaml` | Nano Banana 2 (Gemini 3.1 Flash Image) | Gemini API | `GEMINI_API_KEY` |
| `nano_banana_pro.yaml` | Nano Banana Pro (Gemini 3 Pro Image) | Gemini API | `GEMINI_API_KEY` |
| `seedream_5_pro.yaml` | Seedream 5.0 Pro | Volcengine Ark | `ARK_API_KEY` |

Video models (`configs/components/video/`):

| File | Model | API | Key | Reference images | Clip length (s) |
|---|---|---|---|---|---|
| `minimax_h3.yaml` | MiniMax-H3 | MiniMax | `MINIMAX_API_KEY` | 9 | 4–15 |
| `seedance_2_5.yaml` | Seedance 2.5 | Volcengine Ark | `ARK_API_KEY` | 30 | 4–30 |
| `veo_3_1.yaml` | Veo 3.1 | Gemini API | `GEMINI_API_KEY` | 3 | 4, 6, 8 |
| `wan_3_0.yaml` | Wan 3.0 | Alibaba Cloud DashScope | `DASHSCOPE_API_KEY` | 10 | 2–30 |

AutoJudger VLMs (`configs/components/judger/`):

| File | Model | API | Key |
|---|---|---|---|
| `claude_opus_4_8.yaml` | Claude Opus 4.8 | Anthropic | `ANTHROPIC_API_KEY` |
| `gemini_3_1_pro.yaml` | Gemini 3.1 Pro Preview | Gemini API | `GEMINI_API_KEY` |
| `gemini_3_flash.yaml` | Gemini 3 Flash Preview | Gemini API | `GEMINI_API_KEY` |
| `gpt_5_5.yaml` | GPT-5.5 | OpenAI | `OPENAI_API_KEY` |

The comments in each YAML give the provider documentation and, where one exists, the international endpoint.

### Styles and duration tiers

The `style` text of a batch (default `动漫风格`, "anime style") goes into the prompts. It is also matched by keyword against the presets in `configs/styles/`: `live_action.yaml` allows photorealism, `manju.yaml` (anime-style short drama) does not. Presets are tried in file-name order, keywords in a negated context (such as "非写实", "not realistic") do not count, and the first match decides; without a match, photorealism is not allowed. When it is not allowed, grid-clip and composite-grid prompts (and, with `DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE`, scene and prop prompts) get anti-photorealism constraints. The Web workbench also uses a preset's `style_text`, `requirement` and `recommended_video` to fill in its form. Add a preset by adding a YAML file with the same keys.

`configs/short_drama_duration_tiers.yaml` is used only by the Web workbench's short-drama batches. With duration tiering on, the chosen video models are grouped into tiers (`dur8`, `dur15` and `dur30` as shipped): models listed in a tier's `models`, or whose longest supported clip equals its `max_supported_eq`, share one set of LLM text, portraits, storyboard and frames, planned for the tier's `duration`. In full-pipeline comparisons, the tier's `placeholder` model stands in for the video model while the storyboard and frames are generated. Models that match no tier are grouped by their longest supported clip. In CLI batches the corresponding keys are `duration_aware_storyboard`, `adaptive_duration` and `max_shot_duration_override` ([docs/shared_batch.md](docs/shared_batch.md#keys)).

## Running batches

### Script dataset

A JSON array. Each entry has an `id` and a `script`, and optionally `reference_images`: a list of `{"id": ...}` objects, each naming an image file (without extension) in a `script_reference_images/` folder next to the dataset. The images are given to the LLM stages with the script. Other fields are ignored by the batch commands. A script id ending in `_ep<N>` marks episode N of a drama; the export uses it for `drama_id` and `episode`. [`examples/script_dataset.json`](examples/script_dataset.json) has three synthetic scripts. The 20 benchmark scripts are shipped as `.docx` sources; see [Benchmark scripts](#benchmark-scripts).

### `batch` and `shared`

```bash
cd generation

# Cartesian product: every combination runs the whole pipeline
dramachain-agent batch --batch-config examples/batch.yaml
dramachain-agent batch --task-name demo --llm gpt_5_5.yaml --image gpt_image_2.yaml \
  --video seedance_2_5.yaml wan_3_0.yaml --script-dataset examples/script_dataset.json

# shared stages: fixed components run once per script, variable ones fork
dramachain-agent shared --config examples/shared_batch.yaml
dramachain-agent shared --config examples/shared_batch.yaml --parallel 4 --keep-shared
```

As shipped, `examples/batch.yaml` runs one combination (`gpt_5_5` × `nano_banana_2` × `veo_3_1`) on `sample_001`, and `examples/shared_batch.yaml` fixes `gpt_5_5` and `nano_banana_2` and forks into `veo_3_1` and `seedance_2_5`; both use the standard paradigm.

`batch` takes lists of components and runs every LLM × image × video × script combination from scratch. In a `shared` config, a component given as a single value is fixed and a list is variable. The fixed prefix, in the order LLM → image → video, runs once per script in `_shared__<script_id>/` and is copied into each branch; each branch runs only the remaining stages.

- Use `shared` for benchmark candidates, where all candidates of a stage need identical upstream inputs, and whenever some components are fixed, since it saves the repeated upstream calls.
- Use `batch` when every combination should be generated independently end to end, for example to compare complete pipelines.

[docs/shared_batch.md](docs/shared_batch.md) explains the fork rules, what is copied, and which fork stage to use for which benchmark stage.

| Option (config key) | Meaning |
|---|---|
| `--task-name` (`task_name`) | required; the batch directory is `<output_dir>/<task_name>_<8 hex chars>` |
| `--script-dataset` (`script_dataset`) | required; the script dataset |
| `--script-ids`, `--script-sample N`, `--script-seed` | run a subset of the scripts |
| `--style` (`style`) | visual style text, default `动漫风格` |
| `--language` (`language`) | language of spoken lines, e.g. `English`; empty keeps the script's language |
| `--requirement` (`requirement`) | extra instructions for the storyboard stages |
| `--output-dir` (`output_dir`) | parent of the batch directory, default `.working_dir/batch_runs` in `generation/` |
| `--batch-dir DIR` | use `DIR` as the batch directory |
| `--parallel N` (`parallel`) | concurrent tasks, default 1 |
| `--stop-after-stage` (`stop_after_stage`) | stop after `llm_text`, `characters`, `frames` or `videos` |
| `--export` (`export`) | upload each run's `final_report.json` and media to object storage; unrelated to `dramachain-agent export` |
| `--no-report` | do not write `final_report.json` |
| `--resume BATCH_DIR` | repair an existing batch |
| `--keep-shared` (`keep_shared`) | `shared` only: keep the `_shared__*` directories |

Flags override config keys. `batch` reads its config with `--batch-config`, which cannot be combined with `--llm` / `--image` / `--video`; `shared` reads it with `--config`, and the component flags override it. Paradigm, AutoJudger, candidate-count and duration settings exist only as config keys; [docs/shared_batch.md](docs/shared_batch.md#keys) lists them all. Apart from `keep_shared`, both commands honour the same keys, including `selection_mode: random`, `max_shot_duration_override`, `max_reference_images_override` and `reuse_source_dir` / `reuse_stage`.

Relative paths on the command line are resolved against the current directory first and then against `generation/`; a path found in neither place, such as a new `--output-dir`, is created relative to the current directory. The command then changes into `generation/`, so relative paths inside a config file, and the default `output_dir`, are resolved against `generation/`. A bare component file name is looked up in `configs/components/<type>/`.

The exit status is 0 once the batch has finished, even if some tasks failed; `batch_summary.json` in the batch directory records each task's status. Argument errors, including a missing config file, script dataset or `--resume` directory, exit with 2; a missing component YAML exits with 1.

### Resuming

```bash
dramachain-agent shared --resume .working_dir/batch_runs/demo_shared_1a2b3c4d
dramachain-agent batch --resume .working_dir/batch_runs/demo_batch_1a2b3c4d --parallel 4
```

`--resume` re-runs incomplete tasks and keeps their successful frames and clips; `shared` also re-runs failed shared stages and rebuilds missing branches. Only `--parallel`, `--stop-after-stage`, `--export` and `--no-report` are read on resume; everything else comes from the batch directory. To continue a batch that was stopped on purpose, resume it with a later `--stop-after-stage`, or without it to run to the final video.

## Benchmark scripts

[`benchmark_scripts/`](benchmark_scripts/) holds the 20 source scripts DramaChain Bench was built from, one `.docx` per drama. Each document is a full 10-episode script: synopsis, character bios, scene design and the episode scripts. The benchmark uses episodes 1–3 of every drama.

| Script | Style | Dialogue language |
|---|---|---|
| `The_Bellboy_Owns_This_Hotel` | live action | English |
| `The_Billionaire_s_Two-Year_Wife` | live action | English |
| `The_Janitor_s_Billion-Dollar_Revenge` | anime | English |
| `The_Vampire_Lord_s_Forbidden_Blood` | anime | English |
| `不稀罕` | anime | Chinese |
| `偏偏暖你` | live action | Chinese |
| `偏要抢卿` | anime | Chinese |
| `冻土堡垒` | anime | Chinese |
| `归刃` | anime | Chinese |
| `散财令` | live action | Chinese |
| `明朝火锅记` | anime | Chinese |
| `替月` | anime | Chinese |
| `沉冤录` | live action | Chinese |
| `白垩开荒` | anime | Chinese |
| `翻山` | live action | Chinese |
| `赘婿无锋` | live action | Chinese |
| `躺赢娘娘` | live action | Chinese |
| `那年蝉鸣` | live action | Chinese |
| `重来不渡` | live action | Chinese |
| `麦囤满仓` | anime | Chinese |

To generate items from them:

1. In the Web workbench's short-drama page, upload a document, set the episode count to 3, and tag it with the drama's style and dialogue language from the table. The LLM splits the script into episodes and adds each episode to the script library (`.working_dir/custom_scripts.json`).
2. Start a short-drama batch for the imported drama. The style tag selects the style preset (`live_action` or `manju`, anime) and the language tag the dialogue language (`中文` or `English`).
3. For CLI batches, pass the script library to `--script-dataset`, take `style` and `requirement` from the matching preset in `configs/styles/`, and set `language` to `中文` or `English`.

The episode split is made by an LLM, so the episode scripts can differ slightly from the ones the benchmark was built from.

## Web workbench

```bash
cd generation
uv sync --extra web                     # or: pip install -e ".[web]"
dramachain-agent web                    # http://127.0.0.1:8502
dramachain-agent web --host 0.0.0.0 --port 9000   # needs a password, see below
```

A browser UI for the same pipeline: submit single runs and batches, follow progress and logs, review and pick candidates (optionally pausing after each stage), edit prompts and reference images and regenerate, score runs with a judger on demand, join episodes into one video, and split a long script into episodes and generate them as a series.

It listens on `127.0.0.1:8502` by default. Setting `DRAMACHAIN_AGENT_WEB_PASSWORD` enables a single-password login (sessions last 12 hours); without it there is no login. Requests are answered only for the host names `localhost`, `127.0.0.1` and `::1`; `DRAMACHAIN_AGENT_ALLOWED_HOSTS` adds more (comma-separated), and `*` turns the check off. Matching ignores case and the port; `*.example.com` matches subdomains of `example.com` (not `example.com` itself), and IPv6 addresses can be listed with or without brackets. With a non-loopback `--host`, `web` refuses to start unless `DRAMACHAIN_AGENT_WEB_PASSWORD` is set. Tasks are stored under `DRAMACHAIN_AGENT_WORK_DIR` (default `generation/.working_dir`); batches submitted from the UI run through `shared` or `batch`.

> **Security.** Even when it listens only on the local machine, other web pages open in the same browser may be able to reach the local service, so always set a password. To serve other machines, set a password and list the host names clients use in `DRAMACHAIN_AGENT_ALLOWED_HOSTS`.

Like the batch commands, `dramachain-agent web` changes into `generation/` (or `$DRAMACHAIN_AGENT_HOME`) at start-up, so relative paths in task configs are resolved against it. To run the app under another ASGI setup, use the application factory `dramachain_agent.web:create_app`. It builds the same app, password login and host check included, but does not change directory, so start it from `generation/`:

```bash
cd generation
uvicorn --factory dramachain_agent.web:create_app --host 127.0.0.1 --port 8502
```

## AutoJudger

AutoJudger lets a vision-language model score the candidate portraits, keyframes and clips while the pipeline runs. `auto_fixed` keeps the best candidate; `auto_adaptive` also regenerates items that score below a threshold. It is quality control inside generation, not the benchmark evaluator: benchmark scores come from [`../evaluation/`](../evaluation/).

```yaml
selection_mode: auto_fixed       # manual (default) | random | auto_fixed | auto_adaptive
judger: gemini_3_flash.yaml      # a file in configs/components/judger/, a path, or an inline mapping
character_candidate_count: 3     # auto_fixed compares at least two candidates
frame_candidate_count: 3
video_candidate_count: 2
```

For benchmark items keep `selection_mode: manual`, which keeps each model's first output. [docs/auto_judger.md](docs/auto_judger.md) covers the modes, the rubric, the adaptive loop and failure handling; [docs/selection.md](docs/selection.md) covers how candidates become the canonical files.

## Object storage

By default (`storage.backend: none`) media are sent to the model APIs inline as base64 and reports stay local. With an S3-compatible bucket, reference images and AutoJudger media are passed by URL, `--export` uploads each run's `final_report.json` together with its media, and the Web workbench uploads script reference images. Install the `s3` extra and configure the bucket in `configs/global.yaml` or with environment variables. A non-empty variable wins over `global.yaml`; `S3_KEY_PREFIX` wins whenever it is set, even to an empty value (`.env.example` leaves it commented out, so the `key_prefix` of `global.yaml`, `dramachain-agent/`, applies).

| `configs/global.yaml` | Environment variable | Meaning |
|---|---|---|
| `storage.backend` | `DRAMACHAIN_AGENT_STORAGE_BACKEND` | `none` or `s3` |
| `storage.s3.bucket` | `S3_BUCKET` | bucket name |
| `storage.s3.region` | `S3_REGION` | region |
| `storage.s3.endpoint_url` | `S3_ENDPOINT_URL` | endpoint of a non-AWS provider; empty for AWS S3 |
| `storage.s3.public_url_base` | `S3_PUBLIC_URL_BASE` | public URL prefix of the uploaded objects |
| `storage.s3.key_prefix` | `S3_KEY_PREFIX` | prefix of all object keys |
| `storage.upload_dirs.*` | — | key prefix per use (reference images, judger media, reports, script images) |

Storage is active only when the backend is `s3` and both `bucket` and `public_url_base` are set; otherwise a warning is printed and media stay inline. Credentials come from the standard AWS credential chain.

## Exporting evaluation samples

```bash
dramachain-agent export --runs .working_dir/batch_runs/demo_shared_1a2b3c4d --out outputs/samples.jsonl
```

`--runs` takes batch directories, run directories or directories containing them; `_shared__*` directories are skipped. Unless `--stage` is given, each batch exports the stage of its first variable component: LLM → `storyboard`, image model → `image`, video model → `video` and `episode`. The model under evaluation is that stage's component. Failed or missing shots are skipped, never replaced. The exit status is 0 when samples were written, 1 when there was nothing to export, and 2 on argument or path errors. [docs/export.md](docs/export.md) describes the sample types, the paradigm label and every skip reason.

## Outputs

`batch` and `shared` write to `generation/.working_dir/batch_runs/<task_name>_<8 hex chars>/` by default:

```text
<task_name>_<8 hex chars>/
├── _batch_meta.json                     batch parameters; read by shared --resume and by export
├── batch_summary.json                   one entry per task: status, error, elapsed time, stage reached
├── _shared__<script_id>/                shared stage (shared only; removed unless keep_shared)
└── <llm>-<image>-<video>__<script_id>/  one run directory per combination and script
    ├── characters.json  storyboard.json  camera_tree.json  ...
    ├── character_portraits/<idx>_<name>/front.png  side.png  back.png
    ├── shots/<i>/  shot_description.json  first_frame.png  video.mp4  candidates ...
    ├── final_video.mp4  final_video_report.json  final_report.json
    └── run.log  api_call.log  _metrics.json  .pipeline_run_state.json
```

[docs/run_layout.md](docs/run_layout.md) lists every file; [docs/selection.md](docs/selection.md) explains which candidate becomes `video.mp4` and the other canonical files. `dramachain_agent/tools/view_report.html` displays a `final_report.json` in the browser.

## Tests

```bash
cd generation
uv sync --extra web --extra s3          # also installs the dev group (pytest)
uv run pytest
# or with pip
pip install -e ".[web,s3]" pytest pytest-asyncio
pytest
```

The tests are offline; all HTTP and SDK calls are mocked. Tests that need the `web` extra are skipped without it. With the evaluation package (`../evaluation`) installed in the same environment, `tests/test_export_contract.py` also checks exported samples against the evaluator.

## Documentation

| Document | Content |
|---|---|
| [docs/shared_batch.md](docs/shared_batch.md) | shared-stage batches: fork rules, copied artifacts, config keys, resuming, choosing the fork stage |
| [docs/run_layout.md](docs/run_layout.md) | every file of a run directory, by stage and paradigm |
| [docs/auto_judger.md](docs/auto_judger.md) | AutoJudger: modes, judger YAMLs, adaptive loop, failures |
| [docs/selection.md](docs/selection.md) | `selection.json`, `frame_selection.json`, `character_portrait_selection.json` |
| [docs/export.md](docs/export.md) | `dramachain-agent export`: sample types, paradigm, fields, skip reasons |

## Acknowledgement

DramaChain Agent is adapted from [HKUDS/ViMax](https://github.com/HKUDS/ViMax).

## Citation

See the [repository README](../README.md#citation).

## License

MIT, see [LICENSE](LICENSE). The rest of the repository is under Apache-2.0 ([../LICENSE](../LICENSE)).

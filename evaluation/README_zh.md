# DramaChain Bench — Evaluation Framework

DramaChain Bench 的评测框架。它在同一套维度体系上，给 AI 短剧生产的每个阶段打分：分镜、关键帧、分镜视频、成片。打分由 agentic 判官（DramaChain Agentic Judge）完成。

[论文](https://arxiv.org/abs/2609.00646) · [项目主页](https://dramachain-bench.github.io) · [English](README.md) · [仓库总览](../README_zh.md)

## 框架组成

**维度体系。** 5 条评测轴在 6 个粒度上展开。每个叶子维度都有五档评分锚点（rubric）和封闭的归因标签表；多数维度还有一份逐条核查清单，判官须逐条查完。用 `python -m dramachain schema` 列出全部维度（加 `--stage video` 只看一个阶段）。

| 轴 | 含义 |
|---|---|
| Q | 视觉质量 |
| F | 输入遵循：忠实遵循上游输入，不丢、不错、不杜撰 |
| C | 内部一致：同一要素跨时间、跨镜头、跨集稳定 |
| P | 生成合理：合乎物理与逻辑，下游可执行 |
| E | 影视表现力 |

| 粒度 | `stage` | `shot_scope` | 被评内容 |
|---|---|---|---|
| 分镜设计 | `storyboard` | `single` | 生成的分镜脚本（文字） |
| 单镜关键帧 | `image` | `single` | 一个分镜的关键帧、角色设定图或宫格图 |
| 整集关键帧 | `image` | `cross` | 一集的全部关键帧 |
| 单镜视频 | `video` | `single` | 一段分镜视频 |
| 整集分镜视频 | `video` | `cross` | 一集的全部分镜视频 |
| 成片 | `episode` | `single` | 剪好的整集成片 |

维度按样本门控：有的只适用于特定输入范式（`fflf2v`、`grid2v`、`keyframe2v`、`multiref2v`），有的只在有台词时启用，有的只在有多张图可比时启用。用 `python -m dramachain dims` 查看一条样本实际启用哪些维度。

**agentic 模式（默认）。** 主 agent 先做维度门控，再用一次模型调用剔除内容上明显不适用的维度（比如画面里没有任何文字时的文字稳定类维度）。剩下的每个维度交给一个子 agent。子 agent 先跑按维度方法路由到的取证工具：感知小模型、OCR / ASR，分镜阶段则是文本分析工具。随后判官模型对照 rubric 和核查清单打分，同时看得到工具读数和媒体。不少维度还允许判官在定档前多轮调用工具（放大、画框、抽帧、切音频）。分数由代码从 L2 维度聚合到 L1 分组，再到总分。`--model a,b` 让多个判官模型各评一遍，逐维取平均。

```text
样本 ─► 主 agent：按范式 / 台词 / 图片数门控
          + 一次集中选维调用：剔除明显不适用的维度
             │
             ▼  每个维度一个子 agent，并行
   ┌──────────────────────────────────────────────────────────────┐
   │ 按维度方法路由的取证工具                                     │
   │   感知小模型 · OCR / ASR · 分镜文本分析                      │
   │                        ▼                                     │
   │ 判官模型：rubric + 核查清单 + 工具读数 + 媒体                │
   │   ↻ 可选的多轮工具调用：放大、画框、抽帧、音频               │
   │                        ▼                                     │
   │ 1-5 分 · 标签 · 理由 · 证据定位                              │
   └──────────────────────────────────────────────────────────────┘
             │
             ▼
   聚合 L2 → L1 → 总分                 （--model a,b：逐维取平均）
```

**mock 模式。** 离线自检：分数确定、可复现，不调用任何模型，也不跑取证工具。

## 安装

需要 Python 3.10 或更高版本。本文所有命令都在仓库的 `evaluation/` 目录下执行：

```bash
cd evaluation
pip install -e .                       # 核心：命令行与两种模式
pip install -e ".[perception]"         # 取证工具依赖（torch、timm、insightface 等）
bash dramachain/agents/models/download.sh   # 取证工具权重，全部来自公开来源（默认集合）
```

评测视频需要 ffmpeg / ffprobe，例如 `apt-get install ffmpeg` 或 `conda install -c conda-forge ffmpeg`。不在 `PATH` 里时，用 `DRAMACHAIN_FFMPEG` / `DRAMACHAIN_FFPROBE` 指定。

只装核心就能跑全部模式。用 agentic 模式评图片和视频时还要跑取证工具，需要 `perception` extra 和模型权重。缺了它们，各工具报「不可用」，判官只看媒体打分（见[缺依赖时的降级](#取证工具与缺依赖时的降级)）；装齐后结果更可靠。[`dramachain/agents/models/MANIFEST.md`](dramachain/agents/models/MANIFEST.md) 列出了每个模型、权重来源和服务的维度。

**许可受限的模型默认关闭，需自行确认许可后再启用。** YOLO 检测与姿态工具（Ultralytics，AGPL-3.0）要 `pip install ultralytics` 并运行 `download.sh --with-yolo`。DINOv3（DINOv3 License）要运行 `download.sh --with-dinov3`。缺哪个，依赖它的证据就缺失，不换用其他模型，运行时会提醒一次。详见[第三方模型与许可证](#第三方模型与许可证)。

## 配置

```bash
cp .env.example .env    # 然后填上要用的判官模型的 key
```

API key 只从环境变量读取，而且在发请求时才读。启动时会载入当前目录的 `.env`（或 `DRAMACHAIN_ENV_FILE` 指定的文件），已经设置的环境变量不会被覆盖。

agentic 模式的预设判官模型（`python -m dramachain models` 可查看哪些 key 已设置）：

| 预设 | 接口 | Key | Base URL（可选） | 视频输入 |
|---|---|---|---|---|
| `gemini-3.1-pro-preview` | Gemini API | `GEMINI_API_KEY` | `GEMINI_BASE_URL` | 原生视频 |
| `gpt-5.6-sol` | OpenAI Responses API | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | 抽帧 |
| `claude-fable-5` | Anthropic Messages API | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` | 抽帧 |
| `doubao-seed-2.1-pro` | 火山方舟 Responses API | `ARK_API_KEY` | `ARK_BASE_URL` | 原生视频 |

各阶段默认判官：`storyboard` → `gpt-5.6-sol`，`image` → `doubao-seed-2.1-pro`，`video` 与 `episode` → `gemini-3.1-pro-preview`。`--model` 会对整次运行覆盖这一默认。

Base URL 沿用各家 SDK 的约定。`OPENAI_BASE_URL` 含 `/v1`（默认 `https://api.openai.com/v1`；本地 vLLM 写 `http://localhost:8000/v1`）。`ARK_BASE_URL` 含 `/api/v3`（默认 `https://ark.cn-beijing.volces.com/api/v3`）。`GEMINI_BASE_URL` 与 `ANTHROPIC_BASE_URL` 不含版本段。**`gpt-5.6-sol` 预设和 `openai-compatible:<model_id>` 读的是同一对 `OPENAI_BASE_URL` / `OPENAI_API_KEY`。** 因此把 `OPENAI_BASE_URL` 指向本地服务，`gpt-5.6-sol` 预设也会一起被改道。

**自定义判官模型。** 任何 OpenAI 兼容的 chat-completions 服务都可以用 `openai-compatible:<model_id>` 接入。它收到的是图片（视频会先抽帧），API key 可有可无：

```bash
python -m dramachain run --input examples/samples_local.jsonl --stage storyboard --model openai-compatible:Qwen/Qwen2.5-VL-72B-Instruct --out runs/local
```

需要更细的控制时，把 JSON 对象 `{名称: 配置}` 写进一个文件，再让 `DRAMACHAIN_MODELS_FILE` 指向它。每一项新增一个模型，或替换同名预设。字段如下：`adapter`（`openai_compat`、`openai_responses`、`google` 或 `anthropic`）；`model`（厂商侧模型 ID）；`base_url`；`base_url_env`（覆盖 `base_url` 的环境变量）；`endpoint`（请求路径）；`api_key_env`（存放 key 的环境变量，服务无需鉴权时省略）；`supports_video`（直接发视频而不是抽帧）；`download_images`（把媒体转成 data URI 内联，公开 API 与本地文件都要开）。`timeout`、`max_tokens`、`stream`、`extra_body`、`cache_control` 原样交给 adapter。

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

其他可选环境变量：

| 变量 | 作用 |
|---|---|
| `DRAMACHAIN_ENV_FILE` | 要载入的 `.env` 文件（默认 `./.env`） |
| `DRAMACHAIN_MODELS_FILE` | 自定义判官模型的 JSON 文件（见上） |
| `DRAMACHAIN_CACHE_DIR` | 下载媒体的缓存目录（默认 `~/.cache/dramachain`） |
| `DRAMACHAIN_TMPDIR` | 转码视频、放大裁剪等临时文件的目录（默认系统临时目录） |
| `DRAMACHAIN_CALL_RETRIES`、`DRAMACHAIN_CALL_RETRY_WAIT` | 每次模型调用的尝试次数（默认 3）与间隔秒数（默认 10）；只重试传输层错误与 408、429、5xx。agentic 判官在此之上对这类失败再重试最多两次，两层重试是叠加的：默认设置下，一直失败的调用最多会发 3 × 3 = 9 次，之后该维度才记为失败 |
| `DRAMACHAIN_VLM_CONCURRENCY` | 每条样本、每个判官模型同时在途的判官模型调用上限（默认 3 × `--tool-concurrency`，至少 16）。`--concurrency N` 时，同时在途的调用最多是它的 N 倍 |
| `DRAMACHAIN_VIDEO_PAYLOAD_MB` | 一次判官请求里全部内联媒体的预算，按编码后（base64）体积计，单位 MB（默认 90）。超出时视频按分辨率阶梯逐档转码，直到视频连同随附的图片放得下 |
| `DRAMACHAIN_MEDIA_PAYLOAD_MB` | 一次判官请求里图片的预算，按编码后体积计，单位 MB（默认 32）；超出时图片下采样 |
| `DRAMACHAIN_MASTER_PLAN` | 设为 `0` 关闭剔除不适用维度的集中选维调用 |
| `DRAMACHAIN_AGENTIC_ZOOM` | 设为 `0` 关闭判官的多轮工具调用 |
| `DRAMACHAIN_AGG_LAMBDA` | L1、轴与总分聚合用的短板惩罚系数：(1 − λ) · 加权平均 + λ · 最差维度；默认 0，即纯加权平均 |
| `DRAMACHAIN_OCR_ENGINE` | `rapidocr`（默认）或 `paddle`（需另装 `paddleocr` 以及 `paddlepaddle` 或 `paddlepaddle-gpu`） |
| `DRAMACHAIN_CJK_FONT_PATH` | 工具在图上写标注时用的中文字体 |
| `DRAMACHAIN_QWEN_OMNI_URL` | 可选的 Qwen3-Omni 推理服务。一致性工具向它发 `POST <url>/inference`，请求体是 qwen-omni-utils 风格的 `messages`（图片以 data URI 给出，外加一段文字提示），从返回的 `{"text": ...}` 读答案。用来按场景给帧和图片分组，以及按身份给人物、说话人分组。不设时由评测模型分组，最后兜底用 DINOv3 相似度 |
| `DRAMACHAIN_FFMPEG`、`DRAMACHAIN_FFPROBE` | ffmpeg / ffprobe 不在 `PATH` 里时的可执行文件路径 |

媒体以 base64 内联进判官请求，体积是文件大小的 4/3。各家服务都限制单次请求的内联体积（Gemini API 最多接受 100 MB 内联数据），上面的默认值在这一上限下留出了 prompt 的余量。对请求上限更小的服务，请把两项预算调低。

## 快速开始

```bash
# 离线自检：不调用模型，不跑取证工具
python -m dramachain run --input examples/samples.jsonl --mode mock --out runs/mock

# 生成本地演示媒体（需要 ffmpeg），再用各阶段默认模型跑 agentic 判官
bash examples/make_demo_media.sh
python -m dramachain run --input examples/samples_local.jsonl --mode agentic --out runs/agentic

# 只评分镜样本，两个判官模型逐维取平均
python -m dramachain run --input examples/samples_local.jsonl --mode agentic --stage storyboard --model gpt-5.6-sol,claude-fable-5 --out runs/storyboard

# 打印某个维度的完整判分 prompt
python -m dramachain prompt --stage image --dim I-A1
```

对整份 `samples_local.jsonl` 跑 agentic 会调用三家厂商，每个阶段各用一个默认模型。用 `--stage` 或 `--model` 把范围限定在手上有 key 的模型。开跑前会先检查 key，缺哪个变量会直接报出来。其他常用命令：

```bash
python -m dramachain models
python -m dramachain schema --stage video
python -m dramachain dims --sample '{"stage": "video", "paradigm": "fflf2v", "shot_scope": "single", "meta_info": {"has_dialogue": false}}'
python -m dramachain run --input examples/samples_local.jsonl --stage video --concurrency 2 --tool-concurrency 2 --out runs/video
```

`--concurrency` 是并行评测的样本数，`--tool-concurrency` 是每条样本并行跑的取证工具数。全部参数见 `python -m dramachain run --help`。

## 输入格式

JSONL 文件，每行一条样本（也可以是装着列表、或 `{"samples": [...]}` 的 `.json` 文件）。[`examples/samples.jsonl`](examples/samples.jsonl) 里每种样本各有一条。

| 字段 | 含义 |
|---|---|
| `prompt_id` | 唯一 ID（必填） |
| `stage` | `storyboard`、`image`、`video` 或 `episode` |
| `shot_scope` | `single`（默认）或 `cross`（一集的全部镜头） |
| `paradigm` | 输入范式：`fflf2v`（首尾帧）、`grid2v`（宫格图）、`keyframe2v`、`multiref2v`（多参考） |
| `prompt` | `storyboard`：生成的分镜脚本，本身就是被评内容。其他阶段：生成输入（指令或分镜描述），被评的是媒体 |
| `reference_urls` | 参考图（角色设定、首尾帧、分镜宫格）。`image` 样本没有 `meta_info.output_frames` 时，这里就是生成图本身 |
| `video_res_url` | 生成的视频（`video`、`episode`） |
| `video_model` | 被评生成模型的名字，用于输出目录名 |
| `meta_info` | 各阶段的附加信息，见下表 |

常用的 `meta_info` 字段：

| 字段 | 阶段 | 用途 |
|---|---|---|
| `drama_id`、`episode` | 全部 | `drama_id` 决定输出分组。它和 `episode` 一起，把剧本里的人物小传关联到同一集的图片和视频样本 |
| `script` | `storyboard`、`episode` | 原始剧本，是被评内容的对照基准。其中 `【人物小传】` 一节会被抽出来，交给同一集的角色一致类维度 |
| `output_frames` | `image` | 一个分镜的生成关键帧（也接受 `gen_refs`） |
| `ref_inputs_ordered` | `image` | 生成模型收到的条件图（角色、场景、道具设定图），可附 `ref_input_labels`；也接受 `kf_inputs`（`{"char": [...], "scene": [...], ...}`） |
| `cross_frames` | `image` / `cross` | 一集的全部关键帧 |
| `cross_shot_videos` | `video` / `cross` | 按顺序排列的分镜视频：`[{"shot_id": "0", "url": "..."}, ...]` |
| `has_dialogue` | `video` | 视听分组（`V-E`、`MV-E`）的门控：有台词才评。标成 `false` 时会再用 prompt 和剧本复核：文本里有标出台词的写法（「」、『』，或 `说：` / `says:` 这类言说动词加冒号）就以文本为准 |
| `content_type`、`elem_kind`、`elem_name`、`shot_id` | 任意 | 描述性字段，供你自己记账，判官不读 |

媒体可以写 `http(s)` URL、绝对路径、`file://` URI，或相对 JSONL 文件的路径。[`examples/samples_local.jsonl`](examples/samples_local.jsonl) 用的是指向 `examples/media/` 的相对路径。

## 从生成产物得到样本

[`../generation/`](../generation/) 里 DramaChain Agent 的 `dramachain-agent export` 命令把它的运行目录转成上述格式的样本文件：为被比较的环节写出上表各粒度的样本（分镜、关键帧与角色设定图、分镜视频、整集关键帧与整集分镜视频、成片），被评模型写在 `video_model` 里。详见 [`../generation/docs/export.md`](../generation/docs/export.md)（英文）。

```bash
dramachain-agent export --runs ../generation/.working_dir/batch_runs/demo_shared_1a2b3c4d --out generated.jsonl
python -m dramachain run --input generated.jsonl --mode mock --out runs/generated_mock
```

`dramachain-agent` 随生成部分的包一起安装（`pip install -e ../generation`）；两个包可以装在同一个 Python 3.12 环境里。

## 输出格式

```text
runs/<name>/
├── index.json                  # 模式、样本数、按短剧与子任务的汇总
└── <drama_id>/subtasks/<stage>__<shot_scope>__<video_model>/
    ├── result.jsonl            # 每条样本一条记录
    └── summary.json            # n、n_failed、avg_overall、prompt_tokens、completion_tokens
```

每条记录包含样本标识（`prompt_id`、`stage`、`paradigm`、`shot_scope`、`video_model`、`drama_id`）、`mode`、`models` 和 `review`。`review` 的主要字段：

| 字段 | 内容 |
|---|---|
| `verdict.dims[<L1>].L1_score` | L1 分组得分：默认设置下是其 L2 分数的平均值取整；技术质量（`I-A1` / `V-A1`）低于 3 时封顶为 2 |
| `verdict.dims[<L1>].L2[<k>]` | 单个叶子维度：`score`（1-5；多模型平均可能带小数）、`loss_mask`（N/A）、`tags`、`reason`、`markers`（证据定位：文本片段、图像框、帧、片段、镜头、镜头区间）、`tool_calls`（进了 prompt 的工具证据）、`api_calls`（按时间排列的全部工具与模型调用，含被跳过的工具及原因）、`metrics` |
| `verdict.overall` | `score`（默认设置下是全部维度按轴加权平均后取整）、`score_raw`、`axis_scores` |
| `active_dims`、`masked_dims`、`master_plan` | 实际评测的维度、被门控掉的维度、集中选维调用的决定 |
| `failed_dims`、`error`、`execution_failed` | 没有产出分数的维度及原因；`execution_failed` 表示这条样本因报错而没能评分（见表后说明） |
| `usage_main_agent`、`usage_subagents` | 集中选维调用与判分调用的 token 用量 |
| `ensemble` | 多模型运行：`[{"model": ..., "review": ...}]`，各模型各自的结果 |

判分调用失败（比如模型服务连不上）时，该维度进 `failed_dims`、没有分数，`error` 写作 `N dimension(s) failed: K1, K2`。视频样本的视频下载不下来时，能收视频的判官照样拿到视频 URL；只收图片的判官则无从看起，这些维度以 `video unavailable: download failed` 失败，绝不会拿参考图顶替视频去打分。

因报错而一个维度都没评出分（有维度失败，且没有任何维度得分）时，样本置 `execution_failed`；若有维度返回了结果（比如其余维度是 N/A），verdict 保留以便排查。完全无从评测时样本同样记失败，但没有 verdict：没有任何适用维度，或所有子 agent 都抛了异常。全部维度都是 N/A 的样本不算失败；只要有一个维度评出了分，样本也不算失败，失败的维度仍列在 `failed_dims` 里。失败样本计入 `summary.json` 的 `n_failed`。

`usage_*` 与 `summary.json` 里的 token 合计只算集中选维调用和判分调用。判分之前的模型调用（目标确认、主体检测、事件拆解）会带着用量记在各维度的 `api_calls` 里，但不计入合计；分镜阶段的文本分析工具完全不计。请把合计当作下限，而不是完整成本。

## 取证工具与缺依赖时的降级

每个维度按它的方法描述路由到取证工具。例如 `quality_metric`（DOVER、OpenCV）、`identity_sim`（ArcFace、Re-ID、DINOv3）、`style_csd`（CSD）、`asr_wer`（faster-whisper、DNSMOS、Resemblyzer）、`syncnet`、`ocr_track`（RapidOCR）。分镜维度用的文本分析工具调用的就是判官模型本身。模型、工具、维度的完整对应表见 [`MANIFEST.md`](dramachain/agents/models/MANIFEST.md)。

缺了模型不会让评测失败，也不会凭空编造替代指标。唯一的替代是下面列出的有意设计的回退（模型版本、ASR 模型大小、分组来源）：

- **工具跑不起来就报「不可用」。** 缺包、缺权重文件、模型加载失败、推理出错，都按这条处理：该工具在维度的 `api_calls` 里记为跳过并写明原因（例如 `tool error: ModuleNotFoundError: No module named 'insightface'`），产出不进 prompt，判官只看媒体给该维度打分，该维度也不算失败。每个工具第一次失败时记一条警告日志，之后不再重复。
- **没有可测的对象时同样如此。** 例如单张图又没有参考图、样本没有视频、VideoPhy-2 未安装。跨镜头、跨成片的身份比对出于准确性考虑默认关闭。
- **没装 `ultralytics` 或 DINOv3 时**（默认如此），依赖它们的工具报「不可用」或缺少相应字段，并提醒一次，不拿其他模型顶替（见[第三方模型与许可证](#第三方模型与许可证)）。
- **工具内部的回退。** 装了 `ultralytics` 时，SAM2.1 回退 MobileSAM，YOLO26 回退 YOLOv8n。缺 Re-ID 权重时，`identity_sim` 改用 DINOv3 体态特征。ASR 工具依次找 faster-whisper 的 `large-v3`、`large-v3-turbo`、`small`，用先找到的权重。场景与身份分组在设了 `DRAMACHAIN_QWEN_OMNI_URL` 时用 Qwen3-Omni，否则用评测模型，最后兜底用 DINOv3 相似度。
- **没有 ffmpeg 时**，判官的视频工具会从它的工具列表里摘掉。

所以只装核心时，评媒体主要靠判官自己看。装上 `perception` extra 并下好 `download.sh` 的权重，判官还能拿到工具测出的证据和参考档位，结果更可靠。

`python -m dramachain.agents.tools.perception` 会逐个尝试加载感知后端，并打印每个的 OK / FAIL。

**GPU。** 没有 GPU 时全部跑在 CPU 上。torch 能看到 CUDA 设备时，torch 系工具会用上它们，并按维度轮流分到各张卡。`DRAMACHAIN_DEVICE` 用来固定设备（`cpu`，或 `cuda:N`，后者同时关闭轮询），`DRAMACHAIN_GPUS` 限制最多用几张卡。ONNX 系工具（InsightFace、DNSMOS）默认留在 CPU，设 `DRAMACHAIN_ORT_DEVICE=gpu` 才上 GPU。ASR（faster-whisper，int8）固定在 CPU 上跑，因为它和 torch 在同一进程里用 GPU 会崩溃。评视频建议有 GPU：DOVER、CSD 在 CPU 上很慢，启用 YOLO 工具后 SAM2.1 也是。

## 目录结构

`evaluation/` 目录下：

```text
dramachain/
├── cli.py              # python -m dramachain run | models | schema | dims | prompt
├── pipeline.py         # 批量评测、输出目录结构、多模型逐维平均
├── contract.py         # Sample / Review / Verdict 数据契约
├── scoring.py          # L2 → L1 → 总分聚合
├── schema/             # 维度体系：rubric、核查清单、标签、方法、门控
├── agents/             # 主 agent 与逐维度子 agent
│   ├── tools/          # 取证工具、感知后端、判官可调用的 agent 工具
│   └── models/         # download.sh 与 MANIFEST.md；感知模型权重下载到这里
├── judges/             # agentic 判官与 mock 判官
└── llm/                # 厂商适配器、模型注册表、媒体处理
docs/prompt_assembly.md # 判分 prompt 是怎么拼起来的
examples/               # 样本文件与演示媒体脚本
tests/
```

## 测试

```bash
pip install -e ".[dev]"
pytest tests
```

## 第三方模型与许可证

模型权重不在本仓库中，也不受本仓库 Apache-2.0 许可覆盖。`download.sh` 从各自的上游来源下载，各模型保留自己的许可证，其中有几个只允许非商业或研究用途。使用前请在 [`MANIFEST.md`](dramachain/agents/models/MANIFEST.md#licenses-of-the-weights) 里逐个核对所用模型的许可，商业用途尤其要注意。

许可限制使用的模型，要么需自行开启，要么不包含在本版本中：

| 模型 | 许可证 | 本版本中 |
|---|---|---|
| YOLO26 / YOLOv8 检测与姿态（连同 SAM2.1 / MobileSAM） | AGPL-3.0 | 需自行开启：`pip install ultralytics`、`download.sh --with-yolo` |
| DINOv3 ViT-L/16 | DINOv3 License | 需自行开启：`download.sh --with-dinov3` |
| MUSIQ、NIMA、TOPIQ-NR（pyiqa） | 非商业 | 不包含 |
| ImageBind | CC BY-NC-SA 4.0（代码）、CC BY-NC 4.0（权重） | 不包含 |
| RAFT 光流（torchvision 权重） | 权重未公布许可证 | 不包含 |

不用这些模型时，技术画质与美学来自 DOVER 和判官模型，运动平滑与动态幅度来自 OpenCV 帧差并结合镜头硬切来读，声画同步来自 SyncNet 和判官模型。没装 `ultralytics` 时，姿态与构图工具（`axis_check`、`body_structure`、`framing_check`）报「不可用」，`identity_sim` 改按整帧而不是逐人裁剪取证。没有 DINOv3 时，`identity_sim` 只报人脸部分，`frame_follow` 只报 SSIM、没有 `dino_to_ref_mean`，`dino_ref_sim` 缺失。缺失的受限模型不会被其他模型顶替，运行时会提醒一次，并说明怎样启用。

## 引用

使用 DramaChain Bench 时请引用论文，BibTeX 见[仓库总览](../README_zh.md#引用)。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

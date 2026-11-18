# DramaChain Agent

DramaChain Agent 是 DramaChain Bench 的短剧生产流水线：一个多智能体系统，把剧本依次做成角色、分镜、关键帧、分镜视频和剪好的成片，LLM、图像、视频模型都可以替换。

[论文](https://arxiv.org/abs/2609.00646) · [项目主页](https://dramachain-bench.github.io) · [English](README.md) · [仓库总览](../README_zh.md)

## 功能概览

一次运行对应一个剧本和一组 LLM、图像、视频组件，依次经过五个阶段。每个阶段把产物写进运行目录；产物已存在时跳过该阶段，所以运行可以续跑，也可以在任一阶段后停下。

1. **LLM 文本。** 提取角色（宫格与多参考范式下还提取关键场景和道具），设计分镜，把每个镜头展开成详细的镜头描述，按机位给镜头分组，并估计每个镜头的时长。
2. **角色与参考元素。** 每个可见角色的正面、侧面、背面肖像；关键场景和道具的参考图（宫格与多参考范式）。
3. **帧图。** 每个镜头的关键帧：视范式而定，是首帧（和尾帧）、一张宫格图，或若干张独立关键帧。多参考范式跳过这一阶段。
4. **分镜视频。** 视频模型为每个镜头生成一段视频。
5. **成片。** 把各镜头视频拼成 `final_video.mp4`，并写出报告。

生成范式决定分镜视频由什么生成：

| 范式 | 配置里的开关 | 视频输入 | 评测标签 |
|---|---|---|---|
| standard | 全部开关关闭，包括 `composite_grid: {enabled: false}` | 首帧，镜头需要时再加尾帧 | `fflf2v` |
| ff_lf | `ff_lf_mode: {enabled: true}` 且 `composite_grid: {enabled: false}` | 同 standard | `fflf2v` |
| grid2v | `composite_grid: {enabled: true}` | 从 2×2 或 3×3 宫格图切出的分格 | `grid2v` |
| keyframe2v | `composite_grid: {enabled: true, strategy: keyframe2v}` | 2 到 9 张独立生成的关键帧 | `keyframe2v` |
| multiref | `multiref: {enabled: true}` | 角色肖像与场景 / 道具参考图 | `multiref2v` |
| smartref | `smartref: {enabled: true}` | 同 multiref，外加一张从父镜头视频截取的续接帧 | `multiref2v` |

这些开关最多只有一个生效：同时打开多个时，按 `smartref`、`multiref`、`composite_grid`、`ff_lf_mode` 的顺序取第一个，其余自动关闭。ff_lf 与 standard 的区别只在切换机位时：它参考父镜头的帧图，而不是先渲染一段转场视频。没有 `composite_grid` 块时按开启处理，也就是按 grid2v 运行，这要求视频模型至少能收 4 张参考图，所以示例配置把四个开关都显式写了出来，出厂时全部关闭（即 standard 范式，示例里列出的每个视频模型都能跑），注释里列出了可选值。各范式会写出哪些文件见 [docs/run_layout.md](docs/run_layout.md#paradigms)。

在 DramaChain Bench 中，`dramachain-agent shared` 每次为一个环节产出候选：上游阶段每个剧本只跑一次并共享，只在被评环节按模型分叉，同一题目的各个候选因此拿到完全相同的输入。随后 `dramachain-agent export` 把它们写成 [`../evaluation/`](../evaluation/) 评测框架读取的样本。

## 安装

需要 Python 3.12 或 3.13，以及 `PATH` 上的 FFmpeg（成片用 MoviePy 拼接，Web 工作台会直接调用 `ffmpeg` 与 `ffprobe`）。

```bash
cd generation
uv sync                          # 核心；可加 --extra web 和 / 或 --extra s3
# 或者用 pip
pip install -e .                 # 核心
pip install -e ".[web,s3]"       # 连同 Web 工作台与 S3 对象存储
```

用 uv 时，命令写成 `uv run dramachain-agent ...`，或者先激活 `.venv`。`web` extra（FastAPI、Uvicorn、python-multipart）只有 `dramachain-agent web` 需要；`s3` extra（boto3）只有对象存储需要。

请像上面这样在仓库内以 editable 方式安装（`uv sync` 装的也是 editable）。DramaChain Agent 在包所在的目录里找 `configs/`、`examples/`、`.env` 和默认的 `.working_dir/`，在仓库里就是 `generation/`。普通（wheel）安装时包旁边没有 `configs/` 与 `examples/`，这时要把环境变量 `DRAMACHAIN_AGENT_HOME` 指向仓库里的 `generation/` 目录。找不到 `configs/` 时，`batch`、`shared`、`web` 会打印一行指向 `DRAMACHAIN_AGENT_HOME` 的报错，并以退出码 2 退出。

`dramachain-agent` 有四个子命令：`batch`、`shared`、`web`、`export`；`dramachain-agent <命令> --help` 列出各自的参数。命令行提示、Web 界面和大部分 prompt 是中文；示例剧本有中文也有英文。

## 配置

### API key 与环境变量

```bash
cp .env.example .env    # 在 generation/ 下；填上要用的厂商的 key
```

命令启动时载入 `generation/.env`，与在哪个目录执行无关；环境里已经设置的变量优先。`.env.example` 把变量分成模型厂商 key、对象存储、生成选项和 Web 界面四组。注释请单独占一行：写在空值后面的 `# ...` 可能被当成值。key 从不写在 YAML 里：每个组件用 `api_key_env` 指明存放 key 的环境变量。缺 LLM 或 judger 的 key 时运行一开始就失败；缺图像或视频模型的 key 时，在第一次调用该模型时失败。

| 变量 | 用途 |
|---|---|
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY`、`DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`、`ARK_API_KEY`、`MOONSHOT_API_KEY`、`ZHIPUAI_API_KEY`、`MINIMAX_API_KEY` | 各厂商的 key，见[自带组件](#自带组件) |
| `DRAMACHAIN_AGENT_STORAGE_BACKEND`、`S3_BUCKET`、`S3_REGION`、`S3_ENDPOINT_URL`、`S3_PUBLIC_URL_BASE`、`S3_KEY_PREFIX` | 对象存储，见[对象存储](#对象存储) |
| `AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY` | S3 凭证（也可以用标准 AWS 凭证链里的其他来源） |
| `DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE` | 设为 `1` / `true` / `yes` / `on` 时，场景与道具参考图的 prompt 随风格切换（非真人风格改用插画措辞并加反写实约束）；`0`（默认）对所有风格用同一套措辞，保证图像模型之间可比 |
| `DRAMACHAIN_AGENT_WEB_PASSWORD` | Web 工作台密码；留空表示不需要登录，这时 `web` 拒绝以非回环地址的 `--host` 启动 |
| `DRAMACHAIN_AGENT_ALLOWED_HOSTS` | 逗号分隔，在默认的 `localhost`、`127.0.0.1`、`::1` 之外追加 Web 工作台接受的主机名；设为 `*` 时关闭主机名检查 |
| `DRAMACHAIN_AGENT_WORK_DIR` | Web 工作台的工作目录（默认 `generation/.working_dir`；相对路径按 `generation/` 解析） |
| `DRAMACHAIN_AGENT_HOME` | 存放 `configs/`、`examples/`、`.env` 与默认 `.working_dir/` 的目录（默认 `generation/`）；要在环境里设置，不能写进 `.env`，因为它决定了从哪里读 `.env` |

### `configs/global.yaml`

只放对象存储设置（见[对象存储](#对象存储)）。流水线与 AutoJudger 的设置按批次配置。

### 组件 YAML

`configs/components/{llm,image,video,judger}/` 下每个模型一个 YAML 文件。批次里用文件名或路径引用它们；文件名（去掉扩展名）会成为运行目录名的一部分，也是导出样本里的模型名。以视频组件为例（`configs/components/video/veo_3_1.yaml`）：

```yaml
class_path: dramachain_agent.tools.VideoGeneratorVeoGoogleAPI   # 生成器类
candidate_count: 1                  # 每段视频的候选数
max_reference_images: 3             # 模型能收的参考图张数
supported_durations: [4, 6, 8]      # 模型接受的视频时长（秒）
inference_params:                   # 每次生成调用都会带上
  duration_seconds: 4
  aspect_ratio: '16:9'
  resolution: '720p'
init_args:                          # 生成器类的构造参数
  model: veo-3.1-generate-preview
  api_key_env: GEMINI_API_KEY       # 存放 key 的环境变量
  poll_interval: 10.0
  api_timeout: 1800
max_requests_per_minute: 10         # 限流，按单次运行计
max_requests_per_day: 10000
```

- `class_path` 是 `dramachain_agent.tools` 里的生成器类。LLM 组件固定使用 `LLMVLMGenerator`；judger 组件没有 `class_path`。
- `init_args` 是构造参数：`model`、`base_url`（Gemini API 的图像和视频类不接受）、`api_key_env`、超时、重试和 `max_concurrent_requests`；不认识的键会被忽略。LLM 与 judger 组件另有 `provider`（任何 OpenAI 兼容接口都填 `openai`，其余为 `anthropic` 或 `gemini`），以及可选的 `supports_temperature`、`temperature`、`max_tokens`、`max_tokens_param`、`extra_body`（如 `reasoning_effort`、`thinking`）、`extra_headers`、`json_mode`。
- `candidate_count` 是每张关键帧（图像组件）或每段视频（视频组件）的候选数；图像组件可以另设 `character_candidate_count` 控制肖像候选数。`inference_params` 里写了整数 `seed` 时，第 *k* 个候选用 `seed + k`。
- 视频组件还声明 `flf2v_supported`（默认 `true`）、`max_reference_images` 和 `supported_durations`。镜头时长会收敛到 `supported_durations` 里的值；Seedance、Wan、MiniMax 三个类还会按最长可用时长规划分镜。
- 限流与 `max_concurrent_requests` 按单次运行计，`--parallel N` 时实际上限是它们的 N 倍。

新增模型时，复制一个同厂商的 YAML，改 `init_args.model`（必要时改 `base_url` / `api_key_env`），再按文件名引用新文件。

### 自带组件

LLM（`configs/components/llm/`）：

| 文件 | 模型 | 接口 | Key |
|---|---|---|---|
| `claude_opus_4_8.yaml` | Claude Opus 4.8 | Anthropic | `ANTHROPIC_API_KEY` |
| `deepseek_v4_1_flash.yaml` | DeepSeek V4.1 Flash | DeepSeek（OpenAI 兼容） | `DEEPSEEK_API_KEY` |
| `doubao_seed_2_0_pro.yaml` | Doubao Seed 2.0 Pro | 火山方舟 | `ARK_API_KEY` |
| `gemini_3_1_pro.yaml` | Gemini 3.1 Pro Preview | Gemini API | `GEMINI_API_KEY` |
| `glm_5_1.yaml` | GLM-5.1 | 智谱（OpenAI 兼容） | `ZHIPUAI_API_KEY` |
| `gpt_5_5.yaml` | GPT-5.5 | OpenAI | `OPENAI_API_KEY` |
| `kimi_k2_6.yaml` | Kimi K2.6 | Moonshot（OpenAI 兼容） | `MOONSHOT_API_KEY` |
| `qwen3_8_max.yaml` | Qwen 3.8 Max | 阿里云百炼 DashScope | `DASHSCOPE_API_KEY` |

图像模型（`configs/components/image/`）：

| 文件 | 模型 | 接口 | Key |
|---|---|---|---|
| `gpt_image_2.yaml` | GPT Image 2 | OpenAI Images | `OPENAI_API_KEY` |
| `gpt_image_2_5_sunburst.yaml` | GPT Image 2.5 Sunburst | OpenAI Images | `OPENAI_API_KEY` |
| `nano_banana_2.yaml` | Nano Banana 2（Gemini 3.1 Flash Image） | Gemini API | `GEMINI_API_KEY` |
| `nano_banana_pro.yaml` | Nano Banana Pro（Gemini 3 Pro Image） | Gemini API | `GEMINI_API_KEY` |
| `seedream_5_pro.yaml` | Seedream 5.0 Pro | 火山方舟 | `ARK_API_KEY` |

视频模型（`configs/components/video/`）：

| 文件 | 模型 | 接口 | Key | 参考图张数 | 时长（秒） |
|---|---|---|---|---|---|
| `minimax_h3.yaml` | MiniMax-H3 | MiniMax | `MINIMAX_API_KEY` | 9 | 4–15 |
| `seedance_2_5.yaml` | Seedance 2.5 | 火山方舟 | `ARK_API_KEY` | 30 | 4–30 |
| `veo_3_1.yaml` | Veo 3.1 | Gemini API | `GEMINI_API_KEY` | 3 | 4、6、8 |
| `wan_3_0.yaml` | Wan 3.0 | 阿里云百炼 DashScope | `DASHSCOPE_API_KEY` | 10 | 2–30 |

AutoJudger 用的 VLM（`configs/components/judger/`）：

| 文件 | 模型 | 接口 | Key |
|---|---|---|---|
| `claude_opus_4_8.yaml` | Claude Opus 4.8 | Anthropic | `ANTHROPIC_API_KEY` |
| `gemini_3_1_pro.yaml` | Gemini 3.1 Pro Preview | Gemini API | `GEMINI_API_KEY` |
| `gemini_3_flash.yaml` | Gemini 3 Flash Preview | Gemini API | `GEMINI_API_KEY` |
| `gpt_5_5.yaml` | GPT-5.5 | OpenAI | `OPENAI_API_KEY` |

各 YAML 的注释里写了厂商文档地址，有国际站接口的也一并注明。

### 风格与时长档位

批次的 `style` 文本（默认 `动漫风格`）会写进 prompt，同时按关键词匹配 `configs/styles/` 里的预设：`live_action.yaml` 允许写实画面，`manju.yaml`（漫剧）不允许。预设按文件名顺序逐个尝试，出现在否定语境里的关键词（如「非写实」「not realistic」）不算命中，第一个命中的预设说了算；都不命中时按不允许写实处理。不允许写实时，宫格视频 prompt 与宫格合成图 prompt 会加反写实约束（开了 `DRAMACHAIN_AGENT_KEY_ELEMENT_STYLE_AWARE` 时，场景与道具 prompt 也会加）。Web 工作台还用预设里的 `style_text`、`requirement`、`recommended_video` 预填表单。新增预设就是新增一个同样结构的 YAML 文件。

`configs/short_drama_duration_tiers.yaml` 只供 Web 工作台的短剧批量任务使用。开启时长分桶后，所选视频模型被分进若干档（出厂为 `dur8`、`dur15`、`dur30`）：列在某档 `models` 里的模型，或最长可用时长等于该档 `max_supported_eq` 的模型，共享同一份 LLM 文本、角色肖像、分镜和帧图，分镜按该档的 `duration` 规划。全流程对比中，分镜与帧图阶段由该档的 `placeholder` 模型代替视频模型。不命中任何一档的模型按各自的最长可用时长分组。命令行批次里对应的配置键是 `duration_aware_storyboard`、`adaptive_duration` 和 `max_shot_duration_override`（见 [docs/shared_batch.md](docs/shared_batch.md#keys)）。

## 批量运行

### 剧本集

一个 JSON 数组。每条有 `id` 和 `script`，可选 `reference_images`：由 `{"id": ...}` 组成的列表，每个 id 对应剧本集文件旁边 `script_reference_images/` 目录里的一张图（按去掉扩展名的文件名匹配）。这些图随剧本一起交给 LLM 阶段。其他字段批量命令不读。以 `_ep<N>` 结尾的剧本 id 表示某部剧的第 N 集，导出时据此填 `drama_id` 与 `episode`。[`examples/script_dataset.json`](examples/script_dataset.json) 里有三个合成剧本。20 个基准剧本以 `.docx` 原稿提供，见[基准剧本](#基准剧本)。

### `batch` 与 `shared`

```bash
cd generation

# 笛卡尔积：每个组合都完整跑一遍流水线
dramachain-agent batch --batch-config examples/batch.yaml
dramachain-agent batch --task-name demo --llm gpt_5_5.yaml --image gpt_image_2.yaml \
  --video seedance_2_5.yaml wan_3_0.yaml --script-dataset examples/script_dataset.json

# 共享阶段：固定组件每个剧本只跑一次，可变组件分叉
dramachain-agent shared --config examples/shared_batch.yaml
dramachain-agent shared --config examples/shared_batch.yaml --parallel 4 --keep-shared
```

出厂的 `examples/batch.yaml` 在 `sample_001` 上跑一个组合（`gpt_5_5` × `nano_banana_2` × `veo_3_1`）；`examples/shared_batch.yaml` 固定 `gpt_5_5` 与 `nano_banana_2`，分叉到 `veo_3_1` 和 `seedance_2_5`。两者都用 standard 范式。

`batch` 的组件都写成列表，每个 LLM × 图像 × 视频 × 剧本 组合从头跑一遍。`shared` 的配置里，写成单个值的组件是固定的，写成列表的是可变的；按 LLM → 图像 → 视频 的顺序，排在前面的固定组件每个剧本只在 `_shared__<script_id>/` 里跑一次，再复制到各个分支，每个分支只跑剩下的阶段。

- 产出基准候选时用 `shared`：同一环节的各个候选需要完全相同的上游输入。只要有组件是固定的，它也能省掉重复的上游调用。
- 需要每个组合各自从头独立生成时用 `batch`，例如比较由不同组件搭成的整条流水线。

分叉规则、复制哪些产物、各评测环节该在哪里分叉，见 [docs/shared_batch.md](docs/shared_batch.md)。

| 参数（配置键） | 含义 |
|---|---|
| `--task-name`（`task_name`） | 必填；批次目录为 `<output_dir>/<task_name>_<8 位十六进制>` |
| `--script-dataset`（`script_dataset`） | 必填；剧本集 |
| `--script-ids`、`--script-sample N`、`--script-seed` | 只跑一部分剧本 |
| `--style`（`style`） | 画面风格文本，默认 `动漫风格` |
| `--language`（`language`） | 台词语言，如 `English`；留空保持剧本原文的语言 |
| `--requirement`（`requirement`） | 给分镜阶段的额外要求 |
| `--output-dir`（`output_dir`） | 批次目录的上级目录，默认 `generation/` 下的 `.working_dir/batch_runs` |
| `--batch-dir DIR` | 直接用 `DIR` 作批次目录 |
| `--parallel N`（`parallel`） | 并行任务数，默认 1 |
| `--stop-after-stage`（`stop_after_stage`） | 在 `llm_text`、`characters`、`frames` 或 `videos` 之后停下 |
| `--export`（`export`） | 把每个运行的 `final_report.json` 连同媒体上传到对象存储；与 `dramachain-agent export` 无关 |
| `--no-report` | 不写 `final_report.json` |
| `--resume BATCH_DIR` | 修复已有批次 |
| `--keep-shared`（`keep_shared`） | 仅 `shared`：保留 `_shared__*` 目录 |

命令行参数优先于配置键。`batch` 用 `--batch-config` 读配置，且不能与 `--llm` / `--image` / `--video` 同时使用；`shared` 用 `--config` 读配置，组件参数会覆盖配置里的值。范式、AutoJudger、候选数和时长相关的设置只能写在配置文件里，全部配置键见 [docs/shared_batch.md](docs/shared_batch.md#keys)。除 `keep_shared` 外，两个命令认同一套配置键，包括 `selection_mode: random`、`max_shot_duration_override`、`max_reference_images_override` 和 `reuse_source_dir` / `reuse_stage`。

命令行里的相对路径先按当前目录解析，找不到再按 `generation/` 解析；两处都不存在的路径（比如新的 `--output-dir`）按当前目录创建。随后命令切换到 `generation/`，所以配置文件里的相对路径以及默认的 `output_dir` 都按 `generation/` 解析。只写文件名的组件到 `configs/components/<类型>/` 下查找。

批次跑完退出码即为 0，即使其中有任务失败；各任务的状态记在批次目录的 `batch_summary.json` 里。参数错误（包括配置文件、剧本集或 `--resume` 目录不存在）退出码为 2，组件 YAML 不存在为 1。

### 续跑

```bash
dramachain-agent shared --resume .working_dir/batch_runs/demo_shared_1a2b3c4d
dramachain-agent batch --resume .working_dir/batch_runs/demo_batch_1a2b3c4d --parallel 4
```

`--resume` 重跑没完成的任务，保留已经成功的帧图和视频；`shared` 还会重跑失败的共享阶段、重建缺失的分支。续跑时只读 `--parallel`、`--stop-after-stage`、`--export` 和 `--no-report`，其余设置都来自批次目录。要继续一个有意停在中途的批次，就用更靠后的 `--stop-after-stage` 续跑，或者不带这个参数一直跑到成片。

## 基准剧本

[`benchmark_scripts/`](benchmark_scripts/) 收录构建 DramaChain Bench 所用的 20 个原始剧本，每部剧一个 `.docx`。每个文档都是完整的 10 集剧本，包括故事简介、人物小传、场景设计和分集剧本；基准只用了每部剧的第 1–3 集。

| 剧本 | 风格 | 台词语言 |
|---|---|---|
| `The_Bellboy_Owns_This_Hotel` | 真人 | 英文 |
| `The_Billionaire_s_Two-Year_Wife` | 真人 | 英文 |
| `The_Janitor_s_Billion-Dollar_Revenge` | 漫剧 | 英文 |
| `The_Vampire_Lord_s_Forbidden_Blood` | 漫剧 | 英文 |
| `不稀罕` | 漫剧 | 中文 |
| `偏偏暖你` | 真人 | 中文 |
| `偏要抢卿` | 漫剧 | 中文 |
| `冻土堡垒` | 漫剧 | 中文 |
| `归刃` | 漫剧 | 中文 |
| `散财令` | 真人 | 中文 |
| `明朝火锅记` | 漫剧 | 中文 |
| `替月` | 漫剧 | 中文 |
| `沉冤录` | 真人 | 中文 |
| `白垩开荒` | 漫剧 | 中文 |
| `翻山` | 真人 | 中文 |
| `赘婿无锋` | 真人 | 中文 |
| `躺赢娘娘` | 真人 | 中文 |
| `那年蝉鸣` | 真人 | 中文 |
| `重来不渡` | 真人 | 中文 |
| `麦囤满仓` | 漫剧 | 中文 |

用它们生成题目：

1. 在 Web 工作台的短剧页面上传文档，集数填 3，并按上表标注该剧的风格和台词语言。LLM 会把剧本拆成分集，逐集写入剧本库（`.working_dir/custom_scripts.json`）。
2. 为导入的剧发起短剧批量任务。风格标签决定风格预设（`live_action` 或 `manju`），语言标签决定台词语言（`中文` 或 `English`）。
3. 用命令行批量时，把剧本库传给 `--script-dataset`，`style` 与 `requirement` 取自 `configs/styles/` 里对应的预设，`language` 设为 `中文` 或 `English`。

分集由 LLM 完成，拆出的分集剧本可能与构建基准时所用的略有差异。

## Web 工作台

```bash
cd generation
uv sync --extra web                     # 或：pip install -e ".[web]"
dramachain-agent web                    # http://127.0.0.1:8502
dramachain-agent web --host 0.0.0.0 --port 9000   # 需要设置密码，见下文
```

同一条流水线的浏览器界面：提交单次运行和批次，查看进度与日志，审看并挑选候选（可以在每个阶段后暂停），修改 prompt 与参考图后重新生成，随时用 judger 给运行打分，把多集拼成一个视频，以及把长剧本拆成若干集按系列生成。

默认只监听 `127.0.0.1:8502`。设置 `DRAMACHAIN_AGENT_WEB_PASSWORD` 后启用单密码登录（会话有效 12 小时），不设则没有登录。只响应主机名为 `localhost`、`127.0.0.1`、`::1` 的请求；`DRAMACHAIN_AGENT_ALLOWED_HOSTS`（逗号分隔）追加允许的主机名，设为 `*` 时不检查。匹配时不区分大小写、忽略端口；`*.example.com` 匹配 `example.com` 的子域名（不含 `example.com` 本身）；IPv6 地址可带或不带方括号。`--host` 为非回环地址而未设置 `DRAMACHAIN_AGENT_WEB_PASSWORD` 时，`web` 拒绝启动。任务存放在 `DRAMACHAIN_AGENT_WORK_DIR`（默认 `generation/.working_dir`）下；界面里提交的批次通过 `shared` 或 `batch` 执行。

> **安全提示。** 即使只监听本机，同一浏览器里打开的其它网页也可能访问本机服务，建议始终设置密码；对外提供时须设置密码并配置 `DRAMACHAIN_AGENT_ALLOWED_HOSTS`。

和批量命令一样，`dramachain-agent web` 启动时会切换到 `generation/`（或 `$DRAMACHAIN_AGENT_HOME`），任务配置里的相对路径按它解析。需要用其他方式部署 ASGI 应用时，可以用应用工厂 `dramachain_agent.web:create_app`：它构建的是同一个应用（含密码登录与主机名检查），但不会切换目录，所以要在 `generation/` 下启动：

```bash
cd generation
uvicorn --factory dramachain_agent.web:create_app --host 127.0.0.1 --port 8502
```

## AutoJudger

AutoJudger 在流水线运行过程中用视觉语言模型（VLM）给候选肖像、关键帧和视频打分。`auto_fixed` 保留得分最高的候选；`auto_adaptive` 还会重新生成低于阈值的条目。它是生成过程中的质检，不是基准评测器：基准分数由 [`../evaluation/`](../evaluation/) 给出。

```yaml
selection_mode: auto_fixed       # manual（默认）| random | auto_fixed | auto_adaptive
judger: gemini_3_flash.yaml      # configs/components/judger/ 下的文件、路径或内联映射
character_candidate_count: 3     # auto_fixed 至少要有两个候选才能比较
frame_candidate_count: 3
video_candidate_count: 2
```

产出基准题目时保持 `selection_mode: manual`，即保留每个模型的第一个输出。各模式、打分标准、自适应循环和失败处理见 [docs/auto_judger.md](docs/auto_judger.md)；候选如何成为正式文件见 [docs/selection.md](docs/selection.md)。

## 对象存储

默认（`storage.backend: none`）所有媒体以 base64 内联发给模型接口，报告只留在本地。配置 S3 兼容的存储桶后，参考图和 AutoJudger 的媒体以 URL 传递，`--export` 把每个运行的 `final_report.json` 连同媒体上传，Web 工作台也会上传剧本参考图。安装 `s3` extra，然后在 `configs/global.yaml` 或环境变量里配置存储桶。非空的环境变量优先于 `global.yaml`；`S3_KEY_PREFIX` 只要设置了就优先，即使值为空（`.env.example` 里它是注释掉的，所以默认用 `global.yaml` 的 `key_prefix`，即 `dramachain-agent/`）。

| `configs/global.yaml` | 环境变量 | 含义 |
|---|---|---|
| `storage.backend` | `DRAMACHAIN_AGENT_STORAGE_BACKEND` | `none` 或 `s3` |
| `storage.s3.bucket` | `S3_BUCKET` | 存储桶名 |
| `storage.s3.region` | `S3_REGION` | 区域 |
| `storage.s3.endpoint_url` | `S3_ENDPOINT_URL` | 非 AWS 服务的接入地址；AWS S3 留空 |
| `storage.s3.public_url_base` | `S3_PUBLIC_URL_BASE` | 上传对象的公网 URL 前缀 |
| `storage.s3.key_prefix` | `S3_KEY_PREFIX` | 所有对象键的前缀 |
| `storage.upload_dirs.*` | — | 各用途的对象键前缀（参考图、judger 媒体、报告、剧本参考图） |

只有后端为 `s3`、且 `bucket` 与 `public_url_base` 都已设置时才启用存储；否则打印警告，媒体继续内联。凭证来自标准 AWS 凭证链。

## 导出评测样本

```bash
dramachain-agent export --runs .working_dir/batch_runs/demo_shared_1a2b3c4d --out outputs/samples.jsonl
```

`--runs` 接受批次目录、运行目录或包含它们的上层目录，`_shared__*` 目录会被跳过。不给 `--stage` 时，每个批次导出第一个可变组件所在的环节：LLM → `storyboard`，图像模型 → `image`，视频模型 → `video` 与 `episode`；被评模型就是该环节的组件。失败或缺失的镜头直接跳过，不会用别的文件顶替。退出码：0 表示已写出样本，1 表示没有可导出的样本，2 表示参数或路径错误。样本类型、范式标签和全部跳过原因见 [docs/export.md](docs/export.md)（英文）。

## 输出目录

`batch` 与 `shared` 默认写到 `generation/.working_dir/batch_runs/<task_name>_<8 位十六进制>/`：

```text
<task_name>_<8 位十六进制>/
├── _batch_meta.json                     批次参数；shared --resume 与导出都会读
├── batch_summary.json                   每个任务一条：状态、错误、耗时、跑到的阶段
├── _shared__<script_id>/                共享阶段（仅 shared；不设 keep_shared 时会删除）
└── <llm>-<image>-<video>__<script_id>/  每个组合、每个剧本一个运行目录
    ├── characters.json  storyboard.json  camera_tree.json  ...
    ├── character_portraits/<idx>_<name>/front.png  side.png  back.png
    ├── shots/<i>/  shot_description.json  first_frame.png  video.mp4  候选 ...
    ├── final_video.mp4  final_video_report.json  final_report.json
    └── run.log  api_call.log  _metrics.json  .pipeline_run_state.json
```

全部文件见 [docs/run_layout.md](docs/run_layout.md)；哪个候选会成为 `video.mp4` 等正式文件见 [docs/selection.md](docs/selection.md)。`dramachain_agent/tools/view_report.html` 可以在浏览器里查看 `final_report.json`。

## 测试

```bash
cd generation
uv sync --extra web --extra s3          # 同时装上 dev 依赖组（pytest）
uv run pytest
# 或者用 pip
pip install -e ".[web,s3]" pytest pytest-asyncio
pytest
```

测试全部离线，所有 HTTP 与 SDK 调用都是模拟的。没装 `web` extra 时，依赖它的测试会跳过。同一环境里装了评测包（`../evaluation`）时，`tests/test_export_contract.py` 还会拿评测侧的读取逻辑核对导出的样本。

## 文档索引

以下文档为英文。

| 文档 | 内容 |
|---|---|
| [docs/shared_batch.md](docs/shared_batch.md) | 共享阶段批量：分叉规则、复制的产物、配置键、续跑、如何选择分叉环节 |
| [docs/run_layout.md](docs/run_layout.md) | 运行目录里的每个文件，按阶段与范式列出 |
| [docs/auto_judger.md](docs/auto_judger.md) | AutoJudger：模式、judger YAML、自适应循环、失败处理 |
| [docs/selection.md](docs/selection.md) | `selection.json`、`frame_selection.json`、`character_portrait_selection.json` |
| [docs/export.md](docs/export.md) | `dramachain-agent export`：样本类型、范式、字段、跳过原因 |

## 致谢

DramaChain Agent 基于 [HKUDS/ViMax](https://github.com/HKUDS/ViMax) 改造。

## 引用

见[仓库总览](../README_zh.md#引用)。

## 许可证

MIT，见 [LICENSE](LICENSE)。仓库其余部分采用 Apache-2.0（[../LICENSE](../LICENSE)）。

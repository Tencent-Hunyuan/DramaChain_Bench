# DramaChain Bench

DramaChain Bench 是面向 AI 短剧生成的端到端基准；本仓库包含产出候选题目的生产流水线，以及给候选打分的评测框架。

[论文](https://arxiv.org/abs/2609.00646) · [项目主页](https://dramachain-bench.github.io) · [English](README.md)

## 仓库内容

- **[`generation/`](generation/README_zh.md)：DramaChain Agent**，即论文中的生产流水线。它把剧本依次做成角色、分镜、关键帧、分镜视频和剪好的成片，LLM、图像、视频模型都可以替换。用于基准时，它用「共享阶段分叉」每次为一个生产环节产出候选：被评环节之前的上游阶段只跑一次并共享，只在被评环节按模型分叉，同一题目的各个候选因此拿到完全相同的输入。`dramachain-agent export` 再把得到的运行目录转成评测样本。
- **[`evaluation/`](evaluation/README_zh.md)：评测框架**（包名 `dramachain`）。它在同一套维度体系（5 条评测轴、6 个粒度）上给分镜、关键帧、分镜视频和成片打分。打分由 **DramaChain Agentic Judge** 完成：判官模型对照 rubric、结合感知与分析工具给出的证据逐维打分。另有离线的 mock 模式，不调用任何模型，用来检查环境是否配好。

- **[`generation/benchmark_scripts/`](generation/README_zh.md#基准剧本)：20 个基准剧本**，即构建 DramaChain Bench 所用的原始剧本（每部剧一个 `.docx`，各 10 集；基准只用第 1–3 集）。

不包含：论文中介绍的人工标注系统，以及基准的生成题目、标注和分数。除基准剧本外，示例都是合成的：`generation/examples/` 里的三个剧本，以及 `evaluation/examples/` 里的九条样本。

## 端到端流程

```text
┌──────────────────────────┐
│ script_dataset.json      │  剧本集
└────────────┬─────────────┘
             │  dramachain-agent shared    上游阶段每个剧本只跑一次，
             ▼                             被比较的环节按模型分叉
┌──────────────────────────┐
│ <batch_dir>/<run_dir>/   │  每个模型组合、每个剧本一个运行目录
└────────────┬─────────────┘
             │  dramachain-agent export    写出被比较环节的样本
             ▼
┌──────────────────────────┐
│ outputs/samples.jsonl    │  评测样本
└────────────┬─────────────┘
             │  python -m dramachain run   agentic 判官或 mock
             ▼
┌──────────────────────────┐
│ outputs/eval/            │  分数：逐样本评审结果与按模型汇总
└──────────────────────────┘
```

## 快速开始

需要 Python 3.12（生成部分支持 3.12 与 3.13，评测部分支持 3.10 及以上）、`PATH` 上的 FFmpeg，以及所用模型的 API key。

**1. 安装两个包。** 两个包可以装在同一个环境里：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ./generation      # DramaChain Agent
pip install -e ./evaluation      # 评测框架；取证工具加 [perception]
```

Web 工作台和 S3 对象存储需要生成部分的 extra：在 `generation/` 下运行 `uv sync --extra web --extra s3` 或 `pip install -e ".[web,s3]"`。生成部分请保持 editable 安装（`-e`，或在 `generation/` 下 `uv sync`）：它从代码旁边的 `generation/` 目录读取 `configs/` 与 `examples/`。若用普通（wheel）方式安装，需要把环境变量 `DRAMACHAIN_AGENT_HOME` 指向仓库里的 `generation/` 目录，否则 `batch`、`shared`、`web` 会打印一行报错并以退出码 2 退出。也可以给每个包单独建环境；`generation/` 自带 `uv.lock`，可以用 `uv sync`。各包的 README 里有详细的安装选项。

**2. 设置 API key。**

```bash
cp generation/.env.example generation/.env    # 生成用模型的 key
cp evaluation/.env.example evaluation/.env    # 判官模型的 key
```

`dramachain-agent` 在任何目录下都读 `generation/.env`；`python -m dramachain` 读当前目录的 `.env`，所以要在 `evaluation/` 下运行。

**3. 生成候选**，用示例的共享阶段批次：

```bash
cd generation
dramachain-agent shared --config examples/shared_batch.yaml
```

它用固定的 LLM（`gpt_5_5`）和图像模型（`nano_banana_2`）以标准首尾帧范式处理合成剧本 `sample_001`，在视频环节分叉，每个视频模型（`veo_3_1` 与 `seedance_2_5`）一个分支。需要 `OPENAI_API_KEY`、`GEMINI_API_KEY` 和 `ARK_API_KEY`（见[组件一览](generation/README_zh.md#自带组件)）。批次目录会在启动时打印出来，默认在 `generation/.working_dir/batch_runs/<task_name>_<8 位十六进制>/`。

**4. 导出评测样本**（换成你的批次目录名）：

```bash
dramachain-agent export --runs .working_dir/batch_runs/demo_shared_1a2b3c4d --out outputs/samples.jsonl
```

这个批次里变化的组件是视频模型，所以导出为每个视频模型写出单镜视频、整集分镜视频和成片样本，写到 `generation/outputs/samples.jsonl`。

**5. 评测**，先离线走通，再换真实判官：

```bash
cd ../evaluation
python -m dramachain run --input ../generation/outputs/samples.jsonl --mode mock --out outputs/eval_mock
python -m dramachain run --input ../generation/outputs/samples.jsonl --mode agentic --out outputs/eval
```

mock 模式读入全部样本、给出确定的分数，不调用任何模型，用来检查环境。agentic 模式使用各阶段的默认判官（视频与成片样本是 `gemini-3.1-pro-preview`，因此需要 `GEMINI_API_KEY`）；`--model` 可以换用其他判官，`python -m dramachain models` 显示哪些 key 已设置。评图片和视频时，agentic 判官还会跑取证工具，需要 `perception` extra 和模型权重（见 [evaluation/README_zh.md](evaluation/README_zh.md#安装)）。结果写在 `evaluation/` 下的 `outputs/eval/<drama_id>/subtasks/<stage>__<shot_scope>__<model>/`，逐样本评审在 `result.jsonl`，平均分在 `summary.json`；`outputs/eval/index.json` 是整次运行的汇总。

没有 API key 也可以先试评测部分：在 `evaluation/` 下对合成样本运行 `python -m dramachain run --input examples/samples.jsonl --mode mock --out outputs/mock`。

## 仓库结构

```text
.
├── README.md  README_zh.md
├── LICENSE                  Apache-2.0，覆盖 generation/ 以外的全部内容
├── generation/              DramaChain Agent（MIT）
│   ├── README.md  README_zh.md  LICENSE
│   ├── pyproject.toml  uv.lock  .env.example
│   ├── configs/             global.yaml、styles/、components/{llm,image,video,judger}/、时长档位
│   ├── examples/            script_dataset.json（3 个合成剧本）、batch.yaml、shared_batch.yaml
│   ├── benchmark_scripts/   20 个基准剧本（.docx）
│   ├── docs/                共享阶段批量、运行目录结构、AutoJudger、选片文件、导出
│   ├── dramachain_agent/    包：命令行、流水线、智能体、生成模型客户端、web/、export/
│   └── tests/
└── evaluation/              评测框架（Apache-2.0）
    ├── README.md  README_zh.md  LICENSE
    ├── pyproject.toml  requirements.txt  requirements-perception.txt  .env.example
    ├── dramachain/          包：命令行、维度体系、agent 与取证工具、判官、LLM 适配器
    ├── docs/                prompt_assembly.md
    ├── examples/            合成样本、演示媒体脚本
    └── tests/
```

## 致谢

生成部分基于 [HKUDS/ViMax](https://github.com/HKUDS/ViMax) 改造。

## 许可证

除 `generation/` 外，全部内容采用 Apache-2.0（[LICENSE](LICENSE)）；`generation/` 采用 MIT 许可证（[generation/LICENSE](generation/LICENSE)）。

评测取证工具用到的模型权重不在本仓库中，各自保留原许可证。许可受限的模型（YOLO、DINOv3）默认关闭，部分非商业或无许可证的模型未包含在内；详见[第三方模型与许可证](evaluation/README_zh.md#第三方模型与许可证)。

## 引用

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

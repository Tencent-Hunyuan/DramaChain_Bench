"""示例批量配置显式写明生成范式，且该范式与示例里列出的每个视频组件相容。

不写 composite_grid 块时流水线按宫格（grid2v）处理，每个镜头至少送 4 张分格参考图，参考图上限不足的
视频组件（veo_3_1 为 3）会在视频阶段失败。范式与参考图上限都取 Script2VideoPipeline.init_from_config
的实际解析结果（用占位密钥构造流水线，不调用任何 API）。
"""
import os
import re

import pytest
import yaml

from dramachain_agent.batch import assemble_config, save_config
from dramachain_agent.paths import EXAMPLES_DIR
from dramachain_agent.tools import VideoGeneratorVeoGoogleAPI

EXAMPLES = ("batch.yaml", "shared_batch.yaml")
PARADIGM_KEYS = ("composite_grid", "multiref", "smartref", "ff_lf_mode")
API_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY",
            "ARK_API_KEY", "MOONSHOT_API_KEY", "ZHIPUAI_API_KEY", "MINIMAX_API_KEY")
# 各范式一次视频调用（refimg2v）至少要送的参考图张数：
#   grid2v      CompositeGridGenerator 在 cap < 9 时强制 2×2，每格一张参考图 → 4
#   keyframe2v  StoryboardArtist 把关键帧数限制在 2 到 min(9, cap) → 2
#   multiref / smartref  参考图集合超过 cap 时由 LLM 选出 cap 张 → 1
#   标准流程 / ff_lf_mode 走 ff2v / flf2v，不占参考图名额；只有 flf2v→refimg2v 降级时送首尾两帧 → 2
MIN_REFERENCE_IMAGES = {"grid2v": 4, "keyframe2v": 2, "multiref": 1, "smartref": 1}


def _load(example):
    with open(EXAMPLES_DIR / example, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _listed_videos(example):
    """video: 段列出的组件，含注释掉的备选项。"""
    names, inside = [], False
    with open(EXAMPLES_DIR / example, encoding="utf-8") as f:
        for line in f:
            if re.match(r"^video\s*:", line):
                inside = True
            elif inside:
                m = re.match(r"^\s*#?\s*-\s*([\w.\-]+\.ya?ml)\s*$", line)
                if m:
                    names.append(m.group(1))
                elif line.strip() and not line.lstrip().startswith("#"):
                    break
    return names


def _first(value):
    return value[0] if isinstance(value, list) else value


def _paradigm(pipeline):
    if pipeline._smartref_enabled:
        return "smartref"
    if pipeline._multiref_enabled:
        return "multiref"
    if pipeline._composite_grid_enabled:
        return pipeline._multi_panel_strategy
    return "ff_lf_mode" if pipeline._ff_lf_mode_enabled else "standard"


def _fits(pipeline):
    need = MIN_REFERENCE_IMAGES.get(_paradigm(pipeline))
    if need is None and pipeline._flf2v_refimg2v_fallback:
        need = 2
    cap = pipeline._max_reference_images
    return need is None or cap is None or cap >= need


@pytest.fixture
def build_pipeline(tmp_path, monkeypatch):
    for key in API_KEYS:
        monkeypatch.setenv(key, "placeholder")
    from dramachain_agent.pipelines.script2video_pipeline import Script2VideoPipeline

    def build(example_cfg, video):
        # 与 batch / shared 一致：配置文件里的范式块原样写进每个运行的配置
        cfg = assemble_config(_first(example_cfg["llm"]), _first(example_cfg["image"]), video)
        for key in PARADIGM_KEYS:
            if isinstance(example_cfg.get(key), dict):
                cfg[key] = dict(example_cfg[key])
        name = f"run_{len(os.listdir(tmp_path))}"
        cfg["working_dir"] = str(tmp_path / name)
        path = str(tmp_path / f"{name}.yaml")
        save_config(cfg, path)
        return Script2VideoPipeline.init_from_config(config_path=path)

    return build


@pytest.mark.parametrize("example", EXAMPLES)
def test_example_states_every_paradigm_switch(example):
    cfg = _load(example)
    for key in PARADIGM_KEYS:
        assert isinstance(cfg.get(key), dict) and isinstance(cfg[key].get("enabled"), bool), key


@pytest.mark.parametrize("example", EXAMPLES)
def test_example_paradigm_fits_every_listed_video_component(example, build_pipeline):
    cfg = _load(example)
    videos = _listed_videos(example)
    active = cfg["video"] if isinstance(cfg["video"], list) else [cfg["video"]]
    assert set(active) <= set(videos)
    assert {"veo_3_1.yaml", "seedance_2_5.yaml", "wan_3_0.yaml", "minimax_h3.yaml"} <= set(videos)
    for video in videos:
        pipeline = build_pipeline(cfg, video)
        assert _fits(pipeline), (video, _paradigm(pipeline), pipeline._max_reference_images)


def test_without_paradigm_blocks_veo_gets_grid2v_it_cannot_take(build_pipeline):
    cfg = {k: v for k, v in _load("batch.yaml").items() if k not in PARADIGM_KEYS}
    pipeline = build_pipeline(cfg, "veo_3_1.yaml")
    assert _paradigm(pipeline) == "grid2v"
    assert pipeline._max_reference_images == VideoGeneratorVeoGoogleAPI.MAX_REFERENCE_IMAGES == 3
    assert not _fits(pipeline)

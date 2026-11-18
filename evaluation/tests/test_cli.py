import os
import tempfile

import pytest

from dramachain import cli, pipeline
from dramachain.contract import Sample
from dramachain.judges import agentic
from dramachain.judges.base import JudgeRequest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples", "samples.jsonl")
KEYS = ["GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ARK_API_KEY"]
_ORIG_TMP_ENV = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}     # 收集时的原始值


def test_mock_run(tmp_path, capsys):
    assert cli.main(["run", "--input", EXAMPLES, "--mode", "mock", "--out", str(tmp_path)]) == 0
    assert "mode=mock" in capsys.readouterr().out


def test_agentic_run_without_keys_exits_2(tmp_path, monkeypatch, capsys):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "missing.env"))
    assert cli.main(["run", "--input", EXAMPLES, "--out", str(tmp_path), "--stage", "video"]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_prompt_command_prints_rubric(capsys):
    assert cli.main(["prompt", "--stage", "image", "--dim", "I-A1"]) == 0
    assert "I-A1" in capsys.readouterr().out


def test_models_command_lists_presets(capsys):
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    for m in ("gemini-3.1-pro-preview", "gpt-5.6-sol", "claude-fable-5", "doubao-seed-2.1-pro"):
        assert m in out


def test_schema_and_dims(capsys):
    assert cli.main(["schema", "--stage", "video"]) == 0
    assert cli.main(["dims", "--sample", '{"stage":"video","paradigm":"fflf2v","shot_scope":"single"}']) == 0


def test_unknown_mode_is_rejected():
    with pytest.raises(SystemExit):
        cli.main(["run", "--input", EXAMPLES, "--mode", "vlm"])


def test_missing_key_message_names_model_and_env(tmp_path, monkeypatch, capsys):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("DRAMACHAIN_MODELS_FILE", raising=False)
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "missing.env"))
    assert cli.main(["run", "--input", EXAMPLES, "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    for m, env in (("gpt-5.6-sol", "OPENAI_API_KEY"), ("doubao-seed-2.1-pro", "ARK_API_KEY"),
                   ("gemini-3.1-pro-preview", "GEMINI_API_KEY")):
        assert f"missing credentials for {m}: set {env}" in err
    assert not (tmp_path / "out").exists()


def test_agentic_run_unknown_model_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DRAMACHAIN_MODELS_FILE", raising=False)
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "missing.env"))
    assert cli.main(["run", "--input", EXAMPLES, "--out", str(tmp_path), "--stage", "video",
                     "--model", "no-such-model"]) == 2
    err = capsys.readouterr().err
    assert "unknown model: no-such-model" in err and "gemini-3.1-pro-preview" in err


def test_bad_models_file_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DRAMACHAIN_MODELS_FILE", str(tmp_path / "missing.json"))
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "missing.env"))
    assert cli.main(["run", "--input", EXAMPLES, "--out", str(tmp_path), "--stage", "video"]) == 2
    assert "DRAMACHAIN_MODELS_FILE: cannot read" in capsys.readouterr().err
    assert cli.main(["models"]) == 2
    assert "DRAMACHAIN_MODELS_FILE: cannot read" in capsys.readouterr().err


def test_agentic_run_with_key_uses_stage_default_model(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DRAMACHAIN_MODELS_FILE", raising=False)
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("GEMINI_API_KEY", "k-test")
    seen = []

    async def fake_review(s, judge, **kw):
        seen.append(kw["model_marker"])
        return {"prompt_id": s.prompt_id, "stage": s.stage, "paradigm": s.paradigm, "shot_scope": s.shot_scope,
                "video_model": s.video_model, "drama_id": s.drama_id,
                "review": {"execution_failed": False, "verdict": {"dims": {}, "overall": {"score": 4}},
                           "usage_main_agent": {}, "usage_subagents": {}}}

    monkeypatch.setattr(pipeline, "review_sample", fake_review)
    assert cli.main(["run", "--input", EXAMPLES, "--out", str(tmp_path), "--stage", "video"]) == 0
    out = capsys.readouterr().out
    assert "done: 3 samples, mode=agentic" in out and "[video__single__model_a] n=2 failed=0 avg=4.0" in out
    assert seen == ["gemini-3.1-pro-preview"] * 3


def test_dims_and_prompt_accept_sample_without_prompt_id(capsys):
    assert cli.main(["dims", "--sample", '{"stage": "image", "shot_scope": "single"}']) == 0
    assert "sample=cli_sample" in capsys.readouterr().out
    assert cli.main(["prompt", "--stage", "video", "--dim", "V-A1",
                     "--sample", '{"shot_scope": "single", "prompt": "雨夜老街"}']) == 0
    out = capsys.readouterr().out
    assert "V-A1" in out and "雨夜老街" in out


def test_prompt_rejects_unknown_dim_and_stage_mismatch(capsys):
    assert cli.main(["prompt", "--stage", "image", "--dim", "V-A1"]) == 2
    assert "V-A1" in capsys.readouterr().err
    assert cli.main(["prompt", "--stage", "image", "--dim", "I-A1", "--sample", '{"stage": "video"}']) == 2


def test_concurrency_must_be_positive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--input", EXAMPLES, "--concurrency", "0"])


def test_env_file_is_loaded_before_tmpdir_setup(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    env = tmp_path / "test.env"
    env.write_text(f"DRAMACHAIN_TMPDIR={scratch}\n", encoding="utf-8")
    for k in ("DRAMACHAIN_TMPDIR", "TMPDIR", "TEMP", "TMP"):
        # 先 setenv 让 monkeypatch 记下原值（含「原本不存在」），teardown 才会把 CLI 写进去的值撤掉
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(env))
    assert cli.main(["schema"]) == 0
    assert tempfile.gettempdir() == str(scratch) and os.environ["TMPDIR"] == str(scratch)


def test_tmpdir_variables_are_restored_after_the_env_file_test():
    # 紧跟上一个测试：它让 CLI 改写的临时目录变量必须恢复原状，原本不存在的要删掉
    assert {k: os.environ.get(k) for k in _ORIG_TMP_ENV} == _ORIG_TMP_ENV


def test_suite_never_reads_a_real_env_file():
    assert not os.path.exists(os.environ["DRAMACHAIN_ENV_FILE"]) and "DRAMACHAIN_TMPDIR" not in os.environ


def test_run_loads_samples_once(tmp_path, monkeypatch, capsys):
    calls = []
    real = pipeline.load_samples

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(pipeline, "load_samples", counting)
    monkeypatch.setattr(cli, "load_samples", counting)
    assert cli.main(["run", "--input", EXAMPLES, "--mode", "mock", "--out", str(tmp_path)]) == 0
    assert calls == [EXAMPLES]


def test_prompt_preview_uses_the_agentic_text_only_media_kind(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "k-test")
    s = Sample(prompt_id="p", stage="storyboard", prompt="x")
    _, kind, _ = agentic.AgenticJudge("gemini-3.1-pro-preview")._build_media(
        JudgeRequest(sample=s, dim={"k": "S-A1"}, evidence={}, media=None), {})
    assert kind == agentic.NO_MEDIA_KIND
    assert cli.main(["prompt", "--stage", "storyboard", "--dim", "S-A1"]) == 0
    assert f"【随附媒体】{kind}（即被评测内容" in capsys.readouterr().out

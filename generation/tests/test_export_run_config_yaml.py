"""导出读运行配置用 yaml.safe_load；读不了或不是映射时按没有配置处理。"""
from dramachain_agent.export import layout
from dramachain_agent.export.layout import load_run_config, read_simple_yaml


def test_run_config_is_parsed_as_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "chat_model:\n  init_args:\n    model: gpt-5.5\n"
        "notes: |\n  line one\n  line two\n"
        "supported_durations:\n- 4\n- 6\n"
        "long: \"first\n  second\"\n"
        "smartref: {enabled: off}\n", encoding="utf-8")
    cfg = read_simple_yaml(str(p))
    assert cfg["chat_model"]["init_args"]["model"] == "gpt-5.5"
    assert cfg["notes"] == "line one\nline two\n" and cfg["supported_durations"] == [4, 6]
    assert cfg["long"] == "first second" and cfg["smartref"] == {"enabled": False}


def test_unreadable_or_invalid_config_counts_as_missing(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cfg = run / ".temp_config.yaml"
    for content in (b"chat_model: [1, 2\n", b"- a\n- b\n", b"\xff\xfe not utf-8: \xc3\x28\n", b"", b"plain text\n"):
        cfg.write_bytes(content)
        assert load_run_config(str(run)) is None, content
    assert read_simple_yaml(str(tmp_path / "missing.yaml")) is None
    assert read_simple_yaml(str(tmp_path)) is None


def test_module_docstring_describes_batches_without_meta():
    assert "旧版本或手工拼的批次可能没有" in layout.__doc__ and "全笛卡尔积批量不写" not in layout.__doc__

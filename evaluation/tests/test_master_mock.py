import asyncio
import json
import os

import dramachain.agents.tools as tools
from dramachain.agents.master import review_sample
from dramachain.agents.tools import media
from dramachain.contract import Sample
from dramachain.judges import get_judge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _samples():
    with open(os.path.join(ROOT, "examples", "samples.jsonl"), encoding="utf-8") as f:
        return [Sample.from_dict(json.loads(line)) for line in f if line.strip()]


def _review_all(**kw):
    judge = get_judge("mock")
    return [(s, asyncio.run(review_sample(s, judge, **kw))) for s in _samples()]


def test_mock_review_without_tools_covers_every_example():
    for s, out in _review_all(use_tools=False):
        assert "arch" not in out
        rv = out["review"]
        assert not rv["execution_failed"], (s.prompt_id, rv.get("error"))
        assert rv["verdict"]["overall"]["score"] is not None
        calls = [c for g in rv["verdict"]["dims"].values() for d in g["L2"].values()
                 for c in (d.get("api_calls") or []) if c.get("type") == "tool"]
        assert calls == []


def test_no_tools_mode_skips_media_prep(monkeypatch):
    touched = []

    def forbidden(name):
        def _raise(*args, **kwargs):
            touched.append(name)
            raise AssertionError(f"{name} must not run when use_tools=False")
        return _raise

    # master 在 review() 里从 dramachain.agents.tools 按名导入；media 模块里的原函数也一并换掉
    for mod, name in ((tools, "prepare_sample_media"), (media, "prepare_sample_media"),
                      (tools, "base_video_context"), (tools, "warmup_perception")):
        monkeypatch.setattr(mod, name, forbidden(name))
    for s, out in _review_all(use_tools=False):
        rv = out["review"]
        assert not rv["execution_failed"], (s.prompt_id, rv.get("error"))
        assert rv["verdict"]["overall"]["score"] is not None
    assert touched == []

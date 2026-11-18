"""请求体里指向文件的字段（组件 / Judger 文件名、任务 id、子任务名、资产源 id、继承清单路径）越界时
返回 400/404，且不创建任务、不启动子进程、不读写目标之外的文件。不调用任何模型 API。"""
import importlib
import json
import os
import shutil
import subprocess
import types
import uuid

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TRAVERSAL_JUDGERS = ("../llm/gpt_5_5.yaml", "/etc/passwd", "..", "a/../gpt_5_5.yaml")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", "")
    import dramachain_agent.web.auth
    importlib.reload(dramachain_agent.web.auth)
    from dramachain_agent.web import create_app
    return TestClient(create_app())


@pytest.fixture
def spawned(monkeypatch, client):
    """Replaces the batch subprocess launch; returns the list of launched commands."""
    from dramachain_agent.web.routes import tasks

    commands = []

    def fake_popen(cmd, stdout=None, **kwargs):
        commands.append(cmd)
        if stdout is not None:
            stdout.close()
        return types.SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(tasks, "subprocess", types.SimpleNamespace(Popen=fake_popen, STDOUT=subprocess.STDOUT))
    return commands


@pytest.fixture
def task(client):
    """A finished shared task with subtask sub1; a file next to the batch dir must never be touched."""
    from dramachain_agent.web import config as C
    from dramachain_agent.web.helpers import write_json

    tid = uuid.uuid4().hex[:8]
    parent = os.path.join(C.BATCH_RUNS_DIR, f"parent_{tid}")
    bd = os.path.join(parent, "batch")
    sub1 = os.path.join(bd, "sub1")
    os.makedirs(os.path.join(sub1, "shots", "0"))
    with open(os.path.join(sub1, ".temp_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"composite_grid": {"enabled": False}}, f)
    with open(os.path.join(parent, "precious.txt"), "w", encoding="utf-8") as f:
        f.write("keep me")
    meta = {"task_id": tid, "task_name": f"src_{tid}", "pipeline_type": "shared", "batch_dir": bd,
            "status": "done", "config": {}}
    write_json(os.path.join(C.WEB_TASKS_DIR, f"{tid}.json"), meta)
    yield types.SimpleNamespace(tid=tid, bd=bd, sub1=sub1, parent=parent, meta=meta)
    shutil.rmtree(parent, ignore_errors=True)
    for ext in (".json", ".log"):
        p = os.path.join(C.WEB_TASKS_DIR, tid + ext)
        if os.path.exists(p):
            os.remove(p)


def _snapshot():
    from dramachain_agent.web import config as C
    return {d: sorted(os.listdir(d)) for d in (C.CURRENT_DIR, C.WEB_TASKS_DIR, C.SHARE_COLLECTIONS_DIR,
                                               C.CONCAT_OUTPUT_DIR)}


def _submit_body(**extra):
    return {"task_name": f"body_paths_{uuid.uuid4().hex[:8]}", "pipeline_type": "regular",
            "llm": ["gpt_5_5.yaml"], "image": ["gpt_image_2.yaml"], "video": ["veo_3_1.yaml"],
            "script_ids": ["sample_001"], **extra}


# ───────────────────────── POST /api/tasks ─────────────────────────

@pytest.mark.parametrize("extra", [
    *({"selection_mode": "auto_fixed", "judger": j} for j in TRAVERSAL_JUDGERS),
    {"selection_mode": "auto_adaptive", "judger": "missing.yaml"},
    {"llm": ["../judger/gpt_5_5.yaml"]},
    {"image": ["/etc/passwd"]},
    {"video": ["veo_3_1.yaml", ".."]},
    {"video": ["nonexistent.yaml"]},
])
def test_submit_rejects_component_and_judger_paths(client, spawned, extra):
    before = _snapshot()
    r = client.post("/api/tasks", json=_submit_body(**extra))
    assert r.status_code == 400, r.text
    assert _snapshot() == before and spawned == []


def test_submit_still_loads_a_valid_judger(client, spawned):
    r = client.post("/api/tasks", json=_submit_body(selection_mode="auto_fixed", judger="gemini_3_flash.yaml"))
    assert r.status_code == 200, r.text
    cfg = yaml.safe_load(open(spawned[-1][-3], encoding="utf-8"))
    assert cfg["judger"]["init_args"]["model"] == "gemini-3-flash-preview" and cfg["llm"] == ["gpt_5_5.yaml"]


@pytest.mark.parametrize("reuse", [
    {"reuse_from_task": "../x", "reuse_from_subtask": "sub1"},
    {"reuse_from_task": "a/b", "reuse_from_subtask": "sub1"},
    {"reuse_from_subtask": ".."},
    {"reuse_from_subtask": "../../parent"},
    {"reuse_from_subtask": "/etc"},
])
def test_submit_reuse_source_stays_inside_the_source_task(client, spawned, task, reuse):
    body = _submit_body(**{"reuse_stage": "characters", "reuse_from_task": task.tid, **reuse})
    before = _snapshot()
    r = client.post("/api/tasks", json=body)
    assert r.status_code == 400, r.text
    assert _snapshot() == before and spawned == []
    assert os.path.exists(os.path.join(task.parent, "precious.txt"))


def test_submit_reuse_of_a_real_subtask_still_works(client, spawned, task):
    r = client.post("/api/tasks", json=_submit_body(reuse_stage="characters", reuse_from_task=task.tid,
                                                    reuse_from_subtask="sub1"))
    assert r.status_code == 200, r.text
    assert yaml.safe_load(open(spawned[-1][-3], encoding="utf-8"))["reuse_source_dir"] == task.sub1


@pytest.mark.parametrize("patch", [
    {"source_tasks": [{"task_id": "x::y", "working_dir": "/etc"}]},
    {"source_tasks": [{"task_id": "x::y", "working_dir": "../../../../etc"}]},
    {"characters": [{"source_name": "林夏", "rename_to": "../../x",
                     "portrait_source_task_id": "S", "static_features_source_task_id": "S"}]},
    {"key_elements": [{"source_task_id": "S", "source_name": "../Element_X"}]},
])
def test_submit_inherited_assets_paths_are_checked(client, spawned, task, patch):
    manifest = {"source_tasks": [{"task_id": "S", "working_dir": task.sub1}], **patch}
    before = _snapshot()
    r = client.post("/api/tasks", json=_submit_body(inherited_assets=manifest))
    assert r.status_code == 400, r.text
    assert _snapshot() == before and spawned == []


def test_submit_valid_inherited_assets_is_written(client, spawned, task):
    manifest = {"source_tasks": [{"task_id": "S", "working_dir": task.sub1}],
                "characters": [{"source_name": "林夏", "portrait_source_task_id": "S",
                                "static_features_source_task_id": "S"}]}
    r = client.post("/api/tasks", json=_submit_body(inherited_assets=manifest))
    assert r.status_code == 200, r.text
    batch_dir = spawned[-1][-1]
    written = json.load(open(os.path.join(batch_dir, "inherited_assets.json"), encoding="utf-8"))
    assert written["source_tasks"][0]["working_dir"] == task.sub1


# ───────────────────────── manual judge / concat / asset pool ─────────────────────────

def test_manual_judge_takes_plain_judger_names(client, task):
    url = f"/api/tasks/{task.tid}/subtasks/sub1/manual-judge"
    for name in TRAVERSAL_JUDGERS:
        assert client.post(url, json={"judger": name, "stages": ["frames"]}).status_code == 400, name
    assert client.post(url, json={"judger": "missing.yaml", "stages": ["frames"]}).status_code == 404
    assert not os.path.exists(os.path.join(task.sub1, "_manual_judge_runs"))


@pytest.mark.parametrize("item", [
    {"task_id": "../x", "subtask_name": "sub1"},
    {"task_id": "a/b", "subtask_name": "sub1"},
    {"subtask_name": ".."},
    {"subtask_name": "../../parent"},
    {"subtask_name": "/etc"},
])
def test_concat_items_stay_inside_their_task(client, task, item):
    before = _snapshot()
    r = client.post("/api/concat/run", json={"items": [{"task_id": task.tid, **item}]})
    assert r.status_code == 400, r.text
    assert _snapshot() == before


@pytest.mark.parametrize("cid", ["../x::sub1", "a/b::sub1", "{tid}::..", "{tid}::../../parent", "{tid}::/etc"])
def test_asset_pool_ids_are_checked(client, task, cid):
    cid = cid.format(tid=task.tid)
    assert client.post("/api/asset-pool/preview", json={"task_ids": [cid]}).status_code == 400
    r = client.post("/api/asset-pool/recommend", json={"source_task_ids": [cid], "current_episode_script": "x"})
    assert r.status_code == 400
    ok = client.post("/api/asset-pool/preview", json={"task_ids": [f"{task.tid}::sub1"]})
    assert ok.status_code == 200 and ok.json()["broken"] == []


# ───────────────────────── batch routes ─────────────────────────

@pytest.mark.parametrize("url, extra", [
    ("/api/tasks/batch-archive", {}),
    ("/api/tasks/batch-soft-delete", {}),
    ("/api/tasks/batch-assign-group", {"group_name": "g"}),
    ("/api/share-collections", {}),
])
@pytest.mark.parametrize("bad", ["../x", "a/b", "-x"])
def test_batch_routes_reject_bad_ids_without_partial_changes(client, task, url, extra, bad):
    from dramachain_agent.web import config as C

    before = _snapshot()
    r = client.post(url, json={"task_ids": [task.tid, bad], **extra})
    assert r.status_code == 400, r.text
    assert _snapshot() == before
    meta = json.load(open(os.path.join(C.WEB_TASKS_DIR, f"{task.tid}.json"), encoding="utf-8"))
    assert meta["status"] == "done" and "group_name" not in meta and os.path.isdir(task.bd)


def test_load_meta_rejects_non_ids():
    from dramachain_agent.web.helpers import load_meta

    for tid in ("../x", "a/b", "..", ""):
        with pytest.raises(HTTPException) as exc:
            load_meta(tid)
        assert exc.value.status_code == 400, tid


# ───────────────────────── series / subtasks ─────────────────────────

def _series_files():
    from dramachain_agent.web import series_runner
    return sorted(os.listdir(series_runner.SERIES_DIR)) if os.path.isdir(series_runner.SERIES_DIR) else []


@pytest.mark.parametrize("extra", [
    {"llm": ["../judger/gpt_5_5"]},
    {"video": ["/etc/passwd"]},
    {"selection_mode": "auto_fixed", "judger": "../llm/gpt_5_5.yaml"},
    {"reuse_from_series": "../x", "reuse_from_combo": "c", "reuse_stage": "frames"},
])
def test_series_requests_check_names(client, extra):
    before = _series_files()
    body = {"archive": "demo", "llm": ["gpt_5_5"], "image": ["gpt_image_2.yaml"], "video": ["veo_3_1.yaml"], **extra}
    assert client.post("/api/series", json=body).status_code == 400
    assert _series_files() == before
    r = client.post("/api/full-probes/abcd1234/augment", json={"llm": extra.get("llm", ["../x"])})
    assert r.status_code == 400


def test_add_subtask_component_names_are_checked(client, task):
    from dramachain_agent.web import config as C
    from dramachain_agent.web.helpers import write_json

    url = f"/api/tasks/{task.tid}/add-subtask"
    write_json(os.path.join(task.bd, "script_dataset.json"), [{"id": "s1", "script": "剧本"}])
    write_json(os.path.join(task.bd, "_batch_meta.json"), {
        "split_point": "llm", "scripts": [["s1", "剧本"]], "llm_list": ["gpt_5_5.yaml"],
        "image_list": ["gpt_image_2.yaml"], "video_list": ["veo_3_1.yaml"]})
    os.makedirs(os.path.join(task.bd, "_shared__s1"))
    for body in ({"video": "/etc/passwd"}, {"video": "veo_3_1.yaml", "image": "../llm/gpt_5_5.yaml"},
                 {"video": "veo_3_1.yaml", "selection_mode": "auto_fixed", "judger": "../llm/gpt_5_5.yaml"}):
        r = client.post(url, json={"subtask_name": "new_shared", **body})
        assert r.status_code == 400, (body, r.text)
    assert not os.path.exists(os.path.join(task.bd, "new_shared"))

    task.meta["pipeline_type"] = "custom"
    write_json(os.path.join(C.WEB_TASKS_DIR, f"{task.tid}.json"), task.meta)
    base = {"subtask_name": "new_custom", "script_id": "s1", "llm": "gpt_5_5.yaml", "image": "gpt_image_2.yaml",
            "video": "veo_3_1.yaml"}
    for patch in ({"llm": "../judger/gpt_5_5.yaml"}, {"image": "/etc/passwd"},
                  {"selection_mode": "auto_fixed", "judger": ".."}):
        r = client.post(url, json={**base, **patch})
        assert r.status_code == 400, (patch, r.text)
    assert not os.path.exists(os.path.join(task.bd, "new_custom"))
    assert client.post(url, json=base).status_code == 200
    assert os.path.isfile(os.path.join(task.bd, "new_custom", ".temp_config.yaml"))

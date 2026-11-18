"""Web 工作台的访问控制与路径安全：Host 白名单、不发 CORS 头、路径参数校验、登录后跳转、
静态资源范围、非本机监听必须设密码、import 不建目录。不调用任何模型 API。"""
import importlib
import os
import shutil
import subprocess
import sys
import uuid

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from dramachain_agent.paths import add_source_root_to_pythonpath  # noqa: E402

GENERATION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_app(monkeypatch, password="", **kwargs):
    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", password)
    import dramachain_agent.web.auth
    importlib.reload(dramachain_agent.web.auth)
    from dramachain_agent.web import create_app
    return create_app(**kwargs)


@pytest.fixture
def client(monkeypatch):
    return TestClient(_make_app(monkeypatch))


@pytest.fixture
def task(client):
    """一个 shared 任务：batch_dir 下有子任务 sub1，batch_dir 的上一级放着不应被碰到的文件。"""
    from dramachain_agent.web import config as C
    from dramachain_agent.web.helpers import write_json

    tid = uuid.uuid4().hex[:8]
    parent = os.path.join(C.BATCH_RUNS_DIR, f"parent_{tid}")
    bd = os.path.join(parent, "batch")
    os.makedirs(os.path.join(bd, "sub1", "shots", "0"))
    for name, text in (("precious.txt", "keep me"), ("run.log", "PARENT-LOG"), ("x_judge_result.json", "{}")):
        with open(os.path.join(parent, name), "w", encoding="utf-8") as f:
            f.write(text)
    meta = {"task_id": tid, "pipeline_type": "shared", "batch_dir": bd, "status": "done", "config": {}}
    write_json(os.path.join(C.WEB_TASKS_DIR, f"{tid}.json"), meta)
    yield {"tid": tid, "bd": bd, "parent": parent, "meta": meta}
    shutil.rmtree(parent, ignore_errors=True)
    for ext in (".json", ".log"):
        if os.path.exists(os.path.join(C.WEB_TASKS_DIR, tid + ext)):
            os.remove(os.path.join(C.WEB_TASKS_DIR, tid + ext))


def _parent_intact(task):
    parent = task["parent"]
    return all(os.path.exists(os.path.join(parent, n)) for n in ("precious.txt", "run.log", "x_judge_result.json"))


# ───────────────────────── CORS / Host ─────────────────────────

def test_no_cors_headers(client):
    r = client.options("/api/tasks", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "DELETE"})
    assert r.status_code == 405 and "access-control-allow-origin" not in r.headers
    r = client.get("/api/tasks", headers={"Origin": "https://evil.example"})
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers


def test_host_allowlist_defaults_to_loopback(monkeypatch):
    monkeypatch.delenv("DRAMACHAIN_AGENT_ALLOWED_HOSTS", raising=False)
    c = TestClient(_make_app(monkeypatch))
    for host in ("localhost:8502", "127.0.0.1:8502", "[::1]:8502", "LOCALHOST", "127.0.0.1"):
        assert c.get("/api/tasks", headers={"Host": host}).status_code == 200, host
    for host in ("evil.example", "evil.example:8502", "testserver", "127.0.0.1.evil.example", "", "[::1"):
        r = c.get("/api/tasks", headers={"Host": host})
        assert r.status_code == 400 and "DRAMACHAIN_AGENT_ALLOWED_HOSTS" in r.text, host


def test_allowed_hosts_variable_and_factory_argument(monkeypatch):
    monkeypatch.setenv("DRAMACHAIN_AGENT_ALLOWED_HOSTS", " lan.example , 203.0.113.5,*.corp.example")
    c = TestClient(_make_app(monkeypatch, allowed_hosts=["myhost"]))
    for host in ("lan.example", "203.0.113.5:8502", "a.corp.example", "myhost", "localhost"):
        assert c.get("/api/tasks", headers={"Host": host}).status_code == 200, host
    assert c.get("/api/tasks", headers={"Host": "corp.example"}).status_code == 400
    assert c.get("/api/tasks", headers={"Host": "other.example"}).status_code == 400

    monkeypatch.setenv("DRAMACHAIN_AGENT_ALLOWED_HOSTS", "*")
    c = TestClient(_make_app(monkeypatch))
    assert c.get("/api/tasks", headers={"Host": "anything.example"}).status_code == 200


# ───────────────────────── path parameters ─────────────────────────

def test_delete_subtask_dotdot_is_rejected_without_side_effects(client, task):
    r = client.delete(f"/api/tasks/{task['tid']}/subtasks/%2E%2E")
    assert r.status_code == 400
    assert os.path.isdir(task["bd"]) and _parent_intact(task)


@pytest.mark.parametrize("method, suffix", [
    ("get", "log"), ("get", "api-calls"), ("get", "metrics"),
    ("post", "clear-judge-results"), ("post", "clear-errors"), ("post", "rerun"),
    ("post", "resume"), ("post", "assemble-report"), ("post", "cancel"),
])
@pytest.mark.parametrize("sname", ["%2E%2E", "%2E", "a%5Cb"])
def test_subtask_routes_reject_unsafe_names(client, task, method, suffix, sname):
    r = getattr(client, method)(f"/api/tasks/{task['tid']}/subtasks/{sname}/{suffix}")
    assert r.status_code == 400, r.text
    assert "PARENT-LOG" not in r.text and _parent_intact(task)


def test_task_id_must_be_a_plain_id(client):
    for tid in ("%2E%2E", "a%5Cb", "-x", "a%20b"):
        assert client.get(f"/api/tasks/{tid}/subtasks").status_code == 400, tid


def test_unicode_subtask_names_still_work(client, task):
    from dramachain_agent.web.helpers import write_json

    name = "gpt_5_5-gpt_image_2-veo_3_1__我的 剧本(1)"
    sd = os.path.join(task["bd"], name)
    os.makedirs(sd)
    with open(os.path.join(sd, "run.log"), "w", encoding="utf-8") as f:
        f.write("SUBTASK-LOG\n")
    assert "SUBTASK-LOG" in client.get(f"/api/tasks/{task['tid']}/subtasks/{name}/log").json()["log"]
    write_json(os.path.join(sd, ".pipeline_run_state.json"), {"state": "success"})
    assert client.delete(f"/api/tasks/{task['tid']}/subtasks/{name}").status_code == 200
    assert not os.path.exists(sd) and os.path.isdir(os.path.join(task["bd"], "sub1")) and _parent_intact(task)


def test_add_subtask_body_names_are_checked(client, task):
    """reuse_from / script_id / share_from / subtask_name 来自请求体，同样不能指向 batch_dir 之外。"""
    from dramachain_agent.web import config as C
    from dramachain_agent.web.helpers import write_json

    bd, url = task["bd"], f"/api/tasks/{task['tid']}/add-subtask"
    write_json(os.path.join(bd, "_batch_meta.json"), {
        "split_point": "llm", "scripts": [["s1", "t"], ["s2", "t"]], "llm_list": ["gpt_5_5.yaml"],
        "image_list": ["gpt_image_2.yaml"], "video_list": ["veo_3_1.yaml"]})
    os.makedirs(os.path.join(bd, "_shared__s1"))
    for body in ({"reuse_from": "..", "reuse_stage": "characters", "script_id": "s1"},
                 {"script_id": "../x"},
                 {"script_id": "s1", "subtask_name": ".."}):
        r = client.post(url, json={"subtask_name": "new_branch", "video": "veo_3_1.yaml", **body})
        assert r.status_code == 400, (body, r.text)
    assert not os.path.exists(os.path.join(bd, "new_branch")) and _parent_intact(task)

    task["meta"]["pipeline_type"] = "custom"
    write_json(os.path.join(C.WEB_TASKS_DIR, f"{task['tid']}.json"), task["meta"])
    r = client.post(url, json={"subtask_name": "new_custom", "script_id": "s1", "llm": "gpt_5_5.yaml",
                               "image": "gpt_image_2.yaml", "video": "veo_3_1.yaml", "share_from": ".."})
    assert r.status_code == 400
    assert not os.path.exists(os.path.join(bd, "new_custom")) and _parent_intact(task)


def test_child_path_rejects_symlink_escape(tmp_path):
    from dramachain_agent.web.config import child_path

    base = tmp_path / "batch"
    base.mkdir()
    (base / "ok").mkdir()
    (base / "escape").symlink_to(tmp_path)
    assert child_path(str(base), "ok") == str(base / "ok")
    for name in ("escape", "..", ".", "a/b", "a\\b", "/etc", "", "x\x00y"):
        with pytest.raises(HTTPException) as exc:
            child_path(str(base), name)
        assert exc.value.status_code == 400, name


def test_subtask_launchers_validate_names_before_cleaning(client, task):
    """clean=True 会清空子任务目录；非法名字必须在清空之前被拒绝。"""
    from dramachain_agent.web import task_runner

    for launch in (task_runner.launch_subtask_run, task_runner.launch_custom_subtask):
        with pytest.raises(HTTPException) as exc:
            launch(dict(task["meta"]), "..", clean=True)
        assert exc.value.status_code == 400
    assert os.path.isdir(os.path.join(task["bd"], "sub1")) and _parent_intact(task)


def test_swap_judger_config_takes_plain_file_names(client, task):
    from dramachain_agent.web import task_runner

    for name in ("../../../../etc/passwd", "/etc/passwd", ".."):
        with pytest.raises(HTTPException) as exc:
            task_runner.swap_judger_config(dict(task["meta"]), name)
        assert exc.value.status_code == 400, name


def test_character_dir_and_reference_paths_stay_inside(client, task):
    base = f"/api/tasks/{task['tid']}/subtasks/sub1"
    for bad in ("..", "../..", "/etc", "a/../../x"):
        r = client.get(f"{base}/character-portrait-edit-history", params={"char_dir_name": bad})
        assert r.status_code == 400, bad
    r = client.post(f"{base}/shots/0/edit-reference-image", json={
        "frame_type": "first_frame", "source_image_path": "/etc/passwd", "edit_instruction": "x"})
    assert r.status_code == 400
    r = client.post(f"{base}/shots/0/edit-reference-image", json={
        "frame_type": "first_frame", "source_image_path": "../../../../etc/passwd", "edit_instruction": "x"})
    assert r.status_code == 400


def test_upload_extension_is_limited_to_images():
    from dramachain_agent.web.routes.edit import _upload_ext

    assert _upload_ext("a.JPG") == ".jpg" and _upload_ext("b.webp") == ".webp"
    for name in ("x.html", "x.svg", "x", None, "x.png.html"):
        assert _upload_ext(name) == ".png", name


# ───────────────────────── /media ─────────────────────────

def test_media_stays_inside_the_working_dir(client, tmp_path):
    from dramachain_agent.web import config as C

    ok = os.path.join(C.WORK_DIR, "media_test", "图 1.png")
    os.makedirs(os.path.dirname(ok), exist_ok=True)
    with open(ok, "wb") as f:
        f.write(b"PNG")
    sibling = C.WORK_DIR.rstrip("/") + "_other"
    os.makedirs(sibling, exist_ok=True)
    try:
        with open(os.path.join(sibling, "secret.txt"), "w") as f:
            f.write("SECRET")
        os.symlink(os.path.join(sibling, "secret.txt"), os.path.join(C.WORK_DIR, "media_test", "link.txt"))
        assert client.get("/media/media_test/图 1.png").content == b"PNG"
        other = os.path.basename(sibling)
        for path in (f"/media/%2E%2E/{other}/secret.txt", "/media/%2E%2E/%2E%2E/etc/passwd",
                     "/media/media_test/link.txt", "/media/media_test%5C..%5Cx", "/media//etc/passwd"):
            r = client.get(path)
            assert r.status_code in (400, 404) and "SECRET" not in r.text and "root:" not in r.text, path
    finally:
        shutil.rmtree(sibling, ignore_errors=True)
        shutil.rmtree(os.path.dirname(ok), ignore_errors=True)


# ───────────────────────── static files ─────────────────────────

def test_static_mount_serves_only_frontend_assets(client):
    for path in ("/", "/web/index.html", "/web/js/app.js", "/web/css/styles.css"):
        assert client.get(path).status_code == 200, path
    for path in ("/web/auth.py", "/web/config.py", "/web/__init__.py", "/web/routes/tasks.py",
                 "/web/js/../auth.py", "/web/css/%2E%2E/server.py", "/web/js/app.js.map", "/web/"):
        assert client.get(path).status_code == 404, path


# ───────────────────────── login ─────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("/tasks?x=1#top", "/tasks?x=1#top"),
    ("/", "/"),
    ("//evil.example", "/"),
    ("/\\evil.example", "/"),
    ("https://evil.example", "/"),
    ("javascript:alert(1)", "/"),
    ("evil.example", "/"),
    ("/\t/evil.example", "/"),
    ("/a\nb", "/"),
    ("", "/"),
    (None, "/"),
])
def test_login_next_is_a_same_origin_path(raw, expected):
    from dramachain_agent.web import auth

    assert auth.safe_next_path(raw) == expected


def test_login_page_embeds_the_sanitized_next(monkeypatch):
    c = TestClient(_make_app(monkeypatch, password="s3cret"))
    assert 'var next="/";' in c.get("/login", params={"next": "//evil.example"}).text
    page = c.get("/login", params={"next": "/x</script><script>alert(1)</script>"}).text
    assert "<script>alert(1)" not in page and 'var next="/x\\u003c/script\\u003e' in page
    r = c.get("/api/tasks", headers={"Accept": "text/html"}, follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "/login?next=%2Fapi%2Ftasks"


def test_password_is_compared_in_constant_time(monkeypatch):
    c = TestClient(_make_app(monkeypatch, password="密码 s3cret"))
    from dramachain_agent.web import auth

    calls = []
    real = auth.hmac.compare_digest
    monkeypatch.setattr(auth.hmac, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    assert c.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert c.post("/api/login", json={"password": 123}).status_code == 401
    assert c.post("/api/login", json={"password": "密码 s3cret"}).status_code == 200
    assert (b"wrong", "密码 s3cret".encode()) in calls


# ───────────────────────── dramachain-agent web ─────────────────────────

def test_is_loopback():
    from dramachain_agent.web.server import is_loopback

    for host in ("127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost", "LOCALHOST"):
        assert is_loopback(host), host
    for host in ("0.0.0.0", "::", "203.0.113.5", "myhost", ""):
        assert not is_loopback(host), host


@pytest.fixture
def web_main(monkeypatch):
    """server.main with .env loading and uvicorn.run replaced; returns (run, started)."""
    import uvicorn
    from dramachain_agent.utils import env_file
    from dramachain_agent.web import server

    started = []
    monkeypatch.setattr(env_file, "load_project_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: started.append(host))
    monkeypatch.chdir(os.getcwd())
    return server.main, started


def test_web_refuses_non_loopback_host_without_password(web_main, monkeypatch, capsys):
    main, started = web_main
    monkeypatch.delenv("DRAMACHAIN_AGENT_WEB_PASSWORD", raising=False)
    for host in ("0.0.0.0", "203.0.113.5", "::"):
        assert main(["--host", host]) == 2
        err = capsys.readouterr().err.strip().splitlines()
        assert len(err) == 1 and "DRAMACHAIN_AGENT_WEB_PASSWORD" in err[0] and "DRAMACHAIN_AGENT_ALLOWED_HOSTS" in err[0]
    assert started == []


def test_web_starts_on_loopback_or_with_password(web_main, monkeypatch):
    main, started = web_main
    monkeypatch.delenv("DRAMACHAIN_AGENT_WEB_PASSWORD", raising=False)
    assert main([]) == 0 and main(["--host", "::1"]) == 0
    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", "s3cret")
    assert main(["--host", "0.0.0.0"]) == 0
    assert started == ["127.0.0.1", "::1", "0.0.0.0"]


# ───────────────────────── no directories at import ─────────────────────────

def _python(code, env, cwd):
    proc = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def test_importing_the_web_package_creates_no_directories(tmp_path):
    home = tmp_path / "home"
    shutil.copytree(os.path.join(GENERATION_DIR, "configs"), home / "configs")
    work = tmp_path / "work"
    env = add_source_root_to_pythonpath(dict(os.environ))
    env.pop("DRAMACHAIN_AGENT_WORK_DIR", None)
    env["DRAMACHAIN_AGENT_HOME"] = str(home)
    _python("import dramachain_agent.web, dramachain_agent.web.config, dramachain_agent.web.server", env, tmp_path)
    proc = subprocess.run([sys.executable, "-m", "dramachain_agent", "web", "--help"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0 and "--host" in proc.stdout
    assert not (home / ".working_dir").exists()

    env["DRAMACHAIN_AGENT_WORK_DIR"] = str(work)
    _python("import dramachain_agent.web.config", env, tmp_path)
    assert not work.exists()
    _python("from dramachain_agent.web import create_app; create_app()", env, tmp_path)
    assert (work / "web_tasks").is_dir() and (work / "batch_runs" / "当前任务").is_dir()

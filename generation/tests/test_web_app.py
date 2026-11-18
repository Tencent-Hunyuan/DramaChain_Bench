import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


def _client(monkeypatch, password=""):
    monkeypatch.setenv("DRAMACHAIN_AGENT_WEB_PASSWORD", password)
    import importlib
    import dramachain_agent.web.auth
    importlib.reload(dramachain_agent.web.auth)
    from dramachain_agent.web import create_app
    return TestClient(create_app())


def test_components_listed(monkeypatch):
    c = _client(monkeypatch)
    r = c.get("/api/components")
    assert r.status_code == 200
    text = r.text
    for name in ("seedance_2_5.yaml", "wan_3_0.yaml", "minimax_h3.yaml", "gpt_image_2.yaml"):
        assert name in text


def test_removed_routes_are_gone(monkeypatch):
    c = _client(monkeypatch)
    assert c.post("/api/test-model", json={}).status_code in (404, 405)
    assert c.get("/api/evaluations").status_code == 404


def test_login_required_when_password_set(monkeypatch):
    c = _client(monkeypatch, password="s3cret")
    assert c.get("/api/components").status_code == 401
    assert c.post("/api/login", json={"password": "s3cret"}).status_code == 200

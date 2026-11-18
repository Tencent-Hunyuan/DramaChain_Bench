import pytest


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    # 测试不读开发者本地的 .env；也不让 DRAMACHAIN_TMPDIR 在测试中途把临时目录改走
    monkeypatch.setenv("DRAMACHAIN_ENV_FILE", str(tmp_path / "no-such.env"))
    monkeypatch.delenv("DRAMACHAIN_TMPDIR", raising=False)

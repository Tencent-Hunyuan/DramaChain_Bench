"""pytest conftest — 把项目根目录加入 sys.path，并把 DRAMACHAIN_AGENT_WORK_DIR 指向临时目录（会话结束后删除），
避免测试在仓库内生成运行目录；Web 应用的 Host 白名单放行 TestClient 使用的 ``testserver``。
"""

import os
import pathlib
import shutil
import sys
import tempfile

_TEMP_WORK_DIR = None
if not os.environ.get("DRAMACHAIN_AGENT_WORK_DIR", "").strip():
    _TEMP_WORK_DIR = tempfile.mkdtemp(prefix="dramachain-agent-test-")
    os.environ["DRAMACHAIN_AGENT_WORK_DIR"] = _TEMP_WORK_DIR

os.environ["DRAMACHAIN_AGENT_ALLOWED_HOSTS"] = "testserver"

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def pytest_sessionfinish(session, exitstatus):
    if _TEMP_WORK_DIR:
        shutil.rmtree(_TEMP_WORK_DIR, ignore_errors=True)

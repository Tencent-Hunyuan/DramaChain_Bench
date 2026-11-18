"""DramaChain Agent web backend package — assembles the FastAPI application.

Importing the package has no side effects; ``create_app()`` loads ``AGENT_HOME/.env``
and creates the working directories.
"""

import re
from typing import Iterable

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

# Frontend assets under /web: exactly what pyproject ships as package data for the web UI.
_FRONTEND_ASSET = re.compile(r"(?:[\w.-]+\.html|css/[\w.-]+\.css|js/[\w.-]+\.js)")


class _FrontendStaticFiles(StaticFiles):
    """Serves the frontend assets only; everything else in the package directory is a 404."""

    async def get_response(self, path, scope):
        if not _FRONTEND_ASSET.fullmatch(path.replace("\\", "/")):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


def create_app(allowed_hosts: Iterable[str] = ()) -> FastAPI:
    """Build the app. ``allowed_hosts`` adds Host names to the allowlist (see ``auth.allowed_hosts``)."""
    from dramachain_agent.utils.env_file import load_project_dotenv
    load_project_dotenv()

    from .config import WEB_DIR, check_path_params, ensure_work_dirs
    ensure_work_dirs()

    from .helpers import migrate_paths_if_needed
    migrate_paths_if_needed()

    app = FastAPI(title="DramaChain Agent")

    from . import auth
    app.add_middleware(auth.AuthMiddleware)
    # Added last so it runs first: requests for other host names never reach the app.
    app.add_middleware(auth.HostAllowlistMiddleware, hosts=auth.allowed_hosts(allowed_hosts))

    from .routes import components, tasks, subtasks, artifacts, selection, media, edit, judge, scenes, asset_pool, concat, series, short_drama
    for mod in (components, tasks, subtasks, artifacts, selection, media, edit, judge, scenes, asset_pool, concat, series, short_drama):
        app.include_router(mod.router, dependencies=[Depends(check_path_params)])

    app.mount("/web", _FrontendStaticFiles(directory=WEB_DIR), name="web-static")

    # 注：已取消「web 启动时自动续跑在途系列」。如需续跑，请在任务/系列页手动触发
    # （/api/series/{id}/resume 等）。autoresume_inflight_series 仍保留，供手动调用。

    return app

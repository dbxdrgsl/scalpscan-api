from __future__ import annotations

from fastapi import FastAPI

from apps.api.app.config import get_settings
from apps.api.app.routes import analyze as analyze_routes
from apps.api.app.routes import health as health_routes
from apps.api.app.routes import recommend as recommend_routes


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.project_name)
    app.include_router(health_routes.router, prefix=settings.api_prefix)
    app.include_router(analyze_routes.router, prefix=settings.api_prefix)
    app.include_router(recommend_routes.router, prefix=settings.api_prefix)
    return app


app = create_app()

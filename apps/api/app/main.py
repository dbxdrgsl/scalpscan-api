from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.app.config import get_settings
from apps.api.app.routes import analyze as analyze_routes
from apps.api.app.routes import clinical as clinical_routes
from apps.api.app.routes import health as health_routes
from apps.api.app.routes import recommend as recommend_routes


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.project_name)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_routes.router, prefix=settings.api_prefix)
    app.include_router(analyze_routes.router, prefix=settings.api_prefix)
    app.include_router(recommend_routes.router, prefix=settings.api_prefix)
    app.include_router(clinical_routes.router, prefix="/v2/clinical")
    return app


app = create_app()

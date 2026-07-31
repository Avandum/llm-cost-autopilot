"""
Main FastAPI Application Entrypoint for LLM Cost Autopilot.

Configures FastAPI app, CORS middleware, API router prefix (/v1),
Prometheus metrics export (/metrics), and lifecycle event handlers.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from app.api.endpoints import api_router
from app.config.settings import settings
from app.worker.background_worker import background_worker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("LLMCostAutopilot")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage startup and shutdown lifecycle events.
    """
    logger.info(f"Starting {settings.app_name} v{settings.app_version}...")
    background_worker.start()
    yield
    logger.info(f"Shutting down {settings.app_name}...")
    background_worker.stop()


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application instance.
    """
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Enterprise-grade LLM Cost Autopilot Gateway. Automatically selects "
            "the most cost-effective open-source LLM capable of solving a user request "
            "while verifying quality and exporting observability metrics."
        ),
        lifespan=lifespan,
    )

    # CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include REST API endpoints under /v1
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/metrics", summary="Export Prometheus Monitoring Metrics")
    async def metrics():
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", summary="Gateway Health Check")
    async def health_check():
        return {
            "status": "healthy",
            "app": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        }

    return app


app = create_app()

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as api_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import configure_logging
from backend.app.core.security import InMemoryRateLimiter
from backend.app.database.session import get_db
from backend.app.services.bootstrap_service import run_full_bootstrap

settings = get_settings()
configure_logging(settings.LOG_LEVEL)
logger = logging.getLogger(__name__)
rate_limiter = InMemoryRateLimiter(max_requests=settings.RATE_LIMIT_PER_MINUTE, window_seconds=60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s)...", settings.APP_NAME, settings.APP_ENV)
    db_gen = get_db()
    db = next(db_gen)
    try:
        run_full_bootstrap(db, build_rag=True)
    finally:
        db.close()
    yield
    logger.info("Shutting down %s...", settings.APP_NAME)


app = FastAPI(
    title="PayGuard AI API",
    description=(
        "Enterprise fraud detection, explainable ML (SHAP), LangGraph multi-agent "
        "investigation, RAG retrieval, and Neo4j knowledge graph platform."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    # Skip rate limit on health check and websocket upgrade
    if request.url.path.startswith("/api/") and request.url.path not in ("/api/health", "/api/ws/live"):
        client_ip = request.client.host if request.client else "unknown"
        allowed, remaining = rate_limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please slow down requests."},
                headers={"X-RateLimit-Remaining": "0"},
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
    else:
        response = await call_next(request)

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


app.include_router(api_router)


@app.get("/")
def root():
    return {
        "name": settings.APP_NAME,
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }

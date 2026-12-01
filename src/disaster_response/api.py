"""FastAPI application with security headers, CORS, rate limiting, timeouts, and UI serving."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from disaster_response.config import (
    ALLOWED_METADATA_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    Settings,
    get_settings,
)
from disaster_response.exceptions import (
    DisasterResponseError,
    IngestionError,
    RateLimitExceededError,
    SecurityValidationError,
)
from disaster_response.logging_config import configure_logging
from disaster_response.pipeline import run_assessment_pipeline
from disaster_response.schemas import PipelineResult
from disaster_response.security import (
    SlidingWindowRateLimiter,
    ensure_within_sandbox,
    safe_save_stream,
    validate_safe_identifier,
)
from disaster_response.synthetic_data import generate_synthetic_mission

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_ALLOWED_ARTIFACTS: frozenset[str] = frozenset(
    {
        "detections.geojson",
        "detections.csv",
        "annotated_output.mp4",
        "recommendations.json",
        "georeferencing_eval.json",
    }
)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach hardened HTTP security headers to all responses."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' https://unpkg.com; "
            "style-src 'self' 'unsafe-inline' https://unpkg.com; "
            "img-src 'self' data: https://*.tile.openstreetmap.org https://unpkg.com; "
            "media-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self';"
        )
        return response


class RateLimitAndTimeoutMiddleware(BaseHTTPMiddleware):
    """Enforce per-IP sliding-window rate limits and request timeouts."""

    def __init__(self, app: Any, limiter: SlidingWindowRateLimiter, timeout_seconds: int) -> None:
        super().__init__(app)
        self._limiter = limiter
        self._timeout_seconds = timeout_seconds

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        client_host = request.client.host if request.client else "unknown"
        if request.url.path.startswith("/api/"):
            try:
                self._limiter.check(client_host)
            except RateLimitExceededError:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please wait before retrying."},
                )

        try:
            return await asyncio.wait_for(call_next(request), timeout=self._timeout_seconds)
        except TimeoutError:
            logger.error("Request timed out for path=%s", request.url.path)
            return JSONResponse(
                status_code=504,
                content={"detail": "Request processing timed out."},
            )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Construct configured FastAPI application."""
    cfg = settings_override or get_settings()
    configure_logging(cfg.log_level)

    run_store: dict[str, PipelineResult] = {}
    limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cfg.upload_dir.mkdir(parents=True, exist_ok=True)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(
        title="Agentic Disaster Assessment & Emergency Response System",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        RateLimitAndTimeoutMiddleware,
        limiter=limiter,
        timeout_seconds=cfg.request_timeout_seconds,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )

    app.state.settings = cfg
    app.state.run_store = run_store

    def get_cfg(request: Request) -> Settings:
        return cast(Settings, request.app.state.settings)

    @app.exception_handler(SecurityValidationError)
    async def handle_security_error(_req: Request, exc: SecurityValidationError) -> JSONResponse:
        logger.warning("Security validation rejected request: %s", exc)
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(IngestionError)
    async def handle_ingestion_error(_req: Request, exc: IngestionError) -> JSONResponse:
        logger.warning("Ingestion error: %s", exc)
        return JSONResponse(
            status_code=400, content={"detail": "Invalid video or mission metadata payload."}
        )

    @app.exception_handler(DisasterResponseError)
    async def handle_domain_error(_req: Request, exc: DisasterResponseError) -> JSONResponse:
        logger.error("Domain processing error: %s", exc)
        return JSONResponse(
            status_code=422, content={"detail": "Unable to complete assessment for supplied input."}
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_req: Request, exc: Exception) -> JSONResponse:
        error_id = uuid.uuid4().hex[:8]
        logger.exception("Unhandled error [%s]: %s", error_id, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error (reference: {error_id})."},
        )

    @app.get("/api/health")
    async def health_check(request: Request) -> dict[str, Any]:
        active_cfg = get_cfg(request)
        return {
            "status": "ok",
            "gemini_configured": bool(
                active_cfg.gemini_api_key and active_cfg.gemini_api_key.get_secret_value()
            ),
            "detector_backend": active_cfg.detector_backend,
        }

    @app.post("/api/demo/run", response_model=PipelineResult)
    async def run_synthetic_demo(request: Request) -> PipelineResult:
        active_cfg = get_cfg(request)
        run_id = uuid.uuid4().hex[:12]
        synth_dir = ensure_within_sandbox(
            active_cfg.upload_dir / f"synth_{run_id}",
            active_cfg.upload_dir,
        )
        video_path, metadata_path, _ = generate_synthetic_mission(synth_dir)
        result = run_assessment_pipeline(
            video_path=video_path,
            metadata_path=metadata_path,
            output_dir=active_cfg.output_dir,
            settings=active_cfg,
            run_id=run_id,
        )
        run_store[result.run_id] = result
        return result

    @app.post("/api/assess", response_model=PipelineResult)
    async def assess_uploaded_mission(
        request: Request,
        video: Annotated[UploadFile, File(...)],
        metadata: Annotated[UploadFile, File(...)],
    ) -> PipelineResult:
        active_cfg = get_cfg(request)
        run_id = uuid.uuid4().hex[:12]
        video_path: Path | None = None
        metadata_path: Path | None = None
        try:
            video_path = safe_save_stream(
                stream=video.file,
                original_filename=video.filename,
                sandbox_dir=active_cfg.upload_dir,
                allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
                max_bytes=active_cfg.max_upload_bytes,
                expected_kind="video",
            )
            metadata_path = safe_save_stream(
                stream=metadata.file,
                original_filename=metadata.filename,
                sandbox_dir=active_cfg.upload_dir,
                allowed_extensions=ALLOWED_METADATA_EXTENSIONS,
                max_bytes=active_cfg.max_upload_bytes,
                expected_kind="json",
            )
            result = run_assessment_pipeline(
                video_path=video_path,
                metadata_path=metadata_path,
                output_dir=active_cfg.output_dir,
                settings=active_cfg,
                run_id=run_id,
            )
            run_store[result.run_id] = result
            return result
        finally:
            await video.close()
            await metadata.close()

    @app.get("/api/runs/{run_id}", response_model=PipelineResult)
    async def get_run_result(run_id: str) -> PipelineResult:
        safe_id = validate_safe_identifier(run_id, "run_id")
        result = run_store.get(safe_id)
        if result is None:
            return JSONResponse(status_code=404, content={"detail": "Run ID not found."})  # type: ignore[return-value]
        return result

    @app.get("/api/runs/{run_id}/artifacts/{filename}")
    async def download_artifact(
        request: Request,
        run_id: str,
        filename: str,
    ) -> FileResponse:
        active_cfg = get_cfg(request)
        safe_id = validate_safe_identifier(run_id, "run_id")
        if filename not in _ALLOWED_ARTIFACTS:
            raise SecurityValidationError("Requested artifact filename is not allowlisted")

        run_dir = ensure_within_sandbox(active_cfg.output_dir / safe_id, active_cfg.output_dir)
        artifact_path = ensure_within_sandbox(run_dir / filename, run_dir)
        if not artifact_path.is_file():
            return JSONResponse(status_code=404, content={"detail": "Artifact not found."})  # type: ignore[return-value]

        media_type = "application/octet-stream"
        if filename.endswith(".geojson"):
            media_type = "application/geo+json"
        elif filename.endswith(".json"):
            media_type = "application/json"
        elif filename.endswith(".csv"):
            media_type = "text/csv; charset=utf-8"
        elif filename.endswith(".mp4"):
            media_type = "video/mp4"

        return FileResponse(path=artifact_path, filename=filename, media_type=media_type)

    @app.get("/api/sample-summary")
    async def get_sample_summary() -> dict[str, Any]:
        """Expose bundled synthetic metadata summary for user inspection."""
        sample_eval = Path("sample_outputs/georeferencing_eval.json")
        if sample_eval.is_file():
            loaded: dict[str, Any] = json.loads(sample_eval.read_text(encoding="utf-8"))
            return loaded
        return {"status": "no_sample_yet"}

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    return app


app = create_app()

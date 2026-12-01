"""Application configuration, constants, and environment-backed settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Domain and engineering constants (no magic numbers scattered across modules)
TARGET_GEOREF_ERROR_M: float = 10.0
DEFAULT_EARTH_RADIUS_M: float = 6_378_137.0
DEFAULT_GROUND_ELEVATION_M: float = 0.0
MAX_RAY_SLANT_RANGE_M: float = 10_000.0
MIN_NADIR_COSINE: float = 0.05

# Upload and streaming limits
CHUNK_READ_BYTES: int = 65_536
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})
ALLOWED_METADATA_EXTENSIONS: frozenset[str] = frozenset({".json"})

# Georeference evaluation matching radius
GT_MATCH_MAX_DISTANCE_M: float = 25.0

# CSV formula injection trigger characters
CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


class Settings(BaseSettings):
    """Typed application settings loaded exclusively from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Optional Gemini API key; when unset, deterministic rule-based fallback runs
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")

    # Network and security controls
    cors_allowed_origins: str = Field(
        default="http://127.0.0.1:8000,http://localhost:8000",
    )
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    max_video_frames: int = Field(default=120, ge=1, le=1000)
    rate_limit_requests: int = Field(default=30, ge=1, le=1000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    request_timeout_seconds: int = Field(default=30, ge=1, le=300)

    # Edge video pipeline controls
    frame_stride: int = Field(default=3, ge=1, le=30)
    detection_batch_size: int = Field(default=4, ge=1, le=32)
    detector_backend: str = Field(default="auto")
    yolo_model_path: str = Field(default="yolov8n.pt")

    # Sandboxed storage directories
    upload_dir: Path = Field(default=Path("uploads"))
    output_dir: Path = Field(default=Path("outputs"))

    @property
    def max_upload_bytes(self) -> int:
        """Return the maximum permitted upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()

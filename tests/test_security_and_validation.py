"""Security & validation tests: Pydantic bounds, traversal, magic bytes, CSV injection."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pydantic import ValidationError

from disaster_response.config import ALLOWED_METADATA_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS
from disaster_response.exceptions import RateLimitExceededError, SecurityValidationError
from disaster_response.logging_config import redact_secrets
from disaster_response.schemas import BoundingBox, CameraIntrinsics, UAVTelemetry
from disaster_response.security import (
    SlidingWindowRateLimiter,
    ensure_within_sandbox,
    safe_save_stream,
    sanitize_csv_cell,
    validate_extension,
)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"lat": 91.0},
        {"lat": -90.5},
        {"lon": 181.0},
        {"lon": -180.1},
        {"alt_m": 0.5},
        {"pitch_deg": 89.0},
        {"roll_deg": -85.0},
        {"unexpected": "malicious"},
    ],
)
def test_telemetry_rejects_out_of_range_and_extra_fields(bad_kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "frame_index": 0,
        "timestamp_iso": "2026-12-01T08:00:00Z",
        "lat": 13.0,
        "lon": 80.0,
        "alt_m": 100.0,
    }
    base.update(bad_kwargs)
    with pytest.raises(ValidationError):
        UAVTelemetry.model_validate(base)


def test_bbox_and_intrinsics_reject_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x1=50.0, y1=10.0, x2=40.0, y2=30.0)
    with pytest.raises(ValidationError):
        CameraIntrinsics(fx=0.0, fy=500.0, cx=400.0, cy=300.0, width=800, height=600)


@pytest.mark.parametrize(
    "bad_name",
    [
        "../../etc/passwd.mp4",
        "..\\evil.mp4",
        "dir/video.mp4",
        "payload.mp4\x00.exe",
        "script.py",
        "archive.zip",
        "",
    ],
)
def test_validate_extension_blocks_traversal_and_disallowed_types(bad_name: str) -> None:
    with pytest.raises(SecurityValidationError):
        validate_extension(bad_name, ALLOWED_VIDEO_EXTENSIONS)


def test_ensure_within_sandbox_blocks_escape(tmp_path: Path) -> None:
    sandbox = tmp_path / "uploads"
    sandbox.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")

    with pytest.raises(SecurityValidationError):
        ensure_within_sandbox(sandbox / ".." / "secret.txt", sandbox)
    with pytest.raises(SecurityValidationError):
        ensure_within_sandbox(sandbox, sandbox)


def test_magic_byte_spoofing_and_oversized_upload_blocked(tmp_path: Path) -> None:
    sandbox = tmp_path / "uploads"

    # Spoofed executable disguised as .mp4
    fake_mp4 = io.BytesIO(b"MZ\x90\x00This is a PE executable not a video")
    with pytest.raises(SecurityValidationError):
        safe_save_stream(
            fake_mp4, "drone.mp4", sandbox, ALLOWED_VIDEO_EXTENSIONS, 1024 * 1024, "video"
        )

    # Spoofed binary disguised as .json
    fake_json = io.BytesIO(b"\x89PNG\r\n\x1a\nnot json")
    with pytest.raises(SecurityValidationError):
        safe_save_stream(
            fake_json, "meta.json", sandbox, ALLOWED_METADATA_EXTENSIONS, 1024 * 1024, "json"
        )

    # Oversized valid JSON prefix
    oversized = io.BytesIO(b'{"a": "' + b"x" * 2000 + b'"}')
    with pytest.raises(SecurityValidationError):
        safe_save_stream(oversized, "meta.json", sandbox, ALLOWED_METADATA_EXTENSIONS, 512, "json")

    # Ensure rejected temp files were cleaned up
    if sandbox.exists():
        assert list(sandbox.iterdir()) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=CMD|'/C calc'!A0", "'=CMD|'/C calc'!A0"),
        ("+1+1", "'+1+1"),
        ("-2+3", "'-2+3"),
        ("@SUM(1,1)", "'@SUM(1,1)"),
        ("\t=1+1", "'\t=1+1"),
        ('  =HYPERLINK("http://evil")', '\'  =HYPERLINK("http://evil")'),
        ("person", "person"),
    ],
)
def test_csv_formula_injection_neutralized(raw: str, expected: str) -> None:
    assert sanitize_csv_cell(raw) == expected


def test_rate_limiter_and_secret_redaction() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    limiter.check("127.0.0.1")
    limiter.check("127.0.0.1")
    with pytest.raises(RateLimitExceededError):
        limiter.check("127.0.0.1")

    leaked = (
        "Error calling Gemini with AIzaSyDummyKey1234567890ABCDEF and Bearer abcdefghijklmnop1234"
    )
    redacted = redact_secrets(leaked)
    assert "AIza" not in redacted
    assert "abcdefghijklmnop1234" not in redacted
    assert redacted.count("[REDACTED]") == 2

"""Security utilities: upload validation, sandboxing, escaping, prompt hygiene, rate limiting."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import BinaryIO

from disaster_response.config import CHUNK_READ_BYTES, CSV_FORMULA_PREFIXES
from disaster_response.exceptions import RateLimitExceededError, SecurityValidationError

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Validate that an ID or filename stem has no traversal or special characters."""
    if not _SAFE_ID_RE.fullmatch(value):
        raise SecurityValidationError(f"Invalid {label}: contains disallowed characters")
    if ".." in value:
        raise SecurityValidationError(f"Invalid {label}: path traversal sequence rejected")
    return value


def validate_extension(filename: str | None, allowed_extensions: frozenset[str]) -> str:
    """Reject missing filenames, path traversal attempts, and non-allowlisted extensions."""
    if not filename or not filename.strip():
        raise SecurityValidationError("Uploaded file must include a filename")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename:
        raise SecurityValidationError("Invalid filename: path separators or traversal rejected")

    ext = Path(filename.strip()).suffix.lower()
    if ext not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise SecurityValidationError(f"Disallowed file extension '{ext}'. Allowed: {allowed}")
    return ext


def ensure_within_sandbox(target_path: Path, sandbox_dir: Path) -> Path:
    """Resolve target_path and verify it resides strictly inside sandbox_dir."""
    resolved_sandbox = sandbox_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_target == resolved_sandbox:
        raise SecurityValidationError("Target path cannot equal sandbox root directory")
    try:
        resolved_target.relative_to(resolved_sandbox)
    except ValueError as exc:
        raise SecurityValidationError("Path escapes sandbox directory") from exc
    return resolved_target


def verify_magic_bytes(file_path: Path, expected_kind: str) -> None:
    """Verify file magic bytes match the declared upload type ('video' or 'json')."""
    with file_path.open("rb") as handle:
        header = handle.read(32)

    if not header:
        raise SecurityValidationError("Uploaded file is empty")

    if expected_kind == "video":
        is_mp4_or_mov = len(header) >= 12 and header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide")
        is_avi = len(header) >= 12 and header[0:4] == b"RIFF" and header[8:12] == b"AVI "
        is_mkv = header.startswith(b"\x1a\x45\xdf\xa3")
        if not (is_mp4_or_mov or is_avi or is_mkv):
            raise SecurityValidationError("File magic bytes do not match a supported video format")
        return

    if expected_kind == "json":
        stripped = header.lstrip(b" \t\r\n\xef\xbb\xbf")
        if not stripped or stripped[:1] not in (b"{", b"["):
            raise SecurityValidationError("File magic bytes do not match a JSON document")
        return

    raise SecurityValidationError(f"Unsupported upload verification kind: {expected_kind}")


def safe_save_stream(
    stream: BinaryIO,
    original_filename: str | None,
    sandbox_dir: Path,
    allowed_extensions: frozenset[str],
    max_bytes: int,
    expected_kind: str,
) -> Path:
    """Stream an uploaded binary file safely into a sandboxed directory with random name."""
    ext = validate_extension(original_filename, allowed_extensions)
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    random_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = ensure_within_sandbox(sandbox_dir / random_name, sandbox_dir)

    total_written = 0
    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = stream.read(CHUNK_READ_BYTES)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise SecurityValidationError(
                        f"Upload exceeds maximum allowed size of {max_bytes} bytes"
                    )
                out_file.write(chunk)

        if total_written == 0:
            raise SecurityValidationError("Uploaded file is empty")

        verify_magic_bytes(dest_path, expected_kind)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    return dest_path


def sanitize_csv_cell(value: object) -> str:
    """Neutralize CSV formula injection for spreadsheet applications."""
    text = str(value)
    if not text:
        return ""
    stripped = text.lstrip(" ")
    if text.startswith(CSV_FORMULA_PREFIXES) or stripped.startswith(CSV_FORMULA_PREFIXES):
        return "'" + text
    return text


def sanitize_untrusted_text(text: str, max_len: int = 240) -> str:
    """Strip control characters and escape angle brackets before passing text to LLM prompts."""
    cleaned = _CONTROL_CHAR_RE.sub(" ", text)
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    cleaned = _WHITESPACE_RUN_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def wrap_untrusted_json(label: str, payload: object) -> str:
    """Serialize sanitized external data inside explicit untrusted delimiters."""
    safe_label = re.sub(r"[^A-Za-z0-9_\-]", "_", label)[:48]
    raw_json = json.dumps(payload, ensure_ascii=True, default=str)
    escaped_json = raw_json.replace("</untrusted_data>", "<\\/untrusted_data>")
    return f'<untrusted_data label="{safe_label}">\n{escaped_json}\n</untrusted_data>'


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        """Record a hit for client_key or raise RateLimitExceededError if quota exceeded."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                raise RateLimitExceededError(
                    "Rate limit exceeded. Please retry after a short cooldown."
                )
            bucket.append(now)

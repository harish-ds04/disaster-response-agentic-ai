# Security Policy & Threat Model

## 1. Threat Model

This system ingests untrusted UAV video files, camera/GNSS telemetry, GIS metadata
(facilities, road graphs, resource inventories), and optional LLM responses from
Gemini. The primary threat vectors and implemented mitigations are listed below.

| Threat Vector | Risk | Mitigation |
|---|---|---|
| **Malicious File Upload** (polyglot files, oversized payloads, zip-slip / path traversal, spoofed extension) | RCE, DoS, arbitrary file write | Extension allowlist (`.mp4`, `.avi`, `.mov`, `.mkv`, `.json`), magic-byte signature verification (MP4 `ftyp`, AVI `RIFF....AVI `, MKV EBML, JSON object/array), strict size & frame count caps, UUID4 server-side filenames, `Path.resolve()` sandbox containment checks. |
| **Credential & Secret Leakage** | Unauthorized API access, leaked keys in git history or logs | Environment variables only via `pydantic-settings` (`GEMINI_API_KEY`). `.env` is excluded in `.gitignore`. `.env.example` contains empty placeholders. Logging filter redacts API key patterns (`AIza...`, `Bearer ...`). Pre-commit/pre-push secret scan performed before pushing. |
| **Prompt Injection via External Data** (metadata, filenames, facility names, road labels) | LLM instruction override, fabricated triage priorities | All external text is sanitized (control chars stripped, length-capped, delimiter tags escaped) and wrapped inside explicit `<untrusted_data>` XML delimiters with system instructions to treat it strictly as passive data. Every LLM response is parsed and validated against strict Pydantic schemas; malformed or out-of-range outputs are rejected and safely fall back to deterministic rules. |
| **Cross-Site Scripting (XSS)** | Script execution in operator browser via facility/road/recommendation text | Frontend uses `textContent` and explicit HTML entity escaping (`escapeHtml`) for all Leaflet popups, tables, and status banners. Content-Security-Policy (CSP) and `X-Content-Type-Options: nosniff` headers enforced. |
| **CSV Formula Injection** | Code execution when operators open exported CSV in Excel/LibreOffice | Every exported CSV cell starting with `=`, `+`, `-`, `@`, tab (`\t`), or carriage return (`\r`) is neutralized with a leading single quote (`'`). |
| **Denial of Service / Resource Exhaustion** | Memory exhaustion on large videos, API flooding | Video is streamed frame-by-frame via OpenCV `VideoCapture` (never loaded fully into memory), capped at `MAX_VIDEO_FRAMES` and `MAX_UPLOAD_SIZE_MB`. Per-client sliding-window rate limiter and request timeout middleware enforced. |
| **Information Disclosure** | Stack traces, internal file paths, or dependency details leaked to clients | Global exception handlers return generic error messages and correlation IDs to callers; full diagnostics are logged server-side only. |
| **Insecure Deserialization / Command Injection** | Arbitrary code execution | Zero use of `eval`, `exec`, `pickle`, `yaml.load`, or `subprocess(..., shell=True)`. |

## 2. Credential Handling

- Secrets are **never** hardcoded in source code, tests, Dockerfiles, or config files.
- `GEMINI_API_KEY` is read exclusively from environment variables via `Settings` in `src/disaster_response/config.py`.
- When `GEMINI_API_KEY` is omitted, the system operates cleanly in deterministic fallback mode without making outbound API calls.
- `.env` is listed in `.gitignore` and never committed.

## 3. Input Validation & Safe External Data Handling

- All API inputs and JSON metadata payloads are validated with Pydantic v2 (`extra="forbid"`, explicit numeric bounds for latitude `[-90, 90]`, longitude `[-180, 180]`, altitude, camera intrinsics, and angles).
- Uploaded files are validated in three layers:
  1. Filename extension allowlist + path traversal rejection.
  2. Streamed byte-limit enforcement while writing to a UUID-named file inside the sandboxed `uploads/` directory.
  3. Magic-byte inspection before passing the path to OpenCV.

## 4. Static Analysis & Dependency Auditing

Run the following checks locally and in CI before release:

```bash
# Static security analysis (AST scan for unsafe patterns)
bandit -r src -c pyproject.toml

# Dependency vulnerability audit
pip-audit -r requirements.txt

# Linting (includes flake8-bandit S rules)
ruff check src tests scripts
```

## 5. Reporting a Vulnerability

If you discover a security vulnerability, please open a private security advisory
on the GitHub repository or contact the maintainer directly rather than posting
exploit details in a public issue.

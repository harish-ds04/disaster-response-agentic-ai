"""FastAPI endpoint, security header, upload validation, and accessibility audit tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from disaster_response.api import create_app
from disaster_response.config import Settings
from disaster_response.synthetic_data import generate_synthetic_mission

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from check_accessibility import run_accessibility_checks  # noqa: E402


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        detector_backend="lightweight",
        rate_limit_requests=100,
    )
    app = create_app(settings_override=cfg)
    return TestClient(app)


def test_health_and_security_headers(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in res.headers["content-security-policy"]

        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "Agentic AI Disaster Assessment" in html_res.text


def test_demo_run_and_artifact_downloads(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        demo_res = client.post("/api/demo/run")
        assert demo_res.status_code == 200
        payload = demo_res.json()
        run_id = payload["run_id"]
        assert payload["georef_eval"]["passed"] is True

        run_get = client.get(f"/api/runs/{run_id}")
        assert run_get.status_code == 200
        assert run_get.json()["run_id"] == run_id

        geojson_res = client.get(payload["artifacts"]["geojson_url"])
        assert geojson_res.status_code == 200
        assert geojson_res.json()["type"] == "FeatureCollection"

        csv_res = client.get(payload["artifacts"]["csv_url"])
        assert csv_res.status_code == 200
        assert "detection_id" in csv_res.text

        # Disallowed artifact name must be rejected
        bad_art = client.get(f"/api/runs/{run_id}/artifacts/secret.env")
        assert bad_art.status_code == 400


def test_upload_assess_valid_and_spoofed_rejected(tmp_path: Path) -> None:
    synth_dir = tmp_path / "synth"
    video_path, meta_path, _ = generate_synthetic_mission(synth_dir, num_frames=12)

    with _make_client(tmp_path) as client:
        with video_path.open("rb") as vf, meta_path.open("rb") as mf:
            ok_res = client.post(
                "/api/assess",
                files={
                    "video": ("mission.avi", vf, "video/x-msvideo"),
                    "metadata": ("meta.json", mf, "application/json"),
                },
            )
        assert ok_res.status_code == 200
        assert ok_res.json()["mission_id"] == "SYNTH-DISASTER-001"

        # Spoofed executable uploaded as .mp4 must be rejected with 400
        bad_res = client.post(
            "/api/assess",
            files={
                "video": ("evil.mp4", b"MZ\x90\x00not_a_real_video", "video/mp4"),
                "metadata": ("meta.json", b'{"bad": true}', "application/json"),
            },
        )
        assert bad_res.status_code == 400


def test_frontend_accessibility_audit() -> None:
    static_dir = Path(__file__).resolve().parent.parent / "src" / "disaster_response" / "static"
    violations = run_accessibility_checks(static_dir)
    assert violations == []

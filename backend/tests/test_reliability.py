"""Regression coverage for confirm, media, retention, and job guards."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.analysis.pipeline import SegmentAnalysis
from backend.app.analysis.types import EventCandidate
from backend.app.db import connect, init_db
from backend.app.main import app
from backend.app.tesla import new_id


def _seed_event(tmp_path: Path, monkeypatch) -> tuple[TestClient, str, Path]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(data_dir))
    init_db()
    session_id = new_id()
    segment_id = new_id()
    event_id = new_id()
    source = tmp_path / "2026-05-25_18-30-02-front.mp4"
    source.write_bytes(b"fake-mp4")
    raw = data_dir / "clips" / "raw.mp4"
    key = data_dir / "keys" / "key.jpg"
    raw.parent.mkdir(parents=True, exist_ok=True)
    key.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"raw")
    key.write_bytes(b"jpg")
    now = datetime.now(UTC).isoformat()
    with connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, folder_path, created_at) VALUES (?, ?, ?)",
            (session_id, str(tmp_path), now),
        )
        conn.execute(
            """
            INSERT INTO video_segments (id, session_id, camera, starts_at, path, created_at)
            VALUES (?, ?, 'front', ?, ?, ?)
            """,
            (segment_id, session_id, now, str(source), now),
        )
        conn.execute(
            """
            INSERT INTO events (
              id, session_id, segment_id, camera, track_id, vehicle_type,
              start_s, end_s, key_s, lane_change_score, turn_signal_score,
              confidence, reason_labels, raw_clip_path, key_frame_path, created_at
            ) VALUES (?, ?, ?, 'front', 1, 'car', 1, 5, 3, 0.9, 0, 0.9, ?, ?, ?, ?)
            """,
            (
                event_id,
                session_id,
                segment_id,
                json.dumps(["lane_change_candidate"], ensure_ascii=False),
                str(raw),
                str(key),
                now,
            ),
        )
    return TestClient(app), event_id, source


def test_confirm_keeps_event_id(monkeypatch, tmp_path: Path) -> None:
    client, event_id, _source = _seed_event(tmp_path, monkeypatch)
    review = client.patch(
        f"/api/events/{event_id}/review",
        json={"review_status": "confirmed", "location": "路段", "note": "", "plate": ""},
    )
    assert review.status_code == 200
    assert review.json()["id"] == event_id
    assert review.json()["export"]["id"] != event_id


def test_media_source_rejects_unregistered_mp4(monkeypatch, tmp_path: Path) -> None:
    client, _event_id, source = _seed_event(tmp_path, monkeypatch)
    stranger = tmp_path / "secret.mp4"
    stranger.write_bytes(b"not-registered")
    denied = client.get("/api/media/source", params={"path": str(stranger)})
    allowed = client.get("/api/media/source", params={"path": str(source)})
    assert denied.status_code == 403
    assert allowed.status_code == 200


def test_analyze_rejects_model_paths(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))
    init_db()
    (tmp_path / "2026-05-25_18-30-02-front.mp4").write_bytes(b"fake")
    client = TestClient(app)
    imported = client.post("/api/import", json={"folder_path": str(tmp_path)})
    session_id = imported.json()["session"]["id"]
    response = client.post(
        "/api/analyze",
        json={"session_id": session_id, "model_name": "../secret.pt"},
    )
    assert response.status_code == 422


def test_reanalyze_keeps_confirmed_review(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))
    init_db()
    (tmp_path / "2026-05-25_18-30-02-front.mp4").write_bytes(b"fake")

    def fake_analyze(*_args, **_kwargs) -> SegmentAnalysis:
        return SegmentAnalysis(
            events=[
                EventCandidate(
                    track_id=1,
                    vehicle_type="car",
                    start_s=1.0,
                    end_s=4.0,
                    key_s=2.0,
                    lane_change_score=0.8,
                    turn_signal_score=0.0,
                    confidence=0.8,
                    reason_labels=["lane_change_candidate", "turn_signal_not_observed"],
                )
            ],
            warnings=[],
        )

    monkeypatch.setattr("backend.app.main.analyze_segment", fake_analyze)
    client = TestClient(app)
    imported = client.post("/api/import", json={"folder_path": str(tmp_path)})
    session_id = imported.json()["session"]["id"]
    client.post("/api/analyze", json={"session_id": session_id})
    event = client.get("/api/events", params={"session_id": session_id}).json()[0]
    client.patch(
        f"/api/events/{event['id']}/review",
        json={
            "review_status": "confirmed",
            "location": "保留路段",
            "note": "保留",
            "plate": "KEEP1",
        },
    )
    client.post("/api/analyze", json={"session_id": session_id})
    events = client.get("/api/events", params={"session_id": session_id}).json()
    confirmed = [item for item in events if item["id"] == event["id"]]
    pending = [item for item in events if item["review_status"] == "pending"]
    assert len(confirmed) == 1
    assert confirmed[0]["review_status"] == "confirmed"
    assert confirmed[0]["location"] == "保留路段"
    assert confirmed[0]["plate"] == "KEEP1"
    assert len(pending) == 1
    assert pending[0]["id"] != event["id"]


def test_second_analyze_returns_409_while_job_active(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))
    init_db()
    (tmp_path / "2026-05-25_18-30-02-front.mp4").write_bytes(b"fake")
    client = TestClient(app)
    imported = client.post("/api/import", json={"folder_path": str(tmp_path)})
    session_id = imported.json()["session"]["id"]
    now = datetime.now(UTC).isoformat()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO analysis_jobs (
              id, session_id, status, progress, message, model_name,
              sample_rate_fps, created_at, updated_at
            ) VALUES (?, ?, 'running', 0.2, 'busy', 'yolo26s.pt', 5, ?, ?)
            """,
            (new_id(), session_id, now, now),
        )
    response = client.post("/api/analyze", json={"session_id": session_id})
    assert response.status_code == 409


def test_missing_source_with_history_does_not_fail_later_clips(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))
    init_db()
    old = tmp_path / "2026-05-25_18-30-02-front.mp4"
    new = tmp_path / "2026-05-25_18-31-02-front.mp4"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    analyzed: list[str] = []

    def fake_analyze(_segment_id, video_path, **_kwargs) -> SegmentAnalysis:
        analyzed.append(Path(video_path).name)
        return SegmentAnalysis(events=[], warnings=[])

    monkeypatch.setattr("backend.app.main.analyze_segment", fake_analyze)
    client = TestClient(app)
    imported = client.post("/api/import", json={"folder_path": str(tmp_path)})
    session_id = imported.json()["session"]["id"]
    client.post("/api/analyze", json={"session_id": session_id})
    events_before = client.get("/api/events", params={"session_id": session_id}).json()
    # Seed a historical event on the old clip, then rotate the file away.
    now = datetime.now(UTC).isoformat()
    with connect() as conn:
        old_segment = conn.execute(
            "SELECT id FROM video_segments WHERE path = ?",
            (str(old.resolve()),),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO events (
              id, session_id, segment_id, camera, track_id, vehicle_type,
              start_s, end_s, key_s, lane_change_score, turn_signal_score,
              confidence, reason_labels, created_at, review_status, location
            ) VALUES (?, ?, ?, 'front', 3, 'car', 1, 4, 2, 0.8, 0, 0.8, ?, ?, 'confirmed', '旧路段')
            """,
            (
                new_id(),
                session_id,
                old_segment["id"],
                json.dumps(["lane_change_candidate"]),
                now,
            ),
        )
    old.unlink()
    client.post("/api/import", json={"folder_path": str(tmp_path)})
    analyzed.clear()
    created = client.post("/api/analyze", json={"session_id": session_id})
    job = client.get(f"/api/jobs/{created.json()['id']}")
    events = client.get("/api/events", params={"session_id": session_id}).json()

    assert job.json()["status"] == "completed", job.json()["message"]
    assert "2026-05-25_18-31-02-front.mp4" in analyzed
    assert "2026-05-25_18-30-02-front.mp4" not in analyzed
    assert any(item["location"] == "旧路段" for item in events)
    assert events_before == []

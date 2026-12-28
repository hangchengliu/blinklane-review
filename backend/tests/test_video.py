from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from backend.app.video import extract_raw_clip
from backend.tests.synthetic import write_moving_car_clip


def test_extract_raw_clip_falls_back_when_ffmpeg_fails(monkeypatch, tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_moving_car_clip(source)
    out_path = tmp_path / "clip.mp4"
    monkeypatch.setattr("backend.app.video.ffmpeg_available", lambda: True)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr("backend.app.video.subprocess.run", boom)
    extract_raw_clip(source, 0.2, 1.2, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_extract_raw_clip_with_real_ffmpeg(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_moving_car_clip(source)
    out_path = tmp_path / "clip.mp4"
    extract_raw_clip(source, 0.2, 1.2, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0

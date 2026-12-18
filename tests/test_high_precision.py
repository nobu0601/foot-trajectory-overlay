"""Regression tests for the offline, resumable high-precision path."""

from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")
if sys.platform != "linux":
    pytest.skip("high precision requires Linux", allow_module_level=True)

from foot_overlay.high_precision import pipeline  # noqa: E402
from foot_overlay.high_precision.adapters import Detection, Observation, build_tracker  # noqa: E402
from foot_overlay.high_precision.compare import score  # noqa: E402
from foot_overlay.high_precision.config import Model, Settings, load_settings  # noqa: E402
from foot_overlay.high_precision.video import VideoFrame, VideoInfo, read_video, write_video  # noqa: E402
from foot_overlay.session import Session  # noqa: E402


def clip(path: Path, timestamps: tuple[int, ...] = (0, 40, 80, 120, 160, 200)) -> Path:
    info = VideoInfo(161, 119, Fraction(25), Fraction(1, 1000), len(timestamps))
    with write_video(path, info) as writer:
        for index, pts in enumerate(timestamps):
            duration = timestamps[index + 1] - pts if index + 1 < len(timestamps) else 40
            pixels = np.full((119, 161, 3), index * 30, dtype=np.uint8)
            writer.add(VideoFrame(index, pts, duration, pixels))
    return path


@pytest.fixture
def offline_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    # Applying seccomp to the pytest process is irreversible. Its behavior is tested in a child.
    monkeypatch.setattr(pipeline, "configure_runtime", lambda work: None)


def test_vfr_exit_session_and_metrics(tmp_path: Path, offline_stub: None) -> None:
    pytest.importorskip("trackeval")
    video = clip(tmp_path / "odd.mp4", (0, 40, 110, 155, 215, 240))
    predictions = tmp_path / "predictions.txt"
    # Same raw ID disappears once, then touches the left edge and re-enters.
    predictions.write_text("1,7,21,11,20,50,0.9,-1,-1,-1\n"
                           "3,7,31,11,20,50,0.8,-1,-1,-1\n"
                           "4,7,1,11,20,50,0.8,-1,-1,-1\n"
                           "5,7,61,11,20,50,0.9,-1,-1,-1\n", encoding="utf-8")
    settings = Settings("cpu", None, None, Model("mot_file", {"predictions": predictions}, {}), smooth=1)
    directory = tmp_path / "result"
    meta = pipeline.analyze(video, directory, settings)
    assert meta["frames"] == 6
    assert meta["output_timing"] == "source_pts"
    assert meta["results"] == {"track_ids": 2, "raw_observations": 4, "frames_with_tracks": 4,
                               "measured_points": 3, "interpolated_points": 1, "suspect_tracks": 0}
    data = json.loads((directory / "trajectory.json").read_text())
    first = data["tracks"]["1"]
    assert first["exit_reason"] == "edge"
    assert [row["source"] for row in first["points"]] == ["measured", "interpolated", "measured"]
    assert first["points"][1]["x"] == pytest.approx(30 + 10 * 40 / 110)
    assert first["points"][1]["measured_xy"] is None
    assert first["points"][2]["measured_xy"] == [40.0, 60.0]
    session = Session(directory)
    assert sorted(session.tracks) == [1, 2]
    original_csv = (directory / "tracks.csv").read_bytes()
    session.grid = 42
    session.save()
    pipeline.analyze(video, directory, settings)
    assert Session(directory).grid == 42
    assert (directory / "tracks.csv").read_bytes() == original_csv
    with read_video(video) as (src, left), read_video(directory / "tracked_video.mp4") as (dst, right):
        assert (src.width, src.height) == (dst.width, dst.height) == (161, 119)
        assert src.rate == dst.rate
        assert [f.pts * src.time_base for f in left] == [f.pts * dst.time_base for f in right]
    gt = tmp_path / "gt.txt"
    with gt.open("w", newline="") as output:
        writer = csv.writer(output)
        for line in predictions.read_text().splitlines():
            writer.writerow(line.split(",")[:6] + ["1", "1", "1"])
    metrics = score(directory, 6, gt, detector=False)
    assert metrics["detection"] is None
    assert metrics["raw"]["HOTA"] == pytest.approx(1.0)
    assert metrics["raw"]["IDSW"] == 0
    assert metrics["corrected"]["FN50"] == 1


def test_resume_replays_detection_cache_and_rejects_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             offline_stub: None) -> None:
    video = clip(tmp_path / "resume.mp4")
    seen: list[int] = []
    closed = 0
    interrupt = True

    class Detector:
        def detect(self, image):
            pixels = int(image[0, 0, 0])
            seen.append(pixels)
            if interrupt and len(seen) == 3:
                raise RuntimeError("simulated detector interruption")
            return [Detection((20, 15, 45, 66), 0.9)]

        def close(self) -> None:
            nonlocal closed
            closed += 1

    class Tracker:
        def __init__(self):
            self.index = 0

        def update(self, image, detections):
            self.index += 1
            return [Observation(self.index // 3 + 1, det.box, det.score) for det in detections]

    monkeypatch.setattr(pipeline, "build_detector", lambda *args: Detector())
    monkeypatch.setattr(pipeline, "build_tracker", lambda *args: Tracker())
    settings = Settings("cpu", Model("test.detector:make", {}, {}), Model("test.tracker:make", {}, {}), None,
                        checkpoint_frames=5, outputs=frozenset({"raw_tracks.csv"}))
    result = tmp_path / "checkpoint"
    with pytest.raises(RuntimeError, match="interruption"):
        pipeline.analyze(video, result, settings)
    assert closed == 1
    db_path = result / pipeline.WORK_DIR / pipeline.CHECKPOINT
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT count(*) FROM frames").fetchone() == (2,)
    assert not (result / "meta.json").exists()
    interrupt = False
    seen.clear()
    pipeline.analyze(video, result, settings)
    assert len(seen) == 4
    assert closed == 2
    pipeline.analyze(video, tmp_path / "baseline", settings)
    assert (result / "raw_tracks.csv").read_bytes() == (tmp_path / "baseline/raw_tracks.csv").read_bytes()
    wrong = Settings("cpu", settings.detector, settings.tracker, None, smooth=2)
    with pytest.raises(ValueError, match="前回と異なります"):
        pipeline.analyze(video, result, wrong)


def test_local_weights_required(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[detector]\nbackend="yolo"\n[detector.assets]\nweights="missing.pt"\n'
                      '[tracker]\nbackend="bytetrack"\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_settings(config)


def test_analyze_selects_the_default_mmpedestron_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    from foot_overlay.high_precision import __main__ as cli

    def inspect(args) -> int:
        assert args.config.name == "precision-mmpedestron.toml"
        assert args.config.is_file()
        return 0

    monkeypatch.setattr(cli, "_batch", inspect)
    assert cli.main(["analyze", "person.mp4", "--device", "cpu"]) == 0


def test_analyze_saves_candidates_without_creating_adopted_lines(tmp_path: Path, offline_stub: None) -> None:
    from foot_overlay.high_precision import __main__ as cli

    video = clip(tmp_path / "candidate.mp4")
    (tmp_path / "predictions.txt").write_text("1,1,20,30,20,40,0.9,-1,-1,-1\n", encoding="utf-8")
    config = tmp_path / "mot.toml"
    config.write_text('device = "cpu"\n[end_to_end]\nbackend = "mot_file"\n'
                      '[end_to_end.assets]\npredictions = "predictions.txt"\n', encoding="utf-8")
    output = tmp_path / "output"
    argv = ["analyze", str(video), "-o", str(output), "--config", str(config), "--no-scene",
            "--suggest", "--suggest-mode", "area"]
    assert cli.main(argv) == 0
    result = output / video.stem
    assert json.loads((result / "suggestions.json").read_text(encoding="utf-8")) == {"suggestions": []}
    assert Session(result).suggest_mode == "area"
    assert not (result / "lines.json").exists()
    assert cli.main([*argv, "--restart"]) == 0


def test_network_filter_is_enforced_in_children() -> None:
    code = """
import subprocess, sys
from foot_overlay.high_precision.offline import restrict_network  # noqa: E402
restrict_network()
subprocess.run([sys.executable, '-c', 'import socket; socket.socket(socket.AF_INET)'], check=True)
"""
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert child.returncode != 0
    assert "PermissionError: [Errno 1]" in child.stderr


def test_compact_outputs_reopen_and_keep_adopted_lines(tmp_path: Path, offline_stub: None) -> None:
    from foot_overlay.coord import read_coord
    from foot_overlay.counting import CountLine
    from foot_overlay.high_precision import __main__ as cli

    video = clip(tmp_path / "compact.mp4")
    predictions = tmp_path / "predictions.txt"
    predictions.write_text("1,1,20,30,20,40,0.9,-1,-1,-1\n", encoding="utf-8")
    config = tmp_path / "mot.toml"
    config.write_text('device = "cpu"\n[end_to_end]\nbackend = "mot_file"\n'
                      '[end_to_end.assets]\npredictions = "predictions.txt"\n', encoding="utf-8")
    argv = ["analyze", str(video), "--config", str(config), "--no-scene", "--compact", "--suggest"]
    result = tmp_path / "compact.mp4_precision_compact"
    assert cli.main(argv) == 0
    expected = {".analysis", "tracks.csv", "overlay.png", "compact_Coord.json"}
    assert {path.name for path in result.iterdir()} == expected
    assert not list(result.rglob("checkpoint.sqlite3*"))
    session = Session(result)
    assert not (session.suspect_settings.jump_on or session.suspect_settings.zigzag_on
                or session.suspect_settings.offpath_on)
    assert session.add_line(CountLine(50, 0, 50, 118))
    session.save()
    assert Session(result).lines == session.lines
    exported, _, _ = read_coord(result / "compact_Coord.json", session.width, session.height)
    assert exported[0].p1.tolist() == [50, 0]
    assert cli.main(argv) == 0
    assert Session(result).lines == session.lines
    assert {path.name for path in result.iterdir()} == expected
    assert not list(result.rglob("checkpoint.sqlite3*"))

def test_millisecond_container_retains_fractional_cfr(tmp_path: Path, offline_stub: None) -> None:
    video = tmp_path / "quantized.mkv"
    rate = Fraction(30000, 1001)
    info = VideoInfo(182, 120, rate, Fraction(1, 1000), 8)
    with write_video(video, info) as writer:
        for index in range(info.declared_frames):
            pts = round(index / rate / info.time_base)
            pixels = np.zeros((120, 182, 3), dtype=np.uint8)
            writer.add(VideoFrame(index, pts, 33, pixels))
    mot = tmp_path / "empty.txt"
    mot.touch()
    result = tmp_path / "cfr"
    settings = Settings("cpu", None, None, Model("mot_file", {"predictions": mot}, {}))
    meta = pipeline.analyze(video, result, settings)
    assert meta["fps_fraction"] == str(rate)
    assert meta["output_timing"] == "nominal_cfr"
    with read_video(result / "tracked_video.mp4") as (actual, frames):
        assert actual.rate == rate
        assert [row.pts * actual.time_base for row in frames] == [n / rate for n in range(8)]


@pytest.mark.parametrize("backend", ("tracktrack", "ocsort", "deepocsort"))
def test_new_associations_keep_real_detection_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       backend: str) -> None:
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    pytest.importorskip("ultralytics")
    tracker = build_tracker(Model(backend, {}, {}), "cpu", 30.0)
    frame = np.zeros((100, 150, 3), dtype=np.uint8)
    tracks = {}
    for index in range(4):
        x = float(10 + index)
        detections = [
            Detection((100.0, 10.0, 120.0, 50.0), 0.02),
            Detection((x, 15.0, x + 22, 60.0), 0.91),
        ]
        output = tracker.update(frame, detections)
        assert len(output) == 1
        assert output[0].box == detections[1].box
        tracks[output[0].identity] = index
    assert len(tracks) == 1

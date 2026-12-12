"""Run a resumable analysis. Only complete frames are committed to the checkpoint."""

from __future__ import annotations

import sys
import json
import logging
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from itertools import chain
from pathlib import Path
from typing import Any

from ..tracking import edge_margin, foot_outside_frame
from . import journal
from .adapters import (Detection, Observation, build_detector, build_end_to_end, build_tracker, clip_box)
from .config import OUTPUTS, Settings, describe, local_file, probability, sha256
from .offline import configure_runtime
from .outputs import export
from .trajectory import build_trajectories
from .video import VideoFrame, VideoInfo, read_video

APP_FORMAT = 2
WORK_DIR = ".analysis"
CHECKPOINT = "checkpoint.sqlite3"
PUBLISH_MARKER = "publishing"


@contextmanager
def _job(directory: Path) -> Iterator[logging.Logger]:
    directory.mkdir(parents=True, exist_ok=True)
    work = directory / WORK_DIR
    work.mkdir(exist_ok=True)
    configure_runtime(work)
    with (work / "lock").open("a") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"別のプロセスがこの出力先を使用しています: {directory}") from exc
        logger = logging.getLogger(f"foot_overlay.high_precision.{directory}")
        logger.propagate = False
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(directory / "analysis.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        try:
            yield logger
        except BaseException:
            logger.exception("解析中断")
            raise
        finally:
            logger.removeHandler(handler)
            handler.close()


def _observations(observations: list[Observation], info: VideoInfo) -> list[tuple[Observation, bool]]:
    size = (info.width, info.height)
    rows = []
    seen = set()
    for obs in observations:
        if type(obs.identity) is not int or obs.identity < 1 or obs.identity in seen:
            raise ValueError(f"追跡器から不正または重複したIDが返りました: {obs.identity}")
        seen.add(obs.identity)
        probability(obs.score, "tracking score")
        if box := clip_box(obs.box, *size):
            edge = foot_outside_frame(*box, *size) or box[3] <= edge_margin(*size)
            rows.append((Observation(obs.identity, box, float(obs.score)), edge))
    return sorted(rows, key=lambda row: row[0].identity)


def infer(db: sqlite3.Connection, video: Path, work: Path, info: VideoInfo, frames: Iterator[VideoFrame],
          settings: Settings, logger: logging.Logger) -> int:
    saved = journal.complete_frames(db)
    if journal.get(db, "inference_complete") == "yes":
        logger.info("推論済み %d フレームを再利用", saved)
        return saved
    if saved:
        logger.info("保存済み %d フレームから追跡状態を復元", saved)
    count = 0
    with ExitStack() as stack:
        sequence = None
        if settings.end_to_end is not None:
            sequence = stack.enter_context(build_end_to_end(settings.end_to_end, settings.device).open(video, work))
        else:
            assert settings.detector is not None and settings.tracker is not None
            detector = build_detector(settings.detector, settings.device)
            if callable(close := getattr(detector, "close", None)):
                stack.callback(close)
            tracker = build_tracker(settings.tracker, settings.device, float(info.rate))

        for frame in frames:
            detections: list[Detection] = []
            if sequence is not None:
                observations = sequence.update(frame.image, frame.index)
            else:
                if frame.index < saved:
                    detections = journal.replay_detections(db, frame.index)
                else:
                    for det in detector.detect(frame.image):
                        score = probability(det.score, "detection score")
                        if box := clip_box(det.box, info.width, info.height):
                            detections.append(Detection(box, score))
                observations = tracker.update(frame.image, detections)
            normalized = _observations(observations, info)
            if frame.index < saved:
                journal.verify_replay(db, frame, normalized)
            else:
                # The savepoint prevents a failing frame from being committed with the preceding batch.
                if not db.in_transaction:
                    db.execute("BEGIN")
                db.execute("SAVEPOINT frame")
                try:
                    journal.save_frame(db, frame, detections, normalized)
                    db.execute("RELEASE frame")
                except BaseException:
                    db.execute("ROLLBACK TO frame")
                    db.execute("RELEASE frame")
                    raise
            count = frame.index + 1
            if count % settings.checkpoint_frames == 0:
                db.commit()
                if count > saved:
                    logger.info("解析済み %d フレーム", count)
        if count < saved:
            raise RuntimeError("保存済みチェックポイントより動画が短くなっています")
        if sequence is not None:
            sequence.finish(count)
    db.execute("INSERT OR REPLACE INTO settings VALUES ('inference_complete','yes')")
    return count


def _guard_destination(directory: Path, work: Path, restart: bool) -> None:
    meta = directory / "meta.json"
    if meta.exists():
        prior = json.loads(meta.read_text(encoding="utf-8"))
        if not prior.get("high_precision"):
            raise ValueError(f"既存の解析セッションを上書きできません: {directory}")
        if restart and (directory / "lines.json").exists():
            raise ValueError("編集済みのセッションです。--restart には別の出力先を指定してください")
    elif (directory / "tracks.csv").exists() and not (work / PUBLISH_MARKER).is_file():
        raise ValueError(f"既存の tracks.csv があるため別の出力先を指定してください: {directory}")
    if restart:
        (work / "mot-output.txt").unlink(missing_ok=True)
        for suffix in ("-wal", "-shm", ""):
            (work / (CHECKPOINT + suffix)).unlink(missing_ok=True)


def analyze(video: Path, directory: Path, settings: Settings, *, restart: bool = False,
            configuration_metadata: dict[str, Any] | None = None, compact_output: Path | None = None) -> dict[str, Any]:
    started = time.monotonic()
    video = local_file(video)
    directory = directory.resolve()
    work = directory / WORK_DIR
    with _job(directory) as logger:
        _guard_destination(directory, work, restart)
        configuration = configuration_metadata if configuration_metadata is not None else describe(settings)
        fingerprint = {"format": APP_FORMAT, "video_sha256": sha256(video), "configuration": configuration}
        logger.info("解析開始 %s %s", video.name, json.dumps(configuration, ensure_ascii=False))
        if compact_output is not None and not restart and (compact_output / "tracks.csv").is_file():
            prior = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            if not all(prior.get(key) == value for key, value in fingerprint.items()):
                raise ValueError("動画または解析設定が変更されています。新しい出力先を指定してください")
            return prior
        with closing(journal.connect(work / CHECKPOINT, fingerprint)) as db, read_video(video) as (info, frames):
            previous = None
            meta_path = directory / "meta.json"
            if not restart and meta_path.is_file() and journal.get(db, "inference_complete") == "yes":
                current = json.loads(meta_path.read_text(encoding="utf-8"))
                if all(current.get(key) == value for key, value in fingerprint.items()):
                    previous = current
                    required = settings.outputs | {"first_frame.png", "tracks.csv"}
                    if not settings.detector:
                        required -= {"detections.csv"}
                    if not (work / PUBLISH_MARKER).exists() and all((directory / name).is_file() for name in required):
                        logger.info("保存済みの解析結果を再利用")
                        return previous
            first = next(frames)
            image = first.image.copy()
            try:
                count = infer(db, video, work, info, chain((first,), frames), settings, logger)
            finally:
                # Completed frames can be retained after errors and keyboard interrupts.
                db.commit()
            build_trajectories(db, info, settings)
            frames_with_tracks, observed_rows = db.execute("SELECT count(DISTINCT frame),count(*) FROM raw").fetchone()
            tracks, measured, interpolated, suspects = db.execute(
                "SELECT count(*),coalesce(sum(measured),0),coalesce(sum(interpolated),0),"
                "coalesce(sum(suspects != '[]'),0) FROM summaries").fetchone()
            final_pts, duration = db.execute("SELECT pts,duration FROM frames WHERE frame=?", (count - 1,)).fetchone()
            # A container such as MKV can round every CFR timestamp to milliseconds.
            # Snap that sequence to the nominal cadence while retaining genuine VFR timestamps.
            ticks_per_frame = float(1 / (info.rate * info.time_base))
            tolerance = min(1.000001, ticks_per_frame / 10)
            irregular = db.execute("SELECT 1 FROM frames WHERE abs(pts-frame*?) > ? LIMIT 1",
                                   (ticks_per_frame, tolerance)).fetchone()
            constant_rate = irregular is None and abs(duration - ticks_per_frame) <= tolerance
            meta = {
                "high_precision": APP_FORMAT, "video": video.name, "width": info.width, "height": info.height,
                "fps": float(info.rate), "fps_fraction": str(info.rate), "time_base": str(info.time_base),
                "duration_sec": float((final_pts + duration) * info.time_base), "frames": count,
                "output_timing": "nominal_cfr" if constant_rate else "source_pts",
                "smooth": 1, "min_points": 1, "view": settings.view, "stitch": {"on": False},
                "tracks_preprocessed": True, **fingerprint,
                "results": {"track_ids": tracks, "raw_observations": observed_rows,
                            "frames_with_tracks": frames_with_tracks, "measured_points": measured,
                            "interpolated_points": interpolated, "suspect_tracks": suspects},
            }
            with tempfile.TemporaryDirectory(prefix="export-", dir=work) as name:
                stage = Path(name)
                export(stage, video, db, info, image, settings, constant_rate=constant_rate)
                meta["elapsed_sec"] = round(time.monotonic() - started, 3)
                (stage / "meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
                )
                pending = work / PUBLISH_MARKER
                recovering = pending.is_file()
                pending.touch()
                for result in sorted(stage.iterdir()):
                    target = directory / result.name
                    if result.name != "meta.json" and (previous is None or recovering or not target.is_file()):
                        result.replace(target)
                if previous is None:
                    if restart and meta_path.is_file():
                        prior = json.loads(meta_path.read_text(encoding="utf-8"))
                        old_files = set(prior.get("configuration", {}).get("output", {}).get("files", ()))
                        for name in (old_files & OUTPUTS) - settings.outputs:
                            (directory / name).unlink(missing_ok=True)
                    (stage / "meta.json").replace(meta_path)
                else:
                    meta = previous
                pending.unlink()
        logger.info("解析完了 %d フレーム、%d ID", count, tracks)
    return meta

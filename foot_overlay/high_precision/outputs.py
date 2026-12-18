"""Stream analysis artifacts from SQLite using the existing CSV and overlay formats."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import cv2

from ..drawing import color_for_id, default_line_width, draw_overlay_stream
from ..export import save_image, save_track_rows
from ..tracking import TrackPoint, foot_point
from .adapters import Frame
from .config import Settings
from .video import VideoInfo, read_video, write_video

SUMMARY_HEADER = ("track_id", "raw_id", "first_frame", "last_frame", "measured_points", "interpolated_points",
                  "exit_reason", "suspect_reasons")
IDENTITIES = "SELECT id,raw_id,first_frame,last_frame,measured,interpolated,exit_reason,suspects FROM summaries ORDER BY id"


def _csv(path: Path, header: tuple[str, ...], rows: Iterator[tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as destination:
        writer = csv.writer(destination)
        writer.writerow(header)
        writer.writerows(rows)


def _json(path: Path, db: sqlite3.Connection, info: VideoInfo) -> None:
    with path.open("w", encoding="utf-8") as destination:
        destination.write('{"schema_version":1,"frame_index_base":0,"tracks":{')
        for index, row in enumerate(db.execute(IDENTITIES)):
            tid, *data = row
            metadata = dict(zip(SUMMARY_HEADER[1:], data, strict=True))
            metadata["suspect_reasons"] = json.loads(metadata["suspect_reasons"])
            prefix = "," if index else ""
            destination.write(f'{prefix}"{tid}":' + json.dumps(metadata, ensure_ascii=False)[:-1] + ',"points":[')
            points = db.execute("SELECT c.frame,f.pts,c.x,c.y,c.mx,c.my,c.score FROM corrected c "
                                "JOIN frames f USING(frame) WHERE c.id=? ORDER BY c.frame", (tid,))
            for index, (frame, pts, x, y, mx, my, score) in enumerate(points):
                if index:
                    destination.write(",")
                json.dump({"frame": frame, "time_sec": float(pts * info.time_base), "x": x, "y": y,
                           "source": "interpolated" if mx is None else "measured",
                           "measured_xy": None if mx is None else [mx, my], "score": score}, destination,
                          allow_nan=False, separators=(",", ":"))
            destination.write("]}")
        destination.write("}}\n")


def _overlay_tracks(db: sqlite3.Connection) -> Iterator[tuple[int, list[TrackPoint], bool]]:
    for identity, *_, suspects in db.execute(IDENTITIES):
        points = [TrackPoint(f, x, y) for f, x, y in db.execute(
            "SELECT frame,x,y FROM corrected WHERE id=? ORDER BY frame", (identity,))]
        yield identity, points, bool(json.loads(suspects))


def _mot(path: Path, rows: Iterator[tuple]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        for frame, identity, x1, y1, x2, y2, score in rows:
            writer.writerow((frame + 1, identity, x1 + 1, y1 + 1, x2 - x1, y2 - y1, score, -1, -1, -1))


def _render_video(video: Path, path: Path, db: sqlite3.Connection, info: VideoInfo,
                  settings: Settings, constant_rate: bool) -> None:
    width = settings.view.get("line_width") or default_line_width(info.width, info.height)
    trails: dict[int, deque[tuple[float, tuple[int, int]]]] = {}
    with read_video(video) as (_, frames), write_video(path, info, constant_rate=constant_rate) as writer:
        for item in frames:
            frame = item.image
            now = float(item.pts * info.time_base)
            positions = db.execute("SELECT id,x,y,mx FROM corrected WHERE frame=? ORDER BY id", (item.index,))
            for tid, x, y, measured in positions:
                point = (round(x), round(y))
                trail = trails.setdefault(tid, deque())
                trail.append((now, point))
                if measured is None:
                    cv2.circle(frame, point, max(2, width + 1), color_for_id(tid), 1, cv2.LINE_AA)
            for tid in list(trails):
                trail = trails[tid]
                while trail and now - trail[0][0] > settings.trail_sec:
                    trail.popleft()
                if not trail:
                    del trails[tid]
                    continue
                color = color_for_id(tid)
                start = trail[0][1]
                for _, end in trail:
                    cv2.line(frame, start, end, color, width, cv2.LINE_AA)
                    start = end
            boxes = db.execute("SELECT r.id,c.id,r.x1,r.y1,r.x2,r.y2 FROM raw r "
                               "LEFT JOIN corrected c ON r.frame=c.frame AND r.id=c.raw_id WHERE r.frame=? ORDER BY r.id",
                               (item.index,))
            for raw, tid, x1, y1, x2, y2 in boxes:
                color = color_for_id(tid) if tid is not None else (150, 150, 150)
                corner = (round(x1), round(y1))
                cv2.rectangle(frame, corner, (round(x2), round(y2)), color, width, cv2.LINE_AA)
                if settings.view.get("show_ids", True):
                    cv2.putText(frame, str(tid) if tid is not None else f"raw:{raw}",
                                (corner[0], max(14, corner[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color,
                                max(1, width), cv2.LINE_AA)
            writer.add(item)


def export(stage: Path, video: Path, db: sqlite3.Connection, info: VideoInfo,
           first: Frame, settings: Settings, *, constant_rate: bool) -> None:
    save_image(stage / "first_frame.png", first)
    rows = db.execute("SELECT c.id,c.frame,f.pts,c.x,c.y FROM corrected c JOIN frames f USING(frame) ORDER BY c.id,c.frame")
    save_track_rows(stage / "tracks.csv", ((tid, TrackPoint(frame, x, y), float(pts * info.time_base))
                                         for tid, frame, pts, x, y in rows))
    if "trajectory.json" in settings.outputs:
        _json(stage / "trajectory.json", db, info)
    if "summary.csv" in settings.outputs:
        _csv(stage / "summary.csv", SUMMARY_HEADER, db.execute(IDENTITIES))
    if "overlay.png" in settings.outputs:
        overlay = draw_overlay_stream(first, _overlay_tracks(db), **settings.view)
        save_image(stage / "overlay.png", overlay)
    if "tracks_mot.txt" in settings.outputs:
        _mot(stage / "tracks_mot.txt", db.execute(
            "SELECT frame,id,x1,y1,x2,y2,score FROM corrected WHERE raw_id IS NOT NULL ORDER BY frame,id"))
    if "raw_mot.txt" in settings.outputs:
        _mot(stage / "raw_mot.txt", db.execute("SELECT frame,id,x1,y1,x2,y2,score FROM raw ORDER BY frame,id"))
    if "raw_tracks.csv" in settings.outputs:
        raw = db.execute("SELECT r.id,r.frame,f.pts,r.x1,r.y1,r.x2,r.y2,r.score,r.edge FROM raw r "
                         "JOIN frames f USING(frame) ORDER BY r.frame,r.id")
        _csv(stage / "raw_tracks.csv", ("track_id", "frame", "time_sec", "x1", "y1", "x2", "y2",
                                      "score", "edge", "foot_x", "foot_y"),
             ((tid, frame, float(pts * info.time_base), x1, y1, x2, y2, score, edge, *foot_point(x1, y1, x2, y2))
              for tid, frame, pts, x1, y1, x2, y2, score, edge in raw))
    if "detections.csv" in settings.outputs and settings.detector:
        _csv(stage / "detections.csv", ("frame", "detection_index", "x1", "y1", "x2", "y2", "score"),
             db.execute("SELECT frame,idx,x1,y1,x2,y2,score FROM detections ORDER BY frame,idx"))
    if "tracked_video.mp4" in settings.outputs:
        _render_video(video, stage / "tracked_video.mp4", db, info, settings, constant_rate)

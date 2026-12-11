"""Segment raw IDs at exits and unsafe gaps, then interpolate and smooth visible feet."""

from __future__ import annotations

import itertools
import json
import math
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ..drawing import smooth
from ..stitch import fill_gaps
from ..suspects import SuspectSettings, find_suspects
from ..tracking import TrackPoint, foot_point
from .adapters import Box
from .config import Settings
from .video import VideoInfo


@dataclass(frozen=True)
class Measured:
    point: TrackPoint
    box: Box
    score: float
    seconds: float


def build_trajectories(db: sqlite3.Connection, info: VideoInfo, settings: Settings) -> None:
    max_gap_sec = settings.max_gap_sec
    period = float(1 / info.rate)
    max_jump = settings.gap_jump_ratio * max(info.width, info.height)
    next_id = itertools.count(1)
    last_frame = int(db.execute("SELECT max(frame) FROM frames").fetchone()[0])
    rows = db.execute("SELECT r.id,r.frame,r.x1,r.y1,r.x2,r.y2,r.score,r.edge,f.pts FROM raw r "
                      "JOIN frames f USING(frame) ORDER BY r.id,r.frame")
    with db:
        db.execute("DELETE FROM corrected")
        db.execute("DELETE FROM summaries")
        for raw_id, group in itertools.groupby(rows, key=lambda row: row[0]):
            segment: list[Measured] = []
            for _, index, x1, y1, x2, y2, score, edge, pts in group:
                if edge:
                    _save(db, next_id, raw_id, segment, "edge", info, settings)
                    segment = []
                    continue
                box = (x1, y1, x2, y2)
                x, y = foot_point(*box)
                point = TrackPoint(index, x, y)
                seconds = float(pts * info.time_base)
                if segment:
                    last = segment[-1]
                    gap = index - last.point.frame
                    distance = math.hypot(x - last.point.x, y - last.point.y)
                    if gap > 1 and (seconds - last.seconds - period > max_gap_sec + 1e-9 or distance > max_jump):
                        _save(db, next_id, raw_id, segment, "gap", info, settings)
                        segment = []
                segment.append(Measured(point, box, score, seconds))
            _save(db, next_id, raw_id, segment, "end" if segment and
                  segment[-1].point.frame == last_frame else "lost", info, settings)


def _save(db: sqlite3.Connection, ids: itertools.count, raw_id: int, segment: list[Measured],
          reason: str, info: VideoInfo, settings: Settings) -> None:
    if len(segment) < settings.min_points:
        return
    identity = next(ids)
    measured = {obs.point.frame: obs for obs in segment}
    points = [obs.point for obs in segment]
    # Every remaining gap passed the time and spatial tests above. Reuse interpolation
    # from the legacy session for CFR; timestamp-weight the same interpolation on VFR.
    filled = fill_gaps(points, points[-1].frame - points[0].frame)
    if len(filled) != len(points):
        stamps = db.execute("SELECT frame,pts FROM frames WHERE frame BETWEEN ? AND ? ORDER BY frame",
                            (points[0].frame, points[-1].frame))
        pairs = itertools.pairwise(segment)
        before, after = next(pairs)
        for point, (index, pts) in zip(filled, stamps, strict=True):
            if index in measured:
                continue
            while index > after.point.frame:
                before, after = next(pairs)
            share = (float(pts * info.time_base) - before.seconds) / (after.seconds - before.seconds)
            point.x = before.point.x + share * (after.point.x - before.point.x)
            point.y = before.point.y + share * (after.point.y - before.point.y)
    xy = smooth(filled, settings.smooth)
    # Use unsmoothed measured points for suspect detection, so smoothing cannot hide a jump.
    reasons = find_suspects({identity: np.array([(point.x, point.y) for point in points])},
                            info.width, info.height, float(info.rate), SuspectSettings(offpath_on=False))
    db.execute("INSERT INTO summaries VALUES (?,?,?,?,?,?,?,?)",
               (identity, raw_id, points[0].frame, points[-1].frame, len(points),
                len(filled) - len(points), reason, json.dumps(reasons.get(identity, []))))
    def rows() -> Iterator[tuple]:
        for point, (x, y) in zip(filled, xy, strict=True):
            obs = measured.get(point.frame)
            observation = (obs.point.x, obs.point.y, raw_id, *obs.box, obs.score) if obs else (None,) * 8
            yield identity, point.frame, float(x), float(y), *observation

    db.executemany("INSERT INTO corrected VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows())

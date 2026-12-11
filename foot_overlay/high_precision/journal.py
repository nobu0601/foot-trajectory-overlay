"""Transactional, disk-backed inference checkpoints and derived trajectory storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .adapters import Detection, Observation
from .video import VideoFrame

SCHEMA_VERSION = 1
DDL = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS frames(frame INTEGER PRIMARY KEY, pts INTEGER NOT NULL, duration INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS detections(frame INTEGER, idx INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    score REAL, PRIMARY KEY(frame,idx)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS raw(frame INTEGER, id INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, score REAL, edge INTEGER,
    PRIMARY KEY(frame,id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS raw_id ON raw(id,frame);
CREATE TABLE IF NOT EXISTS corrected(id INTEGER, frame INTEGER, x REAL, y REAL, mx REAL, my REAL, raw_id INTEGER,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL, score REAL, PRIMARY KEY(id,frame)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS corrected_frame ON corrected(frame,id);
CREATE TABLE IF NOT EXISTS summaries(id INTEGER PRIMARY KEY, raw_id INTEGER, first_frame INTEGER, last_frame INTEGER,
    measured INTEGER, interpolated INTEGER, exit_reason TEXT, suspects TEXT);
"""


def connect(path: Path, fingerprint: dict[str, Any]) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript(DDL)
        expected = json.dumps({"schema": SCHEMA_VERSION, **fingerprint}, sort_keys=True, allow_nan=False)
        current = get(db, "fingerprint")
        if current is not None and current != expected:
            raise ValueError("動画・設定・重み・実行環境が前回と異なります。別の出力先、または --restart を指定してください")
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES ('fingerprint',?)", (expected,))
        return db
    except BaseException:
        db.close()
        raise


def get(db: sqlite3.Connection, key: str) -> str | None:
    row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return str(row[0]) if row else None


def complete_frames(db: sqlite3.Connection) -> int:
    return int(db.execute("SELECT coalesce(max(frame)+1,0) FROM frames").fetchone()[0])


def save_frame(db: sqlite3.Connection, frame: VideoFrame, detections: list[Detection],
               observations: list[tuple[Observation, bool]]) -> None:
    db.execute("INSERT INTO frames VALUES (?,?,?)", (frame.index, frame.pts, frame.duration))
    db.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?)",
                   ((frame.index, idx, *d.box, d.score) for idx, d in enumerate(detections)))
    db.executemany("INSERT INTO raw VALUES (?,?,?,?,?,?,?,?)",
                   ((frame.index, obs.identity, *obs.box, obs.score, edge) for obs, edge in observations))


def replay_detections(db: sqlite3.Connection, index: int) -> list[Detection]:
    return [Detection((x1, y1, x2, y2), score) for x1, y1, x2, y2, score in db.execute(
        "SELECT x1,y1,x2,y2,score FROM detections WHERE frame=? ORDER BY idx", (index,))]


def verify_replay(db: sqlite3.Connection, frame: VideoFrame, observations: list[tuple[Observation, bool]]) -> None:
    timing = db.execute("SELECT pts,duration FROM frames WHERE frame=?", (frame.index,)).fetchone()
    raw = db.execute("SELECT id,x1,y1,x2,y2,score,edge FROM raw WHERE frame=? ORDER BY id", (frame.index,)).fetchall()
    current = [(obs.identity, *obs.box, obs.score, int(edge)) for obs, edge in observations]
    if timing != (frame.pts, frame.duration) or raw != current:
        raise RuntimeError(f"再生時に追跡結果が変わりました (frame {frame.index})。--restart で再解析してください")

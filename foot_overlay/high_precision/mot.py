"""Import MOTChallenge person tracks or invoke a local sequence model."""

from __future__ import annotations

import csv
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .adapters import Frame, Observation
from .config import Model, number


def mot_rows(path: Path, *, ground_truth: bool = False) -> Iterator[tuple[int, Observation]]:
    """MOTChallenge frame numbers and coordinates are both one-based."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.reader(source), 1):
            if not row:
                continue
            try:
                frame, tid = int(row[0]), int(row[1])
                x, y, w, h, score = map(float, row[2:7])
                if ground_truth:
                    if int(row[7]) != 1 or score == 0:
                        continue
                if frame < 1 or tid < 1 or w <= 0 or h <= 0:
                    raise ValueError("invalid frame, id or extent")
                if not all(float("-inf") < value < float("inf") for value in (x, y, w, h, score)):
                    raise ValueError("non-finite MOT row")
            except (IndexError, ValueError) as exc:
                raise ValueError(f"MOT 形式エラー: {path}:{line}") from exc
            yield frame - 1, Observation(tid, (x - 1, y - 1, x + w - 1, y + h - 1),
                                         1.0 if ground_truth or score == -1 else score)


class MotSequence:
    def __init__(self, db: sqlite3.Connection, path: Path):
        db.execute("CREATE TABLE mot(frame INTEGER, id INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, "
                   "score REAL, PRIMARY KEY(frame,id)) WITHOUT ROWID")
        try:
            db.executemany("INSERT INTO mot VALUES (?,?,?,?,?,?,?)",
                           ((frame, obs.identity, *obs.box, obs.score) for frame, obs in mot_rows(path)))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"同じフレームに重複する ID があります: {path}") from exc
        self.db = db

    def update(self, frame: Frame, index: int) -> list[Observation]:
        return [Observation(tid, (x1, y1, x2, y2), score) for tid, x1, y1, x2, y2, score
                in self.db.execute("SELECT id,x1,y1,x2,y2,score FROM mot WHERE frame=?", (index,))]

    def finish(self, frames: int) -> None:
        if self.db.execute("SELECT 1 FROM mot WHERE frame>=? LIMIT 1", (frames,)).fetchone():
            raise ValueError("MOT ファイルに動画の範囲外のフレームがあります")


class MotBackend:
    def __init__(self, model: Model, device: str):
        self.model, self.device = model, device

    @contextmanager
    def open(self, video: Path, work_dir: Path) -> Iterator[MotSequence]:
        with tempfile.TemporaryDirectory(prefix="mot-", dir=work_dir) as name:
            temp = Path(name)
            if self.model.backend == "mot_command":
                path = work_dir / "mot-output.txt"
                pending = temp / "result.txt"
                argv = self.model.options.get("argv")
                if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
                    raise ValueError("mot_command には options.argv の文字列配列が必要です")
                values = {key: str(value) for key, value in self.model.assets.items()}
                values.update(video=str(video), mot=str(pending), work=str(temp), device=self.device,
                              python=sys.executable)
                timeout = number(self.model.options.get("timeout_sec", 0), "timeout_sec", 0)
                if not path.is_file():
                    with (work_dir / "model.log").open("ab") as log:
                        try:
                            subprocess.run([value.format_map(values) for value in argv], cwd=temp,
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           check=True, timeout=timeout or None)
                        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                            raise RuntimeError(f"外部モデルの推論に失敗しました: {log.name}") from exc
                    if pending.is_file():
                        pending.replace(path)
            else:
                if "predictions" not in self.model.assets:
                    raise ValueError("mot_file には assets.predictions が必要です")
                path = self.model.assets["predictions"]
            if not path.is_file():
                raise FileNotFoundError(f"MOT 結果がありません: {path}")
            with closing(sqlite3.connect(temp / "predictions.sqlite3")) as db:
                yield MotSequence(db, path)

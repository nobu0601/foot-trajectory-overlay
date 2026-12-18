"""Evaluate the same annotated video with TrackEval and COCO person detection metrics."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

from .adapters import Box
from .mot import mot_rows
from .pipeline import CHECKPOINT, WORK_DIR

Row = tuple[int, int, Box, float]


def _group(rows: Iterable[Row], frames: int) -> list[list[Row]]:
    grouped: list[list[Row]] = [[] for _ in range(frames)]
    for row in rows:
        if not 0 <= row[0] < frames:
            raise ValueError(f"評価データのフレーム {row[0] + 1} が動画の範囲外です")
        grouped[row[0]].append(row)
    return grouped


def _evaluate_tracking(gt: list[list[Row]], predictions: list[list[Row]]) -> dict[str, float | int]:
    from trackeval.datasets._base_dataset import _BaseDataset
    from trackeval.metrics import CLEAR, HOTA, Identity

    data: dict[str, Any] = {"num_timesteps": len(gt)}
    for prefix, sequence in (("gt", gt), ("tracker", predictions)):
        ids: dict[int, int] = {}
        identity_frames = []
        for rows in sequence:
            frame_ids = [ids.setdefault(row[1], len(ids)) for row in rows]
            if len(set(frame_ids)) != len(frame_ids):
                raise ValueError(f"{prefix} に同一フレーム・同一IDの重複があります")
            identity_frames.append(np.asarray(frame_ids, dtype=int))
        data[f"{prefix}_ids"] = identity_frames
        data[f"num_{prefix}_ids"] = len(ids)
        data[f"num_{prefix}_dets"] = sum(map(len, sequence))

    def boxes(rows: list[Row]) -> np.ndarray:
        return np.asarray([row[2] for row in rows], dtype=float).reshape(-1, 4)

    data["similarity_scores"] = [_BaseDataset._calculate_box_ious(boxes(left), boxes(right), box_format="x0y0x1y1")
                                 for left, right in zip(gt, predictions, strict=True)]
    hota = HOTA().eval_sequence(data)
    clear = CLEAR({"PRINT_CONFIG": False}).eval_sequence(data)
    identity = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    return {"HOTA": float(np.mean(hota["HOTA"])), "DetA": float(np.mean(hota["DetA"])),
            "AssA": float(np.mean(hota["AssA"])), "IDF1": float(identity["IDF1"]),
            "MOTA": float(clear["MOTA"]), "IDSW": int(clear["IDSW"]),
            "TP50": int(clear["CLR_TP"]), "FP50": int(clear["CLR_FP"]), "FN50": int(clear["CLR_FN"])}


def _evaluate_detection(gt: list[list[Row]], detections: Iterable[Row]) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def annotation(row: Row) -> dict[str, Any]:
        frame, _, (x1, y1, x2, y2), score = row
        return {"image_id": frame + 1, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1), "score": score, "iscrowd": 0}

    predicted = [annotation(row) for row in detections]
    if not predicted:
        return {"person_AP": 0.0, "person_AP50": 0.0, "person_AR": 0.0}
    with redirect_stdout(StringIO()):
        coco = COCO()
        coco.dataset = {"info": {}, "images": [{"id": index + 1} for index in range(len(gt))],
                        "categories": [{"id": 1, "name": "person"}], "annotations": [
                            dict(annotation(row), id=index + 1)
                            for index, row in enumerate(row for rows in gt for row in rows)]}
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(predicted), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {"person_AP": float(evaluator.stats[0]), "person_AP50": float(evaluator.stats[1]),
            "person_AR": float(evaluator.stats[8])}


def _rows(db: sqlite3.Connection, query: str) -> Iterable[Row]:
    return ((frame, identity, (x1, y1, x2, y2), score)
            for frame, identity, x1, y1, x2, y2, score in db.execute(query))


def score(directory: Path, frames: int, gt_path: Path, *, detector: bool) -> dict[str, Any]:
    gt = _group(((frame, obs.identity, obs.box, obs.score)
                 for frame, obs in mot_rows(gt_path, ground_truth=True)), frames)
    if not any(gt):
        raise ValueError("GT に有効な人物アノテーションがありません")
    path = directory / WORK_DIR / CHECKPOINT
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        raw = _group(_rows(db, "SELECT frame,id,x1,y1,x2,y2,score FROM raw ORDER BY frame,id"), frames)
        corrected = _group(_rows(db, "SELECT frame,id,x1,y1,x2,y2,score FROM corrected "
                                "WHERE raw_id IS NOT NULL ORDER BY frame,id"), frames)
        detection = (_evaluate_detection(gt, _rows(db, "SELECT frame,idx,x1,y1,x2,y2,score FROM detections "
                                                    "ORDER BY frame,idx")) if detector else None)
        return {"raw": _evaluate_tracking(gt, raw), "corrected": _evaluate_tracking(gt, corrected),
                "detection": detection}


def write_comparison(directory: Path, results: list[dict[str, Any]]) -> None:
    (directory / "comparison.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                           allow_nan=False) + "\n", encoding="utf-8")
    fields: dict[str, dict[str, Any]] = defaultdict(dict)
    for group in ("raw", "corrected", "detection"):
        keys = sorted({key for item in results for key in (item.get(group) or {})})
        fields[group] = {key: None for key in keys}
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        basic = ("configuration", "frames", "elapsed_sec", "track_ids", "raw_observations", "measured_points",
                 "interpolated_points", "suspect_tracks")
        headers = [*basic, *(f"{group}_{key}" for group, keys in fields.items() for key in keys)]
        writer = csv.DictWriter(file, headers)
        writer.writeheader()
        for result in results:
            row = {key: result.get(key) for key in basic}
            row.update({f"{group}_{key}": value for group in fields for key, value
                        in (result.get(group) or {}).items()})
            writer.writerow(row)

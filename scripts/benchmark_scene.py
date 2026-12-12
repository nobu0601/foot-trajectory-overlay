"""Evaluate local ADE20K checkpoints against the same predefined validation images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from foot_overlay.high_precision.scene import SemanticSegmenter
from foot_overlay.scene_layout import COLUMN, PASSAGE
from foot_overlay.session import read_image

SAMPLES = Path(__file__).resolve().parents[1] / "docs/scene-benchmark.csv"
ADE_FLOOR = 4  # ADE20K PNG values are one-based. Zero is unlabeled.
ADE_COLUMN = 43
ADE_PASSAGE = (ADE_FLOOR, 12, 53, 54, 60, 97, 122)
CATEGORIES = ("column", "floor", "passage")
FIELDS = ["model", "image", "scene", *(f"{c}_{m}" for c in CATEGORIES for m in ("tp", "fp", "fn"))]


def confusion(truth: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> tuple[int, int, int]:
    tp = int(np.count_nonzero(truth & pred & valid))
    fp = int(np.count_nonzero(~truth & pred & valid))
    fn = int(np.count_nonzero(truth & ~pred & valid))
    return tp, fp, fn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted ADEChallengeData2016 directory")
    parser.add_argument("output", type=Path, help="New CSV path")
    parser.add_argument("--model", type=Path, action="append", required=True, help="Local model directory; repeatable")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with SAMPLES.open(newline="", encoding="utf-8") as file:
        images = {row["image"]: row["scene"] for row in csv.DictReader(file)}
    if len({model.name for model in args.model}) != len(args.model):
        raise ValueError("モデルディレクトリの名前は重複できません")
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for path in args.model:
            model = SemanticSegmenter(path.resolve(), args.device)
            for name, scene in images.items():
                frame = read_image(args.dataset / "images/validation" / f"{name}.jpg")
                with Image.open(args.dataset / "annotations/validation" / f"{name}.png") as annotation:
                    truth = np.array(annotation)
                semantic = model.predict(frame)
                geometry = model.map_geometry(semantic)
                valid = (truth > 0) & (truth <= 150)
                column = confusion(truth == ADE_COLUMN, geometry == COLUMN, valid)
                floor = confusion(truth == ADE_FLOOR, semantic == ADE_FLOOR - 1, valid)
                passage = confusion(np.isin(truth, ADE_PASSAGE), geometry == PASSAGE, valid)
                writer.writerow((path.name, name, scene, *column, *floor, *passage))
            del model


if __name__ == "__main__":
    main()

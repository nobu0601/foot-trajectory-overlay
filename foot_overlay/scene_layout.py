"""Persist semantic evidence and apply it to candidate count lines."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

LAYOUT_FILE = "scene_layout.npz"
OVERLAY_FILE = "scene_overlay.png"
LAYOUT_VERSION = 1
UNKNOWN = 0
PASSAGE = 1
COLUMN = 2
MIN_SPLIT_LENGTH_RATIO = 0.02

Mask = NDArray[np.uint8]


def frame_digest(directory: Path) -> str:
    with (directory / "first_frame.png").open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_layout(directory: Path, shape: tuple[int, int]) -> tuple[Mask, dict[str, Any]] | None:
    path = directory / LAYOUT_FILE
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            labels: Mask = saved["labels"]
            metadata = json.loads(saved["metadata"].item())
        if (labels.shape != shape or labels.dtype != np.uint8 or np.any(labels > COLUMN)
                or not isinstance(metadata, dict) or metadata.get("version") != LAYOUT_VERSION
                or metadata.get("first_frame_sha256") != frame_digest(directory)):
            raise ValueError("画像またはマスク形式が一致しません")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
        logging.getLogger(__name__).warning("%s を読み込めません: %s", path, exc)
        return None
    return labels, metadata


def save_layout(directory: Path, labels: Mask, metadata: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory(prefix="scene-", dir=directory) as name:
        temporary = Path(name) / LAYOUT_FILE
        np.savez_compressed(temporary, labels=labels, metadata=json.dumps(
            {"version": LAYOUT_VERSION, **metadata}, ensure_ascii=False, allow_nan=False
        ))
        temporary.replace(directory / LAYOUT_FILE)


def draw_layout(image: Mask, layout: Mask) -> None:
    """Show detected walkable surfaces and structural columns."""
    colors = ((PASSAGE, (90, 210, 50)), (COLUMN, (35, 125, 245)))
    for label, color in colors:
        pixels = layout == label
        image[pixels] = np.rint(image[pixels] * 0.72 + np.array(color) * 0.28).astype(np.uint8)


def _samples(line: NDArray, layout: Mask) -> tuple[NDArray, Mask]:
    start, end = line.reshape(2, 2)
    # One-pixel steps keep narrow projected columns from falling between samples.
    count = max(2, int(np.ceil(np.linalg.norm(end - start))) + 1)
    points = start + np.linspace(0., 1., count)[:, None] * (end - start)
    x, y = np.rint(points).astype(int).T
    height, width = layout.shape
    return points, layout[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]


def passage_support(line: NDArray, layout: Mask) -> float | None:
    """Return a walkable share, or None when a column crosses the line."""
    _, labels = _samples(line, layout)
    return None if np.any(labels == COLUMN) else float(np.mean(labels == PASSAGE))


def split_candidates(candidates: NDArray, layout: Mask, *, green_only: bool = False) -> tuple[NDArray, NDArray]:
    """Keep each usable part of a line on either side of a column."""
    output, support = [], []
    min_length = MIN_SPLIT_LENGTH_RATIO * max(layout.shape)
    for line in candidates:
        line = np.rint(line)
        points, labels = _samples(line, layout)
        usable = (labels == PASSAGE) if green_only else (labels != COLUMN)
        if usable.all():
            if np.any(line[:2] != line[2:]):
                output.append(line)
                support.append(float(np.mean(labels == PASSAGE)))
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, usable, False]))
        for first, stop in edges.reshape(-1, 2):
            # Use the same integer endpoints as the final CountLine.
            segment = np.rint(points[[first, stop - 1]]).reshape(4)
            if np.linalg.norm(segment[2:] - segment[:2]) >= min_length:
                value = passage_support(segment, layout)
                if value is not None and (not green_only or value == 1.):
                    output.append(segment)
                    support.append(value)
    return np.asarray(output, dtype=float).reshape(-1, 4), np.asarray(support, dtype=float)

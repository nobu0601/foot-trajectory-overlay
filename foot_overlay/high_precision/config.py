"""TOML configuration and local, content-addressed model inputs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OUTPUTS = frozenset({"trajectory.json", "tracked_video.mp4", "overlay.png", "summary.csv",
                     "raw_tracks.csv", "detections.csv", "tracks_mot.txt", "raw_mot.txt"})


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def local_file(path: Path) -> Path:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"ローカルの通常ファイルではありません: {path}")
    return path


def number(value: Any, name: str, low: float, high: float = math.inf) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} は {low} 以上 {high} 以下の有限数を指定してください")
    return float(value)


def integer(value: Any, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} は {minimum} 以上の整数を指定してください")
    return value


def probability(value: Any, name: str) -> float:
    return number(value, name, 0, 1)


@dataclass(frozen=True)
class Model:
    backend: str
    assets: dict[str, Path]
    options: dict[str, Any]


@dataclass(frozen=True)
class Settings:
    device: str
    detector: Model | None
    tracker: Model | None
    end_to_end: Model | None
    smooth: int = 5
    max_gap_sec: float = 0.5
    gap_jump_ratio: float = 0.08
    trail_sec: float = 5
    min_points: int = 1
    checkpoint_frames: int = 100
    outputs: frozenset[str] = OUTPUTS
    view: dict[str, Any] = field(default_factory=dict)


def _model(table: dict[str, Any] | None, cfg: Path) -> Model | None:
    if table is None:
        return None
    if not isinstance(table, dict) or set(table) - {"backend", "assets", "options"}:
        raise ValueError("モデルの設定には backend / assets / options を使用してください")
    backend = table.get("backend")
    assets = table.get("assets", {})
    options = table.get("options", {})
    if not isinstance(backend, str) or not backend or not isinstance(assets, dict) or not isinstance(options, dict):
        raise ValueError("不正なモデル設定です")
    resolved = {key: local_file(cfg.parent / value) for key, value in assets.items()}
    return Model(backend, resolved, options)


def load_settings(path: Path, device_override: str | None = None) -> Settings:
    with path.open("rb") as source:
        data = tomllib.load(source)
    if unknown := set(data) - {"device", "detector", "tracker", "end_to_end", "trajectory", "output", "checkpoint_frames"}:
        raise ValueError(f"未知の設定: {sorted(unknown)}")
    detector, tracker, e2e = (_model(data.get(key), path) for key in ("detector", "tracker", "end_to_end"))
    if (e2e is None and (detector is None or tracker is None)) or (e2e is not None and (detector or tracker)):
        raise ValueError("[detector] と [tracker] の組、または [end_to_end] を指定してください")
    trajectory = data.get("trajectory", {})
    output = data.get("output", {})
    if set(trajectory) - {"smooth", "max_gap_sec", "gap_jump_ratio", "min_points"}:
        raise ValueError("未知の trajectory 設定があります")
    if set(output) - {"files", "trail_sec", "dim", "grid", "show_ids", "line_width"}:
        raise ValueError("未知の output 設定があります")
    files = output.get("files", sorted(OUTPUTS))
    if not isinstance(files, list) or any(not isinstance(name, str) or name not in OUTPUTS for name in files):
        raise ValueError(f"output.files で選択できるファイル: {sorted(OUTPUTS)}")
    show_ids = output.get("show_ids", True)
    if type(show_ids) is not bool:
        raise ValueError("output.show_ids は真偽値を指定してください")
    width = output.get("line_width")
    view = {"dim": probability(output.get("dim", 0.35), "output.dim"),
            "grid": integer(output.get("grid", 0), "output.grid", 0),
            "show_ids": show_ids,
            "line_width": integer(width, "output.line_width", 1) if width is not None else None}
    device = device_override if device_override is not None else data.get("device", "cuda:0")
    if not isinstance(device, str) or not (device == "cpu" or (device.startswith("cuda:") and device[5:].isascii()
                                                                and device[5:].isdigit())):
        raise ValueError("device は cpu または cuda:0 の形式で指定してください")
    return Settings(
        device, detector, tracker, e2e,
        smooth=integer(trajectory.get("smooth", 5), "trajectory.smooth", 1),
        max_gap_sec=number(trajectory.get("max_gap_sec", 0.5), "trajectory.max_gap_sec", 0),
        gap_jump_ratio=probability(trajectory.get("gap_jump_ratio", 0.08), "trajectory.gap_jump_ratio"),
        min_points=integer(trajectory.get("min_points", 1), "trajectory.min_points", 1),
        checkpoint_frames=integer(data.get("checkpoint_frames", 100), "checkpoint_frames", 1),
        trail_sec=number(output.get("trail_sec", 5), "output.trail_sec", 0),
        outputs=frozenset(files),
        view=view,
    )


def versions() -> dict[str, str]:
    names = ("av", "numpy", "torch", "torchvision", "opencv-python", "opencv-python-headless",
             "rfdetr", "ultralytics", "mmdet", "mmcv", "trackeval")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return result


def describe(settings: Settings) -> dict[str, Any]:
    result: dict[str, Any] = {
        "device": settings.device, "packages": versions(), "trajectory": {
            "smooth": settings.smooth, "max_gap_sec": settings.max_gap_sec,
            "gap_jump_ratio": settings.gap_jump_ratio, "min_points": settings.min_points,
        }, "output": {"files": sorted(settings.outputs), "trail_sec": settings.trail_sec, **settings.view},
        "checkpoint_frames": settings.checkpoint_frames,
    }
    for key in ("detector", "tracker", "end_to_end"):
        model: Model | None = getattr(settings, key)
        if model is not None:
            result[key] = {
                "backend": model.backend, "options": model.options,
                "assets": {name: {"file": path.name, "sha256": sha256(path)} for name, path in model.assets.items()},
            }
    return result

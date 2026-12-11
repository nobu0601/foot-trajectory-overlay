"""Detector, tracker and end-to-end contracts. All coordinates refer to original pixels."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ..runtime import disable_ultralytics_sync
from .config import Model, integer, number, probability

Frame = NDArray[np.uint8]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float


@dataclass(frozen=True)
class Observation:
    identity: int
    box: Box
    score: float


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


class Tracker(Protocol):
    def update(self, frame: Frame, detections: list[Detection]) -> list[Observation]: ...


class EndToEnd(Protocol):
    def open(self, video: Path, work_dir: Path) -> AbstractContextManager[SequenceTracks]: ...


class SequenceTracks(Protocol):
    def update(self, frame: Frame, index: int) -> list[Observation]: ...
    def finish(self, frames: int) -> None: ...


def clip_box(box: Box, width: int, height: int) -> Box | None:
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError(f"検出枠に無効な座標があります: {box}")
    x1, y1, x2, y2 = box
    bounded = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
    return bounded if bounded[0] < bounded[2] and bounded[1] < bounded[3] else None


def _box(values: Iterable[float]) -> Box:
    x1, y1, x2, y2 = map(float, values)
    return x1, y1, x2, y2


def _asset(model: Model, name: str, suffix: str | None = None) -> Path:
    if name not in model.assets:
        raise ValueError(f"{model.backend} には assets.{name} が必要です")
    path = model.assets[name]
    if suffix and path.suffix.lower() != suffix:
        raise ValueError(f"{model.backend} の assets.{name} に {suffix} ファイルを指定してください")
    return path


def _options(model: Model, defaults: dict[str, Any]) -> dict[str, Any]:
    if extra := set(model.options) - set(defaults):
        raise ValueError(f"{model.backend} に未知のオプションがあります: {sorted(extra)}")
    return defaults | model.options


class Yolo:
    def __init__(self, model: Model, device: str):
        from ultralytics import YOLO

        disable_ultralytics_sync()
        options = _options(model, {"confidence": 0.05, "imgsz": 1280, "iou": 0.65, "max_det": 500,
                                   "nms_free": False})
        self.net = YOLO(str(_asset(model, "weights", ".pt")), task="detect")
        names = self.net.names
        class_id = next((index for index, name in names.items() if name.lower() == "person"), None)
        if class_id is None:
            raise ValueError("YOLO 重みのクラス名に person がありません")
        if type(options["nms_free"]) is not bool:
            raise ValueError("YOLO nms_free は真偽値を指定してください")
        self.args = dict(device=device, classes=[class_id], verbose=False, save=False,
                         conf=probability(options["confidence"], "confidence"),
                         imgsz=integer(options["imgsz"], "imgsz", 32),
                         iou=probability(options["iou"], "iou"),
                         max_det=integer(options["max_det"], "max_det", 1), nms=False if options["nms_free"] else None)

    def detect(self, frame: Frame) -> list[Detection]:
        boxes = self.net.predict(frame, **self.args)[0].boxes
        return [Detection(_box(row[:4]), float(row[4])) for row in boxes.data.cpu().tolist()]


class RfDetr:
    def __init__(self, model: Model, device: str):
        from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

        options = _options(model, {"variant": "large", "confidence": 0.05, "resolution": None,
                                   "trust_checkpoint": False})
        variants = {"large": RFDETRLarge, "medium": RFDETRMedium, "small": RFDETRSmall, "nano": RFDETRNano}
        if options["variant"] not in variants or type(options["trust_checkpoint"]) is not bool:
            raise ValueError("RF-DETR の variant または trust_checkpoint が無効です")
        kwargs = {}
        if options["resolution"] is not None:
            kwargs["resolution"] = integer(options["resolution"], "resolution", 1)
        self.net = variants[options["variant"]](pretrain_weights=str(_asset(model, "weights", ".pth")),
                                                device=device, trust_checkpoint=options["trust_checkpoint"], **kwargs)
        self.conf = probability(options["confidence"], "confidence")
        self.has_person = any(label.lower() == "person" for label in self.net.class_names)
        if not self.has_person:
            raise ValueError("RF-DETR 重みのクラス名に person がありません")

    def detect(self, frame: Frame) -> list[Detection]:
        import cv2

        result = self.net.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=self.conf)
        return [Detection(_box(box), float(score)) for box, score, cls
                in zip(result.xyxy, result.confidence, result.data["class_name"]) if str(cls).lower() == "person"]


class MMDetection:
    """Supports upstream MMDetection 2.x list results and 3.x DetDataSample results."""

    def __init__(self, model: Model, device: str):
        from mmdet.apis import inference_detector, init_detector

        options = _options(model, {"confidence": 0.05, "person_class": 0})
        self.net = init_detector(str(_asset(model, "config", ".py")), str(_asset(model, "weights")), device=device)
        self.infer = inference_detector
        self.class_id = integer(options["person_class"], "person_class", 0)
        self.conf = probability(options["confidence"], "confidence")

    def detect(self, frame: Frame) -> list[Detection]:
        result = self.infer(self.net, frame)
        if hasattr(result, "pred_instances"):
            pred = result.pred_instances.cpu().numpy()
            return [Detection(_box(box), float(score)) for box, score, cls
                    in zip(pred.bboxes, pred.scores, pred.labels) if cls == self.class_id and score >= self.conf]
        if isinstance(result, tuple):
            result = result[0]
        return [Detection(_box(row[:4]), float(row[4]))
                for row in result[self.class_id] if row[4] >= self.conf]


class Association:
    def __init__(self, model: Model, device: str, fps: float):
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        disable_ultralytics_sync()
        defaults = {"track_high_thresh": 0.25, "track_low_thresh": 0.05, "new_track_thresh": 0.35,
                    "buffer_sec": 2.0, "match_thresh": 0.8, "fuse_score": True}
        is_bot = model.backend == "botsort"
        if is_bot:
            defaults.update(gmc_method="none", proximity_thresh=0.3, appearance_thresh=0.75)
        options = _options(model, defaults)
        for key in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh",
                    "proximity_thresh", "appearance_thresh"):
            if key in options:
                options[key] = probability(options[key], key)
        if not options["track_low_thresh"] < options["track_high_thresh"] <= options["new_track_thresh"]:
            raise ValueError("track_low_thresh < track_high_thresh <= new_track_thresh が必要です")
        if type(options["fuse_score"]) is not bool:
            raise ValueError("fuse_score は真偽値を指定してください")
        options["track_buffer"] = max(1, round(fps * number(options.pop("buffer_sec"), "buffer_sec", 0)))
        if is_bot:
            reid = _asset(model, "reid", ".pt") if "reid" in model.assets else None
            options.update(with_reid=reid is not None, model=str(reid) if reid else "auto", device=device)
        self.boxes = Boxes
        self.tracker = (BOTSORT if is_bot else BYTETracker)(SimpleNamespace(**options))

    def update(self, frame: Frame, detections: list[Detection]) -> list[Observation]:
        boxes = np.asarray([(*det.box, det.score, 0) for det in detections], dtype=np.float32).reshape(-1, 6)
        rows = self.tracker.update(self.boxes(boxes, frame.shape[:2]), frame)
        # Association predicts geometry internally. Foot measurements use the matched detector box.
        return [Observation(int(row[4]), detections[int(row[7])].box, detections[int(row[7])].score) for row in rows]


def _build(model: Model, defaults: dict[str, Any], *args: Any) -> Any:
    factory = defaults.get(model.backend)
    if factory is None:
        module, separator, name = model.backend.partition(":")
        if not separator:
            raise ValueError(f"未知の backend: {model.backend}")
        factory = getattr(importlib.import_module(module), name)
    return factory(model, *args)


def build_detector(model: Model, device: str) -> Detector:
    return _build(model, {"yolo": Yolo, "rfdetr": RfDetr, "mmdet": MMDetection}, device)


def build_tracker(model: Model, device: str, fps: float) -> Tracker:
    return _build(model, {"botsort": Association, "bytetrack": Association}, device, fps)


def build_end_to_end(model: Model, device: str) -> EndToEnd:
    from .mot import MotBackend

    return _build(model, {"mot_file": MotBackend, "mot_command": MotBackend}, device)

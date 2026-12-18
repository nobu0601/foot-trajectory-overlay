"""Offline semantic inference for structural columns and pedestrian surfaces."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ..runtime import app_dir

from ..counting import load_meta
from ..export import save_image
from ..scene_layout import COLUMN, LAYOUT_VERSION, OVERLAY_FILE, PASSAGE, Mask, draw_layout, frame_digest
from ..scene_layout import load_layout, save_layout
from ..session import read_image
from .adapters import Frame
from .config import local_file, sha256
from .offline import restrict_network
from .pipeline import _job
from .video import read_video

DEFAULT_SCENE_MODEL = app_dir() / "models/scene"
SAMPLE_COUNT = 5
INPUT_SHORT_SIDE = 512
INPUT_LONG_SIDE = 768
OUTPUT_LONG_SIDE = 1280
PASSAGE_NAMES = {"floor", "sidewalk", "path", "stairs", "stairway", "escalator", "step"}


class SemanticSegmenter:
    """Load an ADE20K checkpoint and return semantic IDs in original pixels."""

    def __init__(self, directory: Path, device: str):
        restrict_network()
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise RuntimeError("シーン認識には --scene 付きのオフラインバンドルが必要です") from exc
        self.torch = torch
        self.device = torch.device(device)
        self.family = json.loads((directory / "config.json").read_text(encoding="utf-8"))["model_type"]
        self.process_options = {}
        if self.family == "oneformer":
            self.image_processor = transformers.OneFormerImageProcessor.from_pretrained(
                directory, local_files_only=True, repo_path=str(directory)
            )
            tokenizer = transformers.CLIPTokenizer.from_pretrained(directory, local_files_only=True)
            self.processor = transformers.OneFormerProcessor(self.image_processor, tokenizer)
            self.process_options = {"task_inputs": ["semantic"]}
            factory = transformers.OneFormerForUniversalSegmentation
        elif self.family in {"mask2former", "segformer"}:
            self.image_processor = self.processor = transformers.AutoImageProcessor.from_pretrained(
                directory, local_files_only=True
            )
            factory = (transformers.Mask2FormerForUniversalSegmentation if self.family == "mask2former"
                       else transformers.SegformerForSemanticSegmentation)
        else:
            raise ValueError(f"未対応のシーン認識モデルです: {self.family}")
        model, report = factory.from_pretrained(directory, local_files_only=True, output_loading_info=True)
        # These parameters are for Swin's classification output. Segmentation uses the stage feature maps.
        unused_swin_norm = {key for key in report["missing_keys"] if key.endswith(
            ("encoder.swin.layernorm.weight", "encoder.swin.layernorm.bias")
        )}
        if set(report["missing_keys"]) - unused_swin_norm or report["mismatched_keys"]:
            raise ValueError(f"学習済みシーンモデルに不足または不一致があります: {report}")
        self.model = model.to(self.device).eval()
        names = {int(key): value.split(",")[0].strip().lower() for key, value in model.config.id2label.items()}
        self.column = tuple(key for key, value in names.items() if value in {"column", "pillar"})
        self.passage = tuple(key for key, value in names.items() if value in PASSAGE_NAMES)
        if not self.column or not any(value == "floor" for value in names.values()) or max(names) > 255:
            raise ValueError("シーンモデルに柱と床を含む ADE20K のラベルが必要です")

    def predict(self, bgr: Frame) -> Mask:
        height, width = bgr.shape[:2]
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        scale = min(INPUT_SHORT_SIDE / min(height, width), INPUT_LONG_SIDE / max(height, width))
        image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR)
        scale = min(1., OUTPUT_LONG_SIDE / max(height, width))
        target = (max(1, round(height * scale)), max(1, round(width * scale)))
        inputs = self.processor(images=image, return_tensors="pt", do_resize=False, **self.process_options)
        with self.torch.inference_mode():
            prediction = self.model(**inputs.to(self.device))
            semantic = self.image_processor.post_process_semantic_segmentation(prediction, target_sizes=[target])[0]
        result = semantic.cpu().numpy().astype(np.uint8)
        if result.shape != (height, width):
            result = cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST)
        return result

    def geometry(self, frame: Frame) -> Mask:
        return self.map_geometry(self.predict(frame))

    def map_geometry(self, semantic: Mask) -> Mask:
        labels = np.zeros(semantic.shape, dtype=np.uint8)
        labels[np.isin(semantic, self.passage)] = PASSAGE
        labels[np.isin(semantic, self.column)] = COLUMN
        return labels


def vote_layout(samples: Iterable[Mask], shape: tuple[int, int]) -> Mask:
    passage = np.zeros(shape, dtype=np.uint8)
    column = np.zeros(shape, dtype=np.uint8)
    count = 0
    for sample in samples:
        if sample.shape != shape:
            raise ValueError("シーン認識画像の解像度が一致しません")
        passage += sample == PASSAGE
        column += sample == COLUMN
        count += 1
    if not count:
        raise ValueError("シーン認識用の画像がありません")
    layout = np.zeros(shape, dtype=np.uint8)
    layout[passage > count / 2] = PASSAGE
    layout[column > count / 2] = COLUMN
    return layout


def _frames(video: Path | None, first: Frame, indices: list[int]) -> Iterator[Frame]:
    if video is None:
        yield first
        return
    pending = iter(indices)
    target = next(pending, None)
    with read_video(video) as (info, frames):
        if (info.height, info.width) != first.shape[:2]:
            raise ValueError("元映像と解析結果の解像度が一致しません")
        for frame in frames:
            if frame.index == target:
                yield frame.image
                target = next(pending, None)
                if target is None:
                    return
    if target is not None:
        raise ValueError(f"元映像に必要なフレームがありません: {target}")


def _write_preview(directory: Path, first: Frame, labels: Mask) -> None:
    image = first.copy()
    draw_layout(image, labels)
    with tempfile.TemporaryDirectory(prefix="scene-preview-", dir=directory) as name:
        path = Path(name) / OVERLAY_FILE
        save_image(path, image)
        path.replace(directory / OVERLAY_FILE)


def scan_scene(directory: Path, model: Path, device: str, *, video: Path | None = None,
               preview: bool = True, single_frame: bool = False) -> dict[str, Any]:
    directory = directory.resolve()
    first_path = local_file(directory / "first_frame.png")
    model = model.resolve(strict=True)
    with _job(directory) as logger:
        first = read_image(first_path)
        shape = first.shape[:2]
        meta = load_meta(directory / "meta.json")
        count = int(meta.get("frames", 1)) if video is not None else 1
        if video is not None and count < 1:
            raise ValueError("フレーム数のある解析結果を指定してください")
        digest = sha256(local_file(video)) if video is not None else None
        if digest is not None and meta.get("video_sha256", digest) != digest:
            raise ValueError("元映像の SHA-256 が解析時と一致しません")
        if video is not None and not meta.get("video_sha256") and meta.get("video", video.name) != video.name:
            raise ValueError("元映像のファイル名が解析時と一致しません")
        samples = 1 if single_frame else SAMPLE_COUNT
        indices = np.linspace(0, count - 1, min(samples, count), dtype=int).tolist()
        assets = {path.name: sha256(path) for path in sorted(model.iterdir())
                  if path.is_file() and path.suffix in {".json", ".safetensors", ".bin", ".txt", ".model"}}
        fingerprint = {
            "version": LAYOUT_VERSION, "first_frame_sha256": frame_digest(directory), "video_sha256": digest,
            "device": device, "model": model.name, "assets": assets, "frames": indices,
            "input_size": [INPUT_SHORT_SIDE, INPUT_LONG_SIDE], "output_long_side": OUTPUT_LONG_SIDE,
        }
        cached = load_layout(directory, shape)
        if cached is not None and cached[1] == fingerprint:
            if preview and not (directory / OVERLAY_FILE).is_file():
                _write_preview(directory, first, cached[0])
            return cached[1]
        logger.info("シーン認識開始 %s 代表フレーム %s", model.name, indices)
        segmenter = SemanticSegmenter(model, device)
        labels = vote_layout((segmenter.geometry(frame) for frame in _frames(video, first, indices)), shape)
        if preview:
            _write_preview(directory, first, labels)
        save_layout(directory, labels, fingerprint)
        logger.info("シーン認識完了 通路 %d画素、柱 %d画素", (labels == PASSAGE).sum(), (labels == COLUMN).sum())
        return fingerprint

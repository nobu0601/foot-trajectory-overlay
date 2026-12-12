"""Isolated MMPedestron CrowdHuman inference worker for RGB video."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import struct
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foot_overlay.high_precision.offline import restrict_network  # noqa: E402

FRAME_HEADER = struct.Struct("!II")
ATTENTION_QUERY_BATCH = 512
IMAGE_FIELDS = ("img", "extra_mod_img")
Frame = NDArray[np.uint8]


def _bound_cpu_attention() -> None:
    import torch

    module = importlib.import_module("mmcv.ops.multi_scale_deform_attn")
    original = module.multi_scale_deformable_attn_pytorch

    def bounded(value: torch.Tensor, shapes: torch.Tensor, locations: torch.Tensor,
                weights: torch.Tensor) -> torch.Tensor:
        # Sampling is independent for each query. Bound the CPU reference path's peak allocation.
        return torch.cat([original(value, shapes, block, block_weights) for block, block_weights in zip(
            locations.split(ATTENTION_QUERY_BATCH, dim=1), weights.split(ATTENTION_QUERY_BATCH, dim=1), strict=True
        )], dim=1)

    module.multi_scale_deformable_attn_pytorch = bounded


def _build(args: argparse.Namespace) -> Callable[[Frame], list[list[float]]]:
    import torch
    from mmcv import Config
    from mmcv.parallel import collate
    from mmdet.apis import init_detector
    from mmdet.datasets.pipelines import Compose
    from safetensors.torch import load_file

    sys.path.insert(0, str(args.source))
    importlib.import_module("mmdet_custom")
    config = Config.fromfile(str(args.config))
    config.model.backbone.pretrained = None
    config.test_pipeline[1].img_scale = (args.width, args.height)
    if args.device == "cpu":
        _bound_cpu_attention()
    logging.getLogger("mmcv").setLevel(logging.WARNING)
    model = init_detector(config, device="cpu")
    model.load_state_dict(load_file(str(args.weights)), strict=True)
    model.to(args.device).eval()
    transforms = Compose(config.test_pipeline[1:])

    @torch.inference_mode()
    def detect(image: Frame) -> list[list[float]]:
        # CrowdHuman's published path mapping gives both inputs the same RGB image.
        data = dict(filename=None, ori_filename=None, img=image, extra_mod_img=image.copy(),
                    img_shape=image.shape, ori_shape=image.shape, img_fields=list(IMAGE_FIELDS),
                    valid_img_fields=list(IMAGE_FIELDS))
        batch = collate([transforms(data)], samples_per_gpu=1)
        batch["img_metas"] = [packed.data[0] for packed in batch["img_metas"]]
        for key in IMAGE_FIELDS:
            batch[key] = [tensor.to(args.device) for tensor in batch[key]]
        people = model(return_loss=False, rescale=True, **batch)[0][0]
        return people[people[:, 4] >= args.confidence].tolist()

    return detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "config", "weights"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--confidence", type=float, required=True)
    args = parser.parse_args()
    restrict_network()
    source, response = sys.stdin.buffer, sys.stdout.buffer

    def send(value: object) -> None:
        response.write(json.dumps(value, allow_nan=False).encode("utf-8") + b"\n")
        response.flush()

    # Keep framework diagnostics out of the protocol stream.
    with redirect_stdout(sys.stderr):
        detector = _build(args)
        send({"ready": True})
        while header := source.read(FRAME_HEADER.size):
            width, height = FRAME_HEADER.unpack(header)
            payload = source.read(width * height * 3)
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
            send(detector(frame))


if __name__ == "__main__":
    main()

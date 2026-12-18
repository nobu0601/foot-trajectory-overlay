"""Run the pinned upstream MOTIP runtime on a local video and export MOTChallenge rows."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foot_overlay.high_precision.offline import restrict_network  # noqa: E402
from foot_overlay.high_precision.video import read_video  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "output", "repo-config", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--long-side", type=int, default=1440)
    parser.add_argument("--native-attention", action="store_true")
    args = parser.parse_args()
    if not 0 < args.short_side < args.long_side:
        parser.error("0 < short-side < long-side が必要です")
    restrict_network()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import cv2
    import torch
    from torchvision.transforms import functional as transform

    root = args.repo_config.parent.parent
    sys.path.insert(0, str(root))
    from configs.util import load_super_config
    from models.misc import load_checkpoint
    from models.motip import build
    from models.runtime_tracker import RuntimeTracker
    from utils.misc import accelerate_state, yaml_to_dict
    from utils.nested_tensor import nested_tensor_from_tensor_list

    if args.native_attention:
        import MultiScaleDeformableAttention  # noqa: F401

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    accelerate_state.device = device
    config = yaml_to_dict(str(args.repo_config))
    if config["SUPER_CONFIG_PATH"] is not None:
        config["SUPER_CONFIG_PATH"] = str(root / config["SUPER_CONFIG_PATH"])
    config = load_super_config(config, config["SUPER_CONFIG_PATH"])
    if config["NUM_CLASSES"] != 1 or config["ONLY_DETR"]:
        raise ValueError("MOTIP の人物1クラス・ID追跡モデルを指定してください")
    model, _ = build(config)
    load_checkpoint(model, str(args.weights))
    model = model.to(device).eval()

    with read_video(args.video) as (info, frames), args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        tracker = RuntimeTracker(model, sequence_hw=(info.height, info.width), assignment_protocol="object-max",
                                 miss_tolerance=min(30, config["REL_PE_LENGTH"]), det_thresh=0.5,
                                 newborn_thresh=0.5, id_thresh=0.2)
        with torch.no_grad():
            for item in frames:
                image = transform.to_tensor(cv2.cvtColor(item.image, cv2.COLOR_BGR2RGB))
                image = transform.resize(image, size=args.short_side, max_size=args.long_side)
                image = transform.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                tracker.update(nested_tensor_from_tensor_list([image.to(device)]))
                result = tracker.get_track_results()
                for (x, y, w, h), identity, confidence in zip(result["bbox"].tolist(), result["id"].tolist(),
                                                               result["score"].tolist(), strict=True):
                    writer.writerow((item.index + 1, identity + 1, x + 1, y + 1, w, h, confidence, -1, -1, -1))


if __name__ == "__main__":
    main()

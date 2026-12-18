"""Prepare and check the short video used to verify the Windows executable."""

import argparse
import json
from pathlib import Path

import cv2

FRAMES = 8


def clip(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    size = tuple(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter("smoke.avi", cv2.VideoWriter_fourcc(*"MJPG"), capture.get(cv2.CAP_PROP_FPS), size)
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not create smoke-test video")
        for index in range(FRAMES):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Smoke-test video ended early")
            if index == 0:
                probe = Path("scene_probe")
                probe.mkdir(exist_ok=True)
                if not cv2.imwrite(str(probe / "first_frame.png"), frame):
                    raise RuntimeError("Could not write the scene preflight image")
            writer.write(frame)
    finally:
        writer.release()
        capture.release()


def verify(path: Path, detector: str) -> None:
    # 公開ファイル: 追跡履歴・追跡線付き画像・カウント線設定ファイル（smoke_Coord.json）
    expected = {".analysis", "tracks.csv", "overlay.png", "smoke_Coord.json"}
    if {entry.name for entry in path.iterdir()} != expected:
        raise RuntimeError("Unexpected public files in compact result")
    state = path / ".analysis" / "session"
    if not all((state / name).is_file() for name in ("scene_layout.npz", "suggestions.json", "first_frame.png")):
        raise RuntimeError("Missing private session artifacts")
    if list(path.rglob("checkpoint.sqlite3*")):
        raise RuntimeError("Completed result retained the tracking checkpoint")
    metadata = json.loads((state / "meta.json").read_text(encoding="utf-8"))
    if metadata["frames"] != FRAMES or not metadata["results"]["track_ids"]:
        raise RuntimeError("The executable did not track pedestrians through the full clip")
    config = metadata["configuration"]
    if (config["detector"]["backend"], config["tracker"]["backend"]) != (detector, "ocsort"):
        raise RuntimeError("Unexpected detector or tracker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("clip", "verify"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--detector", default="mmpedestron")
    args = parser.parse_args()
    if args.mode == "clip":
        clip(args.path)
    else:
        verify(args.path, args.detector)

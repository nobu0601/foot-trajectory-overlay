"""Validate media timing, detector output, and legacy session compatibility after a smoke run."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foot_overlay.high_precision.offline import restrict_network  # noqa: E402
from foot_overlay.high_precision.video import read_video  # noqa: E402
from foot_overlay.session import Session  # noqa: E402


def check(video: Path, folder: Path) -> None:
    required = {"tracks.csv", "trajectory.json", "tracked_video.mp4", "overlay.png", "first_frame.png",
                "meta.json", "summary.csv", "analysis.log"}
    missing = sorted(name for name in required if not (folder / name).is_file())
    if missing:
        raise RuntimeError(f"出力不足: {missing}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    session = Session(folder)
    if not session.tracks or not meta["results"]["measured_points"]:
        raise RuntimeError("人物の明瞭な区間がある動画で実行してください")
    # The expected input for a smoke test is a short clip so this check remains quick.
    history = json.loads((folder / "trajectory.json").read_text(encoding="utf-8"))
    if set(map(int, history["tracks"])) != set(session.tracks):
        raise RuntimeError("CSV と JSON の追跡IDが一致しません")
    with read_video(video) as (source, left), read_video(folder / "tracked_video.mp4") as (output, right):
        if (source.width, source.height) != (output.width, output.height):
            raise RuntimeError("解像度が一致しません")
        count = 0
        tolerance = max(source.time_base, output.time_base)
        for a, b in zip_longest(left, right):
            if a is None or b is None or abs(a.pts * source.time_base - b.pts * output.time_base) > tolerance:
                raise RuntimeError("フレーム数または表示時刻が一致しません")
            count += 1
        if count != meta["frames"] or (meta["output_timing"] == "nominal_cfr" and source.rate != output.rate):
            raise RuntimeError("FPS またはメタデータのフレーム数が一致しません")
    print(f"OK: {count} frames, {len(session.tracks)} IDs, FPS={output.rate}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    restrict_network()
    outputs = list(args.output.glob("*/meta.json"))
    if len(outputs) != 1:
        parser.error(f"検証対象の結果フォルダが1件必要です: {args.output}")
    check(args.video, outputs[0].parent)

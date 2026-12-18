"""Rank saved MOT17 predictions for the same annotated windows."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foot_overlay.high_precision.offline import restrict_network  # noqa: E402

METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA")
COUNTS = ("IDSW", "TP", "FP", "FN")


class Result(TypedDict):
    configuration: str
    macro: dict[str, float | int]
    sequences: dict[str, dict[str, float | int]]


def rank(runs: Path, gt_root: Path, sequences: dict[str, int], filename: str) -> list[Result]:
    from trackeval.datasets import MotChallenge2DBox
    from trackeval.metrics import CLEAR, HOTA, Identity

    configs = sorted(path for path in runs.iterdir() if path.is_dir())
    if not configs:
        raise ValueError("比較する構成のディレクトリがありません")
    table: list[Result] = []
    video_hashes: dict[str, str] = {}
    metrics = (HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False}))
    with TemporaryDirectory(prefix="mot17-") as name:
        predictions = Path(name)
        for config in configs:
            for seq, frames in sequences.items():
                metadata = json.loads((config / seq / "meta.json").read_text(encoding="utf-8"))
                digest = metadata["video_sha256"]
                if metadata["frames"] != frames or video_hashes.setdefault(seq, digest) != digest:
                    raise ValueError(f"同一の動画・フレーム数を指定してください: {config.name}/{seq}")
                source = (config / seq / filename).resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"同じ区間の結果がありません: {source}")
                data_dir = predictions / config.name / "data"
                data_dir.mkdir(parents=True, exist_ok=True)
                (data_dir / f"{seq}.txt").symlink_to(source)
        dataset = MotChallenge2DBox({
            "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(predictions), "PRINT_CONFIG": False,
            "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt.txt", "SEQ_INFO": sequences, "SKIP_SPLIT_FOL": True,
            "TRACKERS_TO_EVAL": [config.name for config in configs], "BENCHMARK": "MOT17", "DO_PREPROC": True,
        })
        for config in configs:
            per_seq: dict[str, dict[str, float | int]] = {}
            for seq in sequences:
                raw = dataset.get_raw_seq_data(config.name, seq)
                data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
                hota, identity, clear = (metric.eval_sequence(data) for metric in metrics)
                per_seq[seq] = {
                    "HOTA": float(hota["HOTA"].mean() * 100), "DetA": float(hota["DetA"].mean() * 100),
                    "AssA": float(hota["AssA"].mean() * 100), "IDF1": float(identity["IDF1"] * 100),
                    "MOTA": float(clear["MOTA"] * 100), "IDSW": int(clear["IDSW"]), "TP": int(clear["CLR_TP"]),
                    "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"]),
                }
            macro: dict[str, float | int] = {key: mean(values[key] for values in per_seq.values()) for key in METRICS}
            macro.update({key: int(sum(values[key] for values in per_seq.values())) for key in COUNTS})
            table.append({"configuration": config.name, "macro": macro, "sequences": per_seq})
    return sorted(table, key=lambda row: (-row["macro"]["HOTA"], -row["macro"]["IDF1"], row["macro"]["IDSW"],
                                          row["configuration"]))


def _sequences(values: list[str]) -> dict[str, int]:
    sequences = {}
    for value in values:
        name, _, count = value.partition(":")
        if not name or Path(name).name != name or name in {".", ".."} or name in sequences or not count.isdigit():
            raise ValueError(f"区間は固有の NAME:FRAME_COUNT で指定してください: {value}")
        if int(count) < 1:
            raise ValueError(f"フレーム数は正の整数で指定してください: {value}")
        sequences[name] = int(count)
    return sequences


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--gt-root", type=Path, required=True)
    parser.add_argument("--seq", action="append", required=True, metavar="NAME:FRAME_COUNT")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        restrict_network()
        sequences = _sequences(args.seq)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for kind, filename in (("raw", "raw_mot.txt"), ("corrected", "tracks_mot.txt")):
            table = rank(args.runs, args.gt_root, sequences, filename)
            (args.out_dir / f"{kind}.json").write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
            with (args.out_dir / f"{kind}.csv").open("w", newline="", encoding="utf-8") as destination:
                writer = csv.writer(destination, lineterminator="\n")
                writer.writerow(("rank", "configuration", "sequence", *METRICS, *COUNTS))
                for position, result in enumerate(table, 1):
                    for sequence, values in (("macro", result["macro"]), *result["sequences"].items()):
                        writer.writerow((position, result["configuration"], sequence,
                                         *(round(values[key], 4) for key in (*METRICS, *COUNTS))))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Headless offline entry point for analysis, environment checks and comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from ..runtime import app_dir
from ..suggest import DEFAULT_CANDIDATES
from .config import describe, load_settings, local_file, sha256
from .offline import configure_runtime, restrict_network
from .pipeline import _job, analyze
from .scene import DEFAULT_SCENE_MODEL, scan_scene

VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm"}
DEFAULT_CONFIG = app_dir() / "configs/precision-mmpedestron.toml"


def _resolve_device(device: str | None) -> str | None:
    if device != "auto":
        return device
    restrict_network()
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _inputs(items: list[Path]) -> list[Path]:
    paths = []
    for item in items:
        if item.is_dir():
            videos = sorted(file for file in item.iterdir() if file.suffix.lower() in VIDEO_SUFFIXES and file.is_file())
            if not videos:
                raise ValueError(f"動画が見つかりません: {item}")
            paths.extend(videos)
        else:
            paths.append(item)
    return list(dict.fromkeys(path.resolve() for path in paths))


def _check(config: Path, device: str | None) -> None:
    with tempfile.TemporaryDirectory(prefix="precision-check-") as name, ExitStack() as stack:
        configure_runtime(Path(name))
        settings = load_settings(config, device)
        details = describe(settings)
        import torch
        import av
        import lap

        av.codec.Codec("libx264", "w")
        details.update(torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                       lap_version=lap.__version__)
        if settings.device.startswith("cuda:"):
            idx = int(settings.device.split(":")[1])
            if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
                raise RuntimeError(f"設定した CUDA デバイスを使用できません: {settings.device}")
            props = torch.cuda.get_device_properties(idx)
            sample = torch.ones((16, 16), device=settings.device)
            (sample @ sample).sum().item()
            details.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                           compute_capability=f"{props.major}.{props.minor}")
        # Force imports and local weight deserialization before a long run.
        from .adapters import build_detector, build_end_to_end, build_tracker

        if settings.end_to_end is not None:
            build_end_to_end(settings.end_to_end, settings.device)
        else:
            assert settings.detector is not None and settings.tracker is not None
            detector = build_detector(settings.detector, settings.device)
            if callable(close := getattr(detector, "close", None)):
                stack.callback(close)
            build_tracker(settings.tracker, settings.device, 30.0)
        print(json.dumps(details, indent=2, ensure_ascii=False))


def _batch(args: argparse.Namespace) -> int:
    settings = load_settings(args.config, args.device)
    metadata = describe(settings)
    sources = _inputs(args.inputs)
    scene_model = args.scene_model or DEFAULT_SCENE_MODEL
    use_scene = args.scene if args.scene is not None else (
        args.scene_model is not None or scene_model.is_dir()
    )
    if use_scene and not (scene_model / "config.json").is_file():
        raise ValueError(f"シーンモデルがありません。--scene 付きのバンドルまたは --scene-model を指定してください: {scene_model}")
    if len(sources) != 1 and settings.end_to_end and settings.end_to_end.backend == "mot_file":
        raise ValueError("mot_file は1動画ずつ指定してください")
    stems = Counter(video.stem for video in sources)
    names = [video.stem if stems[video.stem] == 1 else f"{video.stem}_{video.suffix[1:].lower()}" for video in sources]
    collisions = Counter(names)
    failures = 0
    for video, name in zip(sources, names, strict=True):
        if collisions[name] > 1:
            name += "_" + hashlib.sha256(str(video).encode()).hexdigest()[:10]
        directory = args.out_dir / name if args.out_dir else video.with_name(f"{video.name}_precision")
        try:
            print(f"解析中 {video} → {directory}", flush=True)
            meta = analyze(video, directory, settings, restart=args.restart, configuration_metadata=metadata)
            if use_scene:
                print(f"柱・通路を解析中 {video.name}", flush=True)
                scan_scene(directory, scene_model, settings.device, video=video)
            if args.suggest:
                from ..__main__ import suggest

                with _job(directory) as logger:
                    suggest(directory, DEFAULT_CANDIDATES, args.suggest_mode, candidates_only=True)
                    logger.info("カウント線候補を保存")
            print(f"完了 {meta['frames']} フレーム、{meta['results']['track_ids']} ID", flush=True)
        except Exception as exc:
            print(f"{video}: {exc}", file=sys.stderr)
            failures += 1
    return int(bool(failures))


def _compare(args: argparse.Namespace) -> None:
    from .compare import score, write_comparison

    if len(args.config) < 2:
        raise ValueError("比較には --config を2つ以上指定してください")
    gt_digest = sha256(local_file(args.gt)) if args.gt is not None else None
    results = []
    for index, config in enumerate(args.config, 1):
        settings = load_settings(config, args.device)
        out = (args.out_dir / f"{index:02d}_{config.stem}").resolve()
        print(f"比較 {config} → {out}", flush=True)
        meta = analyze(args.video, out, settings, restart=args.restart)
        if results and meta["video_sha256"] != results[0]["video_sha256"]:
            raise RuntimeError("比較中に動画が変更されました")
        metrics = score(out, meta["frames"], args.gt, detector=settings.detector is not None) if args.gt else {}
        if args.gt is not None and sha256(args.gt) != gt_digest:
            raise RuntimeError("比較中に正解アノテーションが変更されました")
        results.append({"configuration": str(config), "video_sha256": meta["video_sha256"], "frames": meta["frames"],
                        "gt_sha256": gt_digest, "settings": meta["configuration"],
                        "elapsed_sec": meta["elapsed_sec"], **meta["results"], **metrics})
    write_comparison(args.out_dir, results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m foot_overlay.high_precision")
    sub = parser.add_subparsers(dest="command", required=True)
    analysis = sub.add_parser("analyze", help="動画の全フレームを解析")
    analysis.add_argument("inputs", type=Path, nargs="+")
    analysis.add_argument("--out-dir", "-o", type=Path)
    analysis.add_argument("--scene", action=argparse.BooleanOptionalAction,
                          help="柱・通路を解析（省略時はローカルモデルがある場合に有効）")
    analysis.add_argument("--scene-model", type=Path, help="ローカルの ADE20K モデルディレクトリ")
    analysis.add_argument("--suggest", action=argparse.BooleanOptionalAction, default=False,
                          help="解析結果からカウント線候補を一括生成")
    analysis.add_argument("--suggest-mode", choices=("flow", "area"), default="flow")
    scene = sub.add_parser("scene", help="解析済みセッションの柱・通路を検知")
    scene.add_argument("session", type=Path)
    scene.add_argument("--video", type=Path, help="解析時の元動画。省略時は first_frame.png を使用")
    scene.add_argument("--model", type=Path, default=DEFAULT_SCENE_MODEL)
    scene.add_argument("--device", default="cpu", help="cpu、cuda:0、または auto")
    editor = sub.add_parser("open", help="解析済みの結果をカウント線エディターで開く")
    editor.add_argument("session", type=Path)
    comparison = sub.add_parser("compare", help="同一動画の設定を比較")
    comparison.add_argument("video", type=Path)
    comparison.add_argument("--out-dir", "-o", type=Path, required=True)
    comparison.add_argument("--gt", type=Path, help="同じ動画に対応する MOTChallenge gt.txt")
    check = sub.add_parser("check", help="実行環境とローカルモデルを確認")
    for command in (analysis, comparison, check):
        if command is comparison:
            command.add_argument("--config", type=Path, action="append", required=True)
        else:
            command.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                                 help="モデルの設定ファイル（省略時は MMPedestron + OC-SORT）")
        command.add_argument("--device", help="設定を cpu、cuda:0、または auto で上書き")
        if command is not check:
            command.add_argument("--restart", action="store_true", help="保存済み推論を最初からやり直す")
    args = parser.parse_args(argv)
    try:
        if args.command == "open":
            from ..app import main as app_main

            local_file(args.session / "tracks.csv")
            local_file(args.session / "first_frame.png")
            restrict_network()
            return app_main([str(args.session.resolve())])
        args.device = _resolve_device(args.device)
        if args.command == "check":
            _check(args.config, args.device)
        elif args.command == "compare":
            _compare(args)
        elif args.command == "scene":
            scan_scene(args.session, args.model, args.device, video=args.video)
            print(f"柱・通路の検知結果 {args.session / 'scene_overlay.png'}")
        else:
            return _batch(args)
    except KeyboardInterrupt:
        print("解析を中断しました。次回は保存済みフレームから再開します。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

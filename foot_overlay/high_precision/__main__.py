"""Headless offline entry point for analysis, environment checks and comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from ..compact import compact_state, session_state
from ..coord import find_coord_files
from ..runtime import app_dir
from ..session import Session
from ..suggest import DEFAULT_CANDIDATES
from .config import describe, load_settings, local_file, sha256
from .offline import configure_runtime, restrict_network
from .pipeline import CHECKPOINT, WORK_DIR, _job, analyze
from .scene import DEFAULT_SCENE_MODEL, scan_scene

VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm"}
DEFAULT_CONFIG = app_dir() / "configs/precision-mmpedestron.toml"
FAST_CONFIG = app_dir() / "configs/precision-fast-cpu.toml"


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
    if args.fast and args.config != DEFAULT_CONFIG:
        raise ValueError("--fast と --config は同時に指定できません")
    if args.fast:
        args.config = FAST_CONFIG
    settings = load_settings(args.config, args.device)
    if args.compact:
        settings = replace(settings, outputs=frozenset({"overlay.png"}))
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
        suffix = "_precision_fast" if args.fast else "_precision"
        if args.compact:
            suffix += "_compact"
        directory = (args.out_dir / name if args.out_dir else video.with_name(f"{video.name}{suffix}")).resolve()
        state = compact_state(directory) if args.compact else directory
        try:
            if args.compact and ((directory / "meta.json").exists()
                                 or (not (state / "meta.json").is_file() and (any(
                                     (directory / file).exists() for file in ("tracks.csv", "overlay.png", "count_lines.json")
                                 ) or (directory.is_dir() and find_coord_files(directory))))):
                raise ValueError(f"既存の結果があります。新しい出力先を指定してください: {directory}")
            if args.compact and args.restart and (directory / "tracks.csv").exists():
                raise ValueError(f"保存済みの結果があります。再解析には新しい出力先を指定してください: {directory}")
            print(f"解析中 {video} → {directory}", flush=True)
            meta = analyze(video, state, settings, restart=args.restart, configuration_metadata=metadata,
                           compact_output=directory if args.compact else None)
            if use_scene:
                print(f"柱・通路を解析中 {video.name}", flush=True)
                scan_scene(state, scene_model, settings.device, video=video, preview=not args.compact,
                           single_frame=args.fast)
            if args.suggest or args.compact:
                with _job(state) as logger:
                    if args.suggest:
                        from ..__main__ import suggest

                        suggest(directory, DEFAULT_CANDIDATES, args.suggest_mode, candidates_only=True)
                        logger.info("カウント線候補を保存")
                    if args.compact:
                        _publish_compact(directory, state)
            print(f"完了 {meta['frames']} フレーム、{meta['results']['track_ids']} ID", flush=True)
        except Exception as exc:
            print(f"{video}: {exc}", file=sys.stderr)
            failures += 1
    return int(bool(failures))


def _publish_compact(directory: Path, state: Path) -> None:
    session = Session(directory)
    # 採用済みの線を上書きしないよう、カウント線設定ファイルがまだ無いときだけ書く
    if not session.coord_path.exists():
        session.export_coord(session.coord_path)
        session.meta["coord"] = session.coord.to_dict()
        session.meta["coord_file"] = session.coord_path.name
        with tempfile.TemporaryDirectory(dir=state) as name:
            metadata = Path(name) / "meta.json"
            metadata.write_text(json.dumps(session.meta, ensure_ascii=False, indent=2), encoding="utf-8")
            metadata.replace(state / "meta.json")
    if (state / "overlay.png").is_file():
        (state / "overlay.png").replace(directory / "overlay.png")
    elif not (directory / "overlay.png").is_file():
        from ..export import save_image

        save_image(directory / "overlay.png", session.overlay(all_tracks=True))
    if (state / "tracks.csv").is_file():
        (state / "tracks.csv").replace(directory / "tracks.csv")
    # The published track history and session files are sufficient after successful inference.
    for suffix in ("-wal", "-shm", ""):
        (state / WORK_DIR / (CHECKPOINT + suffix)).unlink(missing_ok=True)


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
    analysis.add_argument("--compact", action="store_true", help="結果は履歴CSV・追跡画像・カウント線JSONのみ")
    analysis.add_argument("--fast", action="store_true", help="速度優先のCPUモデルを使用")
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
            local_file(session_state(args.session) / "first_frame.png")
            restrict_network()
            return app_main([str(args.session.resolve())])
        args.device = _resolve_device(args.device)
        if args.command == "check":
            _check(args.config, args.device)
        elif args.command == "compare":
            _compare(args)
        elif args.command == "scene":
            state = session_state(args.session)
            compact = state != args.session
            scan_scene(state, args.model, args.device, video=args.video, preview=not compact)
            if not compact:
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

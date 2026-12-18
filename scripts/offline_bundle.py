"""Prepare a checksum-verified wheelhouse and model bundle on a connected Linux machine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOTIP_URL = "https://github.com/MCG-NJU/MOTIP.git"
MOTIP_COMMIT = "ffc0e905ac196a603027eca8d18fb0dff48c8bcc"
MMP_URL = "https://github.com/BubblyYi/MMPedestron.git"
MMP_COMMIT = "6e0beccedff6d436c7d8ad7b0bf3620788e85761"
MMP_REQUIREMENTS = "requirements-mmpedestron.txt"
SCENE_REQUIREMENTS = "requirements-scene.txt"
MANIFEST = "SHA256SUMS"


def hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def safe_relative(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or "\n" in name or "\\" in name:
        raise ValueError(f"不正なバンドル内パス: {name}")
    return path


def fetch(bundle: Path, relative: str, url: str, expected: str, cache: Path | None) -> None:
    path = bundle / safe_relative(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = cache / path.name if cache is not None else None
    if cached is not None and cached.is_file():
        shutil.copyfile(cached, path)
    else:
        print(f"取得 {relative}", flush=True)
        with urllib.request.urlopen(url, timeout=90) as source, path.open("wb") as destination:
            shutil.copyfileobj(source, destination)
    if hash_file(path) != expected:
        raise ValueError(f"公開重みの SHA-256 が一致しません: {relative}")


def archive_source(repo: Path, url: str, commit: str) -> None:
    repo.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="precision-source-", dir=repo.parent) as name:
        staging = Path(name)
        run("git", "init", "-q", str(staging))
        run("git", "fetch", "--depth", "1", url, commit, cwd=staging)
        archive = staging / "source.tar"
        run("git", "archive", "--format=tar", "-o", str(archive), commit, cwd=staging)
        with tarfile.open(archive) as tar:
            tar.extractall(repo, filter="data")


def package_motip(bundle: Path) -> None:
    repo = bundle / "repos/MOTIP"
    archive_source(repo, MOTIP_URL, MOTIP_COMMIT)
    patch = ROOT / "offline/motip-inference.patch"
    # Apply inside a standalone worktree even if the destination is inside another repository.
    run("git", "init", "-q", str(repo))
    run("git", "apply", "--check", "--unidiff-zero", str(patch), cwd=repo)
    run("git", "apply", "--unidiff-zero", str(patch), cwd=repo)
    shutil.rmtree(repo / ".git")
    shutil.copyfile(patch, repo / "FOOT_OVERLAY_INFERENCE.patch")
    (repo / "SOURCE.json").write_text(json.dumps(
        {"repository": MOTIP_URL, "commit": MOTIP_COMMIT, "patch_sha256": hash_file(patch)}, indent=2) + "\n",
        encoding="utf-8")
    shutil.copyfile(repo / "LICENSE", bundle / "licenses/MOTIP-LICENSE.txt")


def package_mmpedestron(bundle: Path, profile: str, cache: Path | None, asset: list[str]) -> dict[str, str]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("--mmpedestron の準備には PyTorch 2.8 と safetensors が必要です") from exc
    if tuple(map(int, torch.__version__.partition("+")[0].split(".")[:2])) < (2, 8):
        raise RuntimeError("チェックポイント変換には PyTorch 2.8 以上を使用してください")
    python = os.environ.get("MMP_PYTHON", "python3.10")
    run(python, "-c", "import sys; sys.exit(0 if sys.version_info[:2] == (3,10) else 'CPython 3.10 required')")
    detector_profile = "cpu" if profile == "cpu" else "cu117"
    torch_index = f"https://download.pytorch.org/whl/{detector_profile}"
    mmcv = f"https://download.openmmlab.com/mmcv/dist/{detector_profile}/torch1.13.0"
    weights_dir = bundle / "wheels-mmpedestron"
    weights_dir.mkdir()
    lock = bundle / "requirements" / MMP_REQUIREMENTS
    shutil.copyfile(ROOT / "offline" / MMP_REQUIREMENTS, lock)
    run(python, "-m", "pip", "wheel", "--no-deps", "fairscale==0.4.13", "--wheel-dir", str(weights_dir))
    run(python, "-m", "pip", "download", "--only-binary=:all:", "--find-links", str(weights_dir),
        "--dest", str(weights_dir), "-r", str(lock),
        f"{torch_index}/torch-1.13.0%2B{detector_profile}-cp310-cp310-linux_x86_64.whl",
        f"{torch_index}/torchvision-0.14.0%2B{detector_profile}-cp310-cp310-linux_x86_64.whl",
        f"{mmcv}/mmcv_full-1.7.0-cp310-cp310-manylinux1_x86_64.whl")

    return package_mmpedestron_assets(bundle, detector_profile, cache, asset, lock)


def package_mmpedestron_assets(bundle: Path, detector_profile: str, cache: Path | None,
                              asset: list[str], lock: Path) -> dict[str, str]:
    import torch
    from safetensors.torch import save_file

    relative, url, digest = asset
    weights = bundle / "models/mmpedestron-crowdhuman.safetensors"
    with tempfile.TemporaryDirectory(prefix="mmpedestron-weights-", dir=bundle.parent) as name:
        staging = Path(name)
        fetch(staging, relative, url, digest, cache)
        original = torch.load(staging / relative, map_location="cpu", weights_only=True)["state_dict"]
        save_file({key.removeprefix("module."): value.contiguous().clone() for key, value in original.items()}, weights)
    repo = bundle / "repos/MMPedestron"
    archive_source(repo, MMP_URL, MMP_COMMIT)
    provenance = {"repository": MMP_URL, "commit": MMP_COMMIT, "profile": detector_profile,
                  "original_weights_url": url, "original_weights_sha256": digest,
                  "weights_sha256": hash_file(weights), "requirements_sha256": hash_file(lock)}
    (repo / "SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(repo / "LICENSE", bundle / "licenses/MMPedestron-LICENSE.txt")
    return provenance


def wheel_notices(wheels: Path, licenses: Path) -> None:
    for wheel in sorted(wheels.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                parts = Path(name).parts
                if len(parts) < 2 or not parts[0].endswith(".dist-info") or name.endswith("/"):
                    continue
                leaf = parts[-1].lower()
                if "licenses" not in parts and not leaf.startswith(("licen", "notice", "copying")) and leaf != "metadata":
                    continue
                dest = licenses / parts[0] / safe_relative("/".join(parts[1:]))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(name))


def verify(bundle: Path) -> None:
    recorded = {}
    for line in (bundle / MANIFEST).read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = safe_relative(relative)
        if path.as_posix() in recorded:
            raise ValueError(f"重複するチェックサム項目: {path}")
        recorded[path.as_posix()] = digest
    actual = bundle_files(bundle)
    if set(recorded) != set(actual):
        raise ValueError(f"バンドルのファイル一覧が一致しません: {sorted(set(actual) ^ set(recorded))}")
    for name, path in actual.items():
        if hash_file(path) != recorded[name]:
            raise ValueError(f"バンドルのチェックサムが一致しません: {name}")


def bundle_files(bundle: Path) -> dict[str, Path]:
    files = {}
    for path in sorted(bundle.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"バンドルにシンボリックリンクがあります: {path}")
        if path.is_file() and path != bundle / MANIFEST:
            name = path.relative_to(bundle).as_posix()
            safe_relative(name)
            files[name] = path
    return files


def build(args: argparse.Namespace) -> None:
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Linux x86_64 の CPython 3.12 で準備してください")
    final = args.destination.resolve()
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    with tempfile.TemporaryDirectory(prefix="precision-bundle-", dir=final.parent) as name:
        bundle = Path(name) / "bundle"
        for folder in ("wheels", "licenses", "requirements"):
            (bundle / folder).mkdir(parents=True)
        lock = f"requirements-{args.profile}.txt"
        locks = [lock, *([SCENE_REQUIREMENTS] if args.scene else [])]
        for item in ("requirements-common.txt", *locks):
            shutil.copyfile(ROOT / "offline" / item, bundle / "requirements" / item)
        requirements = [arg for item in locks for arg in ("-r", str(bundle / "requirements" / item))]
        run(sys.executable, "-m", "pip", "download", "--only-binary=:all:",
            "--extra-index-url", f"https://download.pytorch.org/whl/{args.profile}",
            *requirements, "-d", str(bundle / "wheels"))
        assets = json.loads((ROOT / "offline/assets.json").read_text(encoding="utf-8"))
        groups = ["rfdetr", "yolo", "fast_cpu", "reid", *(["motip"] if args.motip else [])]
        if args.scene:
            groups.append("scene")
        for group in groups:
            for relative, url, digest in assets[group]:
                fetch(bundle, relative, url, digest, args.assets_cache)
        for folder in ("configs", "foot_overlay", "scripts", "docs"):
            shutil.copytree(ROOT / folder, bundle / folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "README.md", bundle / "README.md")
        if args.motip:
            package_motip(bundle)
        if args.mmpedestron:
            mmpedestron = package_mmpedestron(bundle, args.profile, args.assets_cache, assets["mmpedestron"][0])
            wheel_notices(bundle / "wheels-mmpedestron", bundle / "licenses/mmpedestron")
        for entry in args.include:
            relative, source = entry.split("=", 1)
            dest = bundle / safe_relative(relative)
            if dest.exists() or dest == bundle / MANIFEST:
                raise FileExistsError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(source), dest)
        (bundle / "bundle.json").write_text(json.dumps(
            {"profile": args.profile, "python": "3.12", "arch": "x86_64",
             "assets": {key: assets[key] for key in groups},
             **({"mmpedestron": mmpedestron} if args.mmpedestron else {})}, indent=2) + "\n", encoding="utf-8")
        wheel_notices(bundle / "wheels", bundle / "licenses")
        (bundle / MANIFEST).write_text("".join(f"{hash_file(path)}  {key}\n" for key, path in bundle_files(bundle).items()),
                                       encoding="utf-8")
        bundle.rename(final)
    print(final)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("destination", type=Path)
    create.add_argument("--profile", choices=("cpu", "cu128"), default="cu128")
    create.add_argument("--motip", action="store_true")
    create.add_argument("--mmpedestron", action="store_true")
    create.add_argument("--scene", action="store_true", help="柱・通路検知用の OneFormer と依存関係を含める")
    create.add_argument("--assets-cache", type=Path)
    create.add_argument("--include", action="append", default=[], help="bundle/relative/path=/local/file")
    check = sub.add_parser("verify")
    check.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        build(args)
    else:
        verify(args.bundle.resolve())
        print("SHA-256 OK")


if __name__ == "__main__":
    main()

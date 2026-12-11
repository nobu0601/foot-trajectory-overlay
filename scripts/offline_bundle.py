"""Prepare a checksum-verified wheelhouse and model bundle on a connected Linux machine."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def package_motip(bundle: Path) -> None:
    relative = Path("repos/MOTIP")
    repo = bundle / relative
    repo.mkdir(parents=True)
    patch = ROOT / "offline/motip-inference.patch"
    with tempfile.TemporaryDirectory(prefix="precision-motip-") as name:
        staging = Path(name)
        run("git", "init", "-q", str(staging))
        run("git", "fetch", "--depth", "1", MOTIP_URL, MOTIP_COMMIT, cwd=staging)
        archive = staging / "source.tar"
        run("git", "archive", "--format=tar", "-o", str(archive), MOTIP_COMMIT, cwd=staging)
        with tarfile.open(archive) as tar:
            tar.extractall(repo, filter="data")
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


def wheel_notices(bundle: Path) -> None:
    for wheel in sorted((bundle / "wheels").glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                parts = Path(name).parts
                if len(parts) < 2 or not parts[0].endswith(".dist-info") or name.endswith("/"):
                    continue
                leaf = parts[-1].lower()
                if "licenses" not in parts and not leaf.startswith(("licen", "notice", "copying")) and leaf != "metadata":
                    continue
                dest = bundle / "licenses" / parts[0] / safe_relative("/".join(parts[1:]))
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
        for item in ("requirements-common.txt", lock):
            shutil.copyfile(ROOT / "offline" / item, bundle / "requirements" / item)
        run(sys.executable, "-m", "pip", "download", "--only-binary=:all:",
            "--extra-index-url", f"https://download.pytorch.org/whl/{args.profile}",
            "-r", str(bundle / "requirements" / lock), "-d", str(bundle / "wheels"))
        assets = json.loads((ROOT / "offline/assets.json").read_text(encoding="utf-8"))
        groups = ["rfdetr", "yolo", "reid", *(["motip"] if args.motip else [])]
        for group in groups:
            for relative, url, digest in assets[group]:
                fetch(bundle, relative, url, digest, args.assets_cache)
        for folder in ("configs", "foot_overlay", "scripts", "docs"):
            shutil.copytree(ROOT / folder, bundle / folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "README.md", bundle / "README.md")
        if args.motip:
            package_motip(bundle)
        for entry in args.include:
            relative, source = entry.split("=", 1)
            dest = bundle / safe_relative(relative)
            if dest.exists() or dest == bundle / MANIFEST:
                raise FileExistsError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(source), dest)
        (bundle / "bundle.json").write_text(json.dumps(
            {"profile": args.profile, "python": "3.12", "arch": "x86_64",
             "assets": {key: assets[key] for key in groups}}, indent=2) + "\n", encoding="utf-8")
        wheel_notices(bundle)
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

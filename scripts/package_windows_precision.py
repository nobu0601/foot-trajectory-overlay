"""Prepare the self-contained CPU detector and local models for the Windows executable."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from offline_bundle import MANIFEST, MMP_REQUIREMENTS, ROOT, bundle_files, fetch, hash_file
from offline_bundle import package_mmpedestron_assets, run

EMBEDDED_PYTHON = (
    "python-3.10.11-embed-amd64.zip",
    "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip",
    "608619f8619075629c9c69f361352a0da6ed7e62f83a0e19c63e0ea32eb7629d",
)
TORCH_CPU = "https://download.pytorch.org/whl/cpu"
MMCV_CPU = "https://download.openmmlab.com/mmcv/dist/cpu/torch1.13.0"


def build(bundle: Path, python: str, cache: Path | None) -> None:
    runner = bundle / "mmpedestron"
    runner.mkdir()
    downloads = bundle.parent / "windows-build-downloads"
    fetch(downloads, *EMBEDDED_PYTHON, cache)
    with zipfile.ZipFile(downloads / EMBEDDED_PYTHON[0]) as archive:
        archive.extractall(runner)
    (runner / "python310._pth").write_text("python310.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii")

    for folder in ("models", "licenses", "requirements", "scripts", "foot_overlay/high_precision"):
        (bundle / folder).mkdir(parents=True, exist_ok=True)
    lock = bundle / "requirements" / MMP_REQUIREMENTS
    # The embedded interpreter has no bundled setuptools, which torch.utils.cpp_extension imports.
    lock.write_text((ROOT / "offline" / MMP_REQUIREMENTS).read_text(encoding="utf-8")
                    + "\ncolorama==0.4.6\nsetuptools==65.5.0\n", encoding="utf-8")
    run(python, "-m", "pip", "install", "--no-compile", "--target", str(runner / "Lib/site-packages"),
        "-r", str(lock),
        f"{TORCH_CPU}/torch-1.13.0%2Bcpu-cp310-cp310-win_amd64.whl",
        f"{TORCH_CPU}/torchvision-0.14.0%2Bcpu-cp310-cp310-win_amd64.whl",
        f"{MMCV_CPU}/mmcv_full-1.7.0-cp310-cp310-win_amd64.whl")

    assets = json.loads((ROOT / "offline/assets.json").read_text(encoding="utf-8"))
    package_mmpedestron_assets(bundle, "windows-cpu", cache, assets["mmpedestron"][0], lock)
    for asset in assets["scene"] + assets["fast_cpu"]:
        fetch(bundle, *asset, cache)
    for relative in ("scripts/run_mmpedestron.py", "foot_overlay/high_precision/offline.py"):
        shutil.copyfile(ROOT / relative, bundle / relative)
    shutil.copytree(ROOT / "configs", bundle / "configs")
    shutil.copyfile(ROOT / "docs/windows-precision.md", bundle / "使い方.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--worker-python", default="python3.10")
    parser.add_argument("--assets-cache", type=Path)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    args.bundle = args.bundle.resolve(strict=True)
    if not args.manifest_only:
        build(args.bundle, args.worker_python, args.assets_cache)
    (args.bundle / MANIFEST).write_text(
        "".join(f"{hash_file(path)}  {name}\n" for name, path in bundle_files(args.bundle).items()), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

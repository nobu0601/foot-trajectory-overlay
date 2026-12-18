# PyInstaller 設定: pyinstaller --noconfirm FootTrajectoryCounter.spec
# 事前に models/yolo11n.pt と models/yolo11s.pt を置いておくこと（exe に同梱される）
import importlib.util
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

models = [(str(p), "models") for p in Path("models").glob("*.pt")]
if not models:
    raise SystemExit("models/ に検出モデル(.pt)がありません。オフラインで動かすには同梱が必要です。")

datas = models
datas += collect_data_files("ultralytics")  # bytetrack.yaml などの設定ファイル
for pkg in ("ultralytics", "lap", "torch", "torchvision", "opencv-python", "numpy", "pillow"):
    datas += copy_metadata(pkg)  # ライブラリのバージョン確認がオフラインでも通るように

# torchvision のネイティブ部品（_C_stable.so / .pyd など）は自動では拾われないため明示的に入れる。
# 入っていないと実行時に "operator torchvision::nms does not exist" で止まる。
_tv_dir = Path(importlib.util.find_spec("torchvision").origin).parent
binaries = [
    (str(p), "torchvision")
    for p in _tv_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".so", ".pyd", ".dll", ".dylib"}
]
binaries += collect_dynamic_libs("torchvision")
if not any("_C" in Path(src).name for src, _ in binaries):
    raise SystemExit("torchvision のネイティブ部品(_C*)が見つかりません")

hiddenimports = collect_submodules("ultralytics") + ["lap", "PIL._tkinter_finder"]
if os.environ.get("FOOT_PRECISION_BUILD") == "1":
    for package in ("transformers", "av", "safetensors", "tokenizers", "huggingface_hub", "torchvision", "kernels"):
        datas += collect_data_files(package)
        datas += copy_metadata(package, recursive=True)
    for model in ("oneformer", "swin", "clip", "auto"):
        hiddenimports += collect_submodules(f"transformers.models.{model}")
    # Transformers discovers its lazy exports by scanning the installed .py files.
    datas += collect_data_files("transformers", include_py_files=True, includes=["**/*.py"])
    # SciPy's legacy PyInstaller hook only lists the pre-1.18 vendoring path.
    hiddenimports += collect_submodules("scipy._external.array_api_compat")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["matplotlib", "pandas", "IPython", "jupyter", "notebook", "tensorboard"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FootTrajectoryCounter",
    console=False,  # 黒い画面を出さない
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="FootTrajectoryCounter", upx=False)

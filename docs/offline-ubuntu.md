# Ubuntu オフライン環境の構築

## 対応条件

| 項目 | 基準 |
| --- | --- |
| OS | Ubuntu 24.04 LTS x86_64 を導入基準とする。Ubuntu 22.04 LTS は CPython 3.12 と OS 側依存を用意し、同じ手順で実機確認する。開発検証は Debian 13 x86_64 CPU |
| Python | CPython 3.12、`venv` が利用可能。上流の調査用環境とは分ける |
| PyTorch | 2.8.0 / torchvision 0.23.0。CPU 用と CUDA 12.8 用の独立した wheelhouse |
| NVIDIA GPU | CUDA 12.8 Update 1 のドライバー条件として Linux 570.124.06 以上を導入目安とする。GPU の SM への対応と動作は `nvidia-smi` と実機の `check`・短尺動画で確認。[NVIDIA CUDA 12.8.1 リリースノート](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html) · [PyTorch 公式 wheel](https://pytorch.org/get-started/previous-versions/#v280) |
| OS ライブラリ | `libseccomp2`、OpenCV 用の `libgl1` と GLib。GUI を使う場合は Python 3.12 対応 Tk。Ubuntu 24.04 の代表パッケージは `python3.12-venv libseccomp2 libgl1 libglib2.0-0t64 python3-tk` |
| CUDA Toolkit | 標準プロファイルは CUDA ランタイム、cuDNN 等を wheel に含む。別途 Toolkit を使うのは CUDA 拡張のビルド時。GPU ドライバーは OS 側で準備 |

GPU メモリの開始目安と候補別の依存関係は [モデル調査](model-selection.md) に記載した。Ubuntu 側のパッケージやドライバーは同じ Ubuntu 版・CPU アーキテクチャ向けの署名済み配布元から依存分も含めて取得する。対象機に必要なものはオンライン準備時に `--include system/ファイル名.deb=/path/to/ファイル名.deb` でバンドルに加えられる。Ubuntu の既存構成に応じたシステムパッケージ導入は管理者が行う。

## オンライン PC

同じ Linux x86_64・CPython 3.12 の環境で、開発ブランチのルートから実行する。CPU 用の転送物を作る場合は `--profile cpu` を指定する。`--motip` は MOTIP の公開重みと公式ソースを追加する。資産は無料の公式配布元を使う。

```bash
python3.12 scripts/offline_bundle.py prepare /transfer/foot-precision \
    --profile cu128 --motip
python3.12 scripts/offline_bundle.py verify /transfer/foot-precision
```

バンドルには実行ソース、TOML、対応する wheel、公式重み、各 wheel のライセンス・METADATA、導入手順、`SHA256SUMS` が入る。MOTIP には固定コミットのソースとライセンス、推論用パッチの SHA-256 も入る。既に取得済みの重みがある場合は `--assets-cache` のディレクトリで再利用でき、公開重みの固定 SHA-256 と照合する。準備中はモデル・wheel のサイズに応じた一時ディスク容量が必要。CPU + MOTIP の検証バンドルは約 1.4 GiB。CUDA プロファイルは CUDA ライブラリ分も確保する。

## オフライン PC

バンドルを全体ごとコピーする。venv と出力はバンドルの外に作成する。バンドルの再検証を可能にするため、実行時は Python のバイトコードを生成しない。

```bash
cd /transfer/foot-precision
bash scripts/install_offline.sh . ~/foot-precision-venv
source ~/foot-precision-venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1

nvidia-smi
bash scripts/check_environment.sh --config configs/precision-yolo.toml
bash scripts/smoke_test.sh configs/precision-yolo.toml /videos/person-short.mp4 /results/smoke
```

venv のパスは利用者が書き込める場所を選ぶ。CPU で確認する場合は最後の2コマンドに `--device cpu` を加える。スモークテストは人物の足元が画面内にはっきり映る数秒の動画を使い、追跡件数、8ファイル、既存セッション互換、解像度・FPS・表示時刻・フレーム数を検証する。CUDA 使用時は同じ短尺動画で利用予定の RF-DETR や MOTIP も検証し、ピークメモリと選定対象のカメラ映像を確認する。

高精度 CLI はモデルのロード前に Linux seccomp を適用し、IP ソケット作成を子プロセスを含め制限する。重みはローカルファイルが必須で、Ultralytics 自動導入・HF アクセスも環境変数で無効化する。導入スクリプトは全ファイルの SHA-256 を照合し、pip を `--no-index` で実行する。TOML、モデル・重み、バンドルは信頼できる取得元から用意する。

### MOTIP の CUDA 拡張を追加する場合

標準経路は公式の PyTorch 参照演算を使用し、CUDA 拡張のビルドは任意。ビルド用オンライン PC は CUDA 12.8 Toolkit、対応 GCC、ビルド先と同じ Python/PyTorch/CUDA ABI、NVIDIA GPU を使う。対象 GPU の SM に合わせて `TORCH_CUDA_ARCH_LIST` を指定する。

```bash
# cu128 の検証用 venv を有効化して実行。8.6 は例。
TORCH_CUDA_ARCH_LIST=8.6 bash scripts/build_motip_extension.sh \
    /transfer/foot-precision/repos/MOTIP /transfer/extension-wheel
```

出力された wheel と上流ライセンスを、最終バンドル準備時の `--include extensions/<wheel名>=<wheelのパス>` と `--motip` で含める。導入スクリプトは同梱拡張をローカルからインストールする。ネイティブ版であることを必須にする場合は別名の TOML をバンドル外に用意し、パスを絶対パスにして `end_to_end.options.argv` へ `"--native-attention"` を加える。CUDA 拡張のビルド・ロードと NVIDIA 上での推論は未検証。Python 参照演算による MOTIP の CPU 推論は確認済み。

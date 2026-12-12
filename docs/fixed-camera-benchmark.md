# 固定カメラでの構成比較

この文書は初回の計測記録。現在の高精度CLIは、追加比較で元映像からの補正前 HOTA が最大だった MMPedestron＋OC-SORT を既定に採用している。 [追加の比較結果](expanded-model-benchmark.md)

## 採用構成

昼夜の同じ2区間で14構成を比較し、**YOLO26x（1280 px、外部NMS）＋BoT-SORT（ローカルの YOLO26n-cls 外観特徴、カメラ動き補正なし）** を推奨構成に採用した。設定は [configs/precision-yolo.toml](../configs/precision-yolo.toml)。補正前・補正後の両方で HOTA が最も高かった。

| 構成（同じ2区間、各30フレーム） | 補正前 HOTA | IDF1 | MOTA | IDSW | 補正後 HOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26x 1280＋BoT-SORT＋外観特徴 | **54.44** | **56.38** | 31.15 | **0** | **53.51** |
| YOLO26x 1280＋OC-SORT | 53.58 | 55.21 | 30.38 | 1 | 52.49 |
| YOLO26x 1280＋ByteTrack | 53.43 | 55.40 | 31.24 | 1 | 52.29 |
| RF-DETR Large 896＋BoT-SORT＋外観特徴 | 50.09 | 53.26 | 32.28 | 2 | 48.48 |
| RF-DETR Large 704＋OC-SORT | 48.87 | 49.97 | 27.44 | 0 | 47.28 |
| RF-DETR Large 704＋BoT-SORT＋外観特徴（従来構成） | 48.57 | 49.73 | 26.62 | 1 | 46.91 |

推奨構成は従来構成に対して HOTA が **5.87ポイント**、IDF1 が **6.65ポイント** 高く、見逃しが 1,401 枠から 1,193 枠に減った。誤検出は 218 枠から 304 枠に増えた。MOTA を含む全構成・全区間の値は [計測結果CSV](fixed-camera-results.csv) を参照。

### 別カメラでの確認

手前の人物が画面を大きく横切る MOT17-09 の確認用30フレームでは、RF-DETR＋OC-SORT が推奨構成を上回った。IDSW は4件対10件。確認用区間も含めた3区間の平均 HOTA は、推奨構成が **57.28**、RF-DETR＋OC-SORT が **54.87**、従来構成が **53.94**。

| 構成（確認用30フレーム） | 補正前 HOTA | IDF1 | MOTA | IDSW | 補正後 HOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Large 704＋ByteTrack | 66.96 | 80.81 | 69.62 | 5 | 66.68 |
| RF-DETR Large 704＋OC-SORT | 66.87 | 81.21 | 69.35 | 4 | **66.88** |
| RF-DETR Large 704＋BoT-SORT＋外観特徴 | 64.68 | 77.44 | 67.47 | 11 | 65.63 |
| YOLO26x 1280＋BoT-SORT＋外観特徴 | 62.96 | 76.29 | 56.45 | 10 | 63.59 |

近距離の横切りが多い固定カメラで比較に使える [RF-DETR＋OC-SORT の設定](../configs/precision-rfdetr-ocsort.toml) も追加した。

## 評価条件

| 区間 | 元動画のフレーム（1始まり、両端を含む） | 用途 |
| --- | --- | --- |
| MOT17-02-FRCNN | 101–130（追跡器比較 101–160） | 昼間の広場、遠景の小人物 |
| MOT17-04-FRCNN | 601–630（追跡器比較 601–660） | 夜間の歩行者通り、人数密度が高い区間 |
| MOT17-09-FRCNN | 201–230（RF-DETR の追跡器比較 201–260） | 別カメラでの確認用区間、手前の人物による遮蔽 |

いずれも MOT17 train のRGB映像を使う。FRCNN は配布アーカイブ内の映像ディレクトリ名で、検出は各実験のモデルで行う。検出器の組み合わせを比較する共通区間は各30フレーム。RF-DETR Large 704 px の追加の追跡器比較は各60フレーム。別カメラでの推奨構成の確認は30フレーム。各区間内は元解像度・元FPSで全フレームを解析した。同じ検出器の追跡器比較では、同じ検出枠とスコアを再利用した。実行環境は Debian 13 x86_64、CPU、Python 3.12。 [MOT17 公式データ](https://motchallenge.net/data/MOT17/)

MOT17 の公式 TrackEval 前処理で評価対象外の人物を扱った。各区間の HOTA、IDF1、MOTA は百分率で、2区間を同じ重みで平均した。IDSW は合計。追跡器選定には補正前の HOTA を優先し、同値の場合は IDF1 の高い順、次に IDSW の少ない順とした。足元補正後の結果は、枠が画面端で切れた人物を除く処理の影響を確認するため併記する。 [TrackEval](https://github.com/JonathonLuiten/TrackEval)

## 長い区間での追跡器比較

RF-DETR Large 704 px の検出枠を共用した。追跡を開始する確信度を下げた ByteTrack は昼夜の2区間平均で HOTA をわずかに改善した一方、ID Switch が増えた。別カメラの60フレームでは、OC-SORT が確信度調整前の ByteTrack と従来の BoT-SORT を HOTA と IDF1 で上回った。

| RF-DETR Large 704 px の追跡器 | 02＋04 HOTA | 02＋04 IDF1 | 02＋04 IDSW | 09 HOTA | 09 IDF1 | 09 IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 47.61 | 50.61 | 5 | 66.53 | 84.06 | 7 |
| ByteTrack | 47.56 | 50.71 | 4 | 65.83 | 82.38 | 7 |
| ByteTrack（high 0.20 / new 0.25） | 47.83 | 51.16 | 13 | 65.12 | 80.94 | 8 |
| ByteTrack（high 0.15 / new 0.20） | 47.83 | 51.27 | 14 | 64.77 | 80.48 | 9 |
| BoT-SORT＋外観特徴（従来構成） | 47.24 | 49.53 | 9 | 60.76 | 75.23 | 25 |

## 再計測

公式アーカイブの `MOT17/train/<シーケンス>/img1` と `gt/gt.txt` を使う。連番JPEGをそのまま MKV に格納し、元画像の再圧縮を避ける。次の例では `fps` を同じシーケンスの `seqinfo.ini` の `frameRate` に合わせる。

```bash
seq=MOT17-02-FRCNN
start=101
count=30
fps=30
mkdir -p /input /ground-truth/"$seq"
ffmpeg -framerate "$fps" -start_number "$start" \
  -i "MOT17/train/$seq/img1/%06d.jpg" -frames:v "$count" -c:v copy "/input/$seq.mkv"
awk -v start="$start" -v count="$count" 'BEGIN{FS=OFS=","}
  $1>=start && $1<start+count {$1=$1-start+1;print}' \
  "MOT17/train/$seq/gt/gt.txt" > "/ground-truth/$seq/gt.txt"
```

構成ごとに同じ動画を解析し、`/runs/<構成名>/<シーケンス名>/` に各結果を保存する。すべての構成で `raw_mot.txt` と `tracks_mot.txt` を出力する。入力の映像 SHA-256 とフレーム数は集計時にも照合する。

```bash
python -B -m foot_overlay.high_precision analyze --device cpu \
  --config configs/precision-yolo.toml -o /runs/yolo1280-bot-reid \
  /input/MOT17-02-FRCNN.mkv /input/MOT17-04-FRCNN.mkv
```

CSV の `rf704` は `precision-rfdetr.toml`、`rf896` は同設定の `detector.options.resolution = 896` を使う。`yolo1280` は `precision-yolo.toml` の検出設定。追跡器は `tracker` の各テーブルを置き換える。`bot`／`bot-reid` は `botsort`、`byte` 系は `bytetrack`、その他は CSV の追跡器名を backend に指定する。`tracker.assets.reid` を設定するのは `bot-reid`、`tracktrack`、`deepocsort` の3つで、重みは `yolo26n-cls.pt`。`tracker.options` は既定値を使い、`byte-balanced` と `byte-sensitive` だけ上の表の high／new を設定した。


```bash
python -B scripts/rank_mot17_runs.py --runs /runs --gt-root /ground-truth \
  --seq MOT17-02-FRCNN:30 --seq MOT17-04-FRCNN:30 --out-dir /results/mot17
```

MOT17 の短い区間による構成選択である。別解像度や視点、長時間の再出現、設置先での通過カウントの精度は、対象カメラの正解付き動画で確認する。

## 指定候補の実行範囲

下表は初回比較時の実行範囲。原著 TrackTrack の関連付け、Co-DETR、McByte などの後続計測は [追加候補の実測](expanded-model-benchmark.md) に記録した。

| 構成 | この検証での扱い |
| --- | --- |
| RF-DETR Large、YOLO26x | 公開重みを使う検出器として比較。YOLO26x は確認時点で配布されている Ultralytics の大型検出モデル。[RF-DETR](https://github.com/roboflow/rf-detr) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) |
| BoT-SORT、ByteTrack、TrackTrack | 共通の検出枠を入力に関連付けを比較。TrackTrack は Ultralytics 8.4.234 の実装を使う。原著の組み合わせである YOLOX＋FastReID、および予測器内部から受け取るNMS除外枠の復活は評価範囲外。[Ultralytics TrackTrack](https://github.com/ultralytics/ultralytics/blob/v8.4.234/ultralytics/trackers/track_tracker.py) · [原著のコード](https://github.com/kamkyu94/TrackTrack) |
| MMPedestron | 実推論未実施。公式導入は CUDA 10.1 と CPython 3.6 用の MMCV wheel を指定する。[公式導入スクリプト](https://github.com/BubblyYi/MMPedestron/blob/HEAD/env_deploy.sh) |
| InternImage-H | 実推論未実施。CB-InternImage-H の検出器は DCNv3 を使い、公開値に対応する 2.18B モデルの FP32 パラメータだけで約 8.1 GiB を要する。[公式検出モデル表](https://github.com/OpenGVLab/InternImage#object-detection) |
| Co-DETR | 実推論未実施。公式が検証した Python 3.7.11、PyTorch 1.11、CUDA 11.3 と対応する MMCV の独立環境が必要。[公式導入手順](https://github.com/Sense-X/Co-DETR#install) |
| DualTemporalMOT | 実推論未実施。公式の PyTorch 2.0／CUDA 11.8 用演算と個別の追跡重みが必要。[公式実装](https://github.com/altkddhfcjs/DualTemporalMOT) |
| FDTA | 実推論未実施。公式環境は PyTorch 2.4 と Deformable Attention のCUDA演算を指定する。外部の深度マップは学習時の教師データで、公式の推論器は RGB 画像を入力する。[公式実装](https://github.com/Spongebobbbbbbbb/FDTA) |
| CAMELTrack | 実推論未実施。公式追跡重みに加え、TrackLab、ReID、選んだ設定に応じた検出器・姿勢モデルの重みが必要。[公式依存関係](https://github.com/TrackingLaboratory/CAMELTrack/blob/HEAD/pyproject.toml) |
| McByte | 実推論未実施。検出器、SAM、マスク伝搬の Cutie を含む環境と対応重みが必要。[公式実装](https://github.com/tstanczyk95/McByte) |

MOTIP は公開重みでの短尺スモークテストを実施済み。今回の比較区間では CPU での実行時間が長く、2区間の順位表には含めていない。

公開評価値とライセンスは [モデル調査](model-selection.md) に記録した。実測した構成の順位に、異なる条件の論文値は混ぜていない。

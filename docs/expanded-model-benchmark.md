# 追加の公開モデル実測

映像から人物検出を実行した構成では、3区間各8フレームの補正前 HOTA が最も高かったのは **MMPedestron CrowdHuman＋OC-SORT（64.76）**。補正後では MMPedestron＋BoT-SORT が63.17で最高だった。公開済みの人物枠・特徴を使う構成では、3区間各30フレームで **CAMELTrack（77.16）** が最高だった。 [追跡の全計測結果CSV](expanded-model-results.csv) · [人物検出の計測結果CSV](expanded-detector-results.csv)

高精度CLIの既定には、補正前 HOTA の首位だった MMPedestron＋OC-SORT を採用した。統合後は純正 MMCV-full 1.7.0 と PyTorch 1.13.0 の CPU 環境で同じ24フレームを再解析した。補正前 HOTA 64.7613、IDF1 75.7991、MOTA 57.1205、IDSW 1、補正後 HOTA 63.1104 を再現した。 [採用設定](../configs/precision-mmpedestron.toml) · [オフライン導入](offline-ubuntu.md)

## 比較範囲

[MOT17での前回比較](fixed-camera-benchmark.md) と同じ3つの開始位置（02の101、04の601、09の201）を使った。各30フレームの評価区間は101–130、601–630、201–230。各8フレームの比較には同じ区間の先頭8フレーム（101–108、601–608、201–208）を使った。すべて1920×1080、30 FPSで、区間内のフレームを連続して解析した。

TrackEval の MOT17 前処理を使い、HOTA・DetA・AssA・IDF1・MOTA は3区間の単純平均、IDSW は合計。各構成で同じ映像の SHA-256 とフレーム数を照合した。表の HOTA などは補正前の人物枠を評価し、補正後の値は別列に示す。 [評価コード](../scripts/rank_mot17_runs.py)

開発環境は Debian 13、割り当て CPU 2コア相当、メモリ上限8 GiB。NVIDIA デバイスを確認できなかったため、この実測はCPUで行った。各モデルの推論ではネットワークアクセスを制限し、事前取得した重みだけを使用した。

## 原著 TrackTrack の関連付け

公式リポジトリのコミット `ee7f1c5fcbdcac48ed8bfab38d52c0006bf304da` の `3. Tracker/trackers` を使用。両構成で同一の YOLO26x（1280 px）の検出枠と YOLO26n-cls の外観重みを用いた。TrackTrack には各区間に対応する公開済みカメラ動き推定を渡し、同じ検出枠を使用したため別NMSしきい値の候補枠の復活は使わなかった。high 0.25、new 0.35、match 0.70で、公式関連付けループの出力をそのまま評価した。 [TrackTrack原著コード](https://github.com/kamkyu94/TrackTrack/tree/ee7f1c5fcbdcac48ed8bfab38d52c0006bf304da)

| 構成（3区間、各30フレーム） | HOTA | IDF1 | MOTA | IDSW | 補正後 HOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26x＋BoT-SORT＋外観特徴 | **57.28** | **63.02** | 39.58 | 10 | **56.87** |
| RF-DETR Large＋ByteTrack（high 0.20 / new 0.25） | 55.29 | 61.24 | 41.03 | 10 | 54.17 |
| RF-DETR Large＋ByteTrack（high 0.15 / new 0.20） | 54.99 | 61.33 | 40.35 | 10 | 53.91 |
| RF-DETR Large＋OC-SORT | 54.87 | 60.38 | 41.41 | 4 | 53.81 |
| RF-DETR Large＋ByteTrack | 54.79 | 60.14 | 41.35 | 5 | 53.65 |
| RF-DETR Large＋BoT-SORT＋外観特徴 | 53.94 | 58.97 | 40.24 | 12 | 53.15 |
| YOLO26x＋原著 TrackTrack 関連付け＋外観特徴 | 53.88 | 60.11 | 37.05 | 6 | 53.42 |

同じ3区間では、原著の TrackTrack 関連付けに切り替えると IDSW は10件から6件に減った一方、HOTA は3.40ポイント下がった。

## CAMELTrack

公式実装 `bc1c261075b0beacfe71c2896453be83643153c8` と公開された MOT17 専用チェックポイントの全232項目を読み込んだ。著者公開の `mot17-train.pklz` から人物枠、検出信頼度、姿勢、外観特徴を抽出し、公式の関連付けを3区間の各30フレームで実行した。キャッシュの既存IDと追跡済みの枠は関連付けへの入力から除外した。信頼度しきい値は0.40、追跡開始しきい値は0.60、MOT17 の類似度しきい値は0.475。 [CAMELTrack公式実装](https://github.com/TrackingLaboratory/CAMELTrack/tree/bc1c261075b0beacfe71c2896453be83643153c8) · [公開チェックポイントと特徴キャッシュ](https://huggingface.co/trackinglaboratory/CAMELTrack/tree/main)

学習済みの関連付けに公式特徴を組み合わせた結果は HOTA **77.16**、IDF1 **88.12**、MOTA **78.40**、IDSW **8**。補正後 HOTA は76.29。公式手順では MOT17 専用重みを train＋val で学習して test で評価する。今回の区間は MOT17 train に由来するため、この組み合わせの値には学習区間との重複があり得る。新規動画からの検出・姿勢推定・特徴抽出も別途検証が必要。 [公式の学習手順](https://github.com/TrackingLaboratory/CAMELTrack#-reproducing-the-paper-results-two-stage-training)

| 構成（3区間、各30フレーム） | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | 補正後 HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 公式特徴＋CAMELTrack | **77.16** | **71.19** | **85.14** | **88.12** | **78.40** | **8** | **76.29** |
| 同じ人物枠＋BoT-SORT（high 0.40 / new 0.60） | 74.59 | 70.88 | 80.26 | 85.01 | 77.11 | 18 | 74.12 |
| 同じ人物枠＋OC-SORT | 74.15 | 68.92 | 81.40 | 84.95 | 74.72 | 16 | 73.94 |
| 同じ人物枠＋BoT-SORT（標準しきい値） | 72.94 | 67.24 | 80.78 | 83.03 | 71.40 | 30 | 72.89 |
| YOLO26x＋BoT-SORT（標準しきい値） | 57.28 | 43.15 | 79.86 | 63.02 | 39.58 | 10 | 56.87 |

共通の人物枠で高信頼・新規ID開始のしきい値をそろえると、CAMELTrack が BoT-SORT より HOTA で2.57ポイント高く、IDSW が10件少なかった。BoT-SORT の外観特徴には標準と同じ YOLO26n-cls を用いた。標準しきい値の BoT-SORT で人物枠を差し替えると HOTA は57.28から72.94になった。

使用したチェックポイントの SHA-256 は `745fece2603daa277a643e500fbc302df18a2771f8e69c6fa954153be89dbbe8`。キャッシュの取得元は `mot17-train.pklz` で、配布元が示すアーカイブ全体の SHA-256 は `67b216ac7b611310f0c9455556bd36032d4f06b0df1228bec3835173f55d53ea`。必要なメンバーを取得し、ZIP の CRC を検証した。

## Co-DETR

OpenMMLab が配布する Co-DINO R50 36エポック版を使用。実装は MMDetection 3.3.0（コミット `44ebd17b145c2372c4b700bfb9cb20dbd28ab64a`）、CPU 環境は Python 3.11、PyTorch 2.0.0、MMCV 2.1.0、MMEngine 0.10.7。重みの SHA-256 は `fe5a682982d977ae47ba06b14cde5fecb6985aa2fb78da349a59271c12e46f8c`。公式入力設定で MOT17-02 の先頭1フレームの推論が完了し、信頼度0.05以上の人物枠84件を取得した。 [公式構成と重み](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/projects/CO-DETR)

## MMPedestron

公式実装 `6e0beccedff6d436c7d8ad7b0bf3620788e85761` の CrowdHuman 設定と公式重みを使用。SHA-256 は `d72676b22b6796de8be8420457de3c9f122190deb5c5c3ae5645790bd2eacbc9`。公式の CrowdHuman 設定に従い両入力に同じRGBを渡した。Python 3.11、PyTorch 2.0、MMDetection 2.26、MMCV 1.7 の Python 実装に MMCV 2.1 のコンパイル済み拡張を組み合わせ、変形Attentionは CPU の参照演算をクエリ単位で分割した。公開重みは PyTorch 2.8 の `weights_only` で読み出し、テンソルだけを保存し直した。変換後の970のテンソルをモデルと厳密照合した。 [CrowdHumanの公式設定](https://github.com/BubblyYi/MMPedestron/tree/6e0beccedff6d436c7d8ad7b0bf3620788e85761/configs/mmpedestron/crowdhuman) · [公式重み一覧](https://github.com/BubblyYi/MMPedestron#model-zoo)

## McByte

公式実装 `a7b56f7d8085be0fd81677b5b35c1fef96a755f9` に、YOLO26xの保存済み検出枠を入力した。公開学習済みの SAM ViT-B と Cutie-base-mega を使い、Cutie の短辺を512 px、カメラ動き補正を無効、検出しきい値を0.25とした。CPU実行用にデバイス指定と NumPy の型エイリアスを調整し、Cutie の学習済みチェックポイント内のパラメータを照合してからロードした。02の第2フレームで13個のマスクが伝搬されたことを実ログで確認した。 [McByte公式実装](https://github.com/tstanczyk95/McByte/tree/a7b56f7d8085be0fd81677b5b35c1fef96a755f9) · [Cutieの公開重み](https://github.com/hkchengrex/Cutie/releases/tag/v1.0)

| 重み | SHA-256 |
| --- | --- |
| SAM ViT-B | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |
| Cutie-base-mega | `9c05402ee36d3a356fb72715d263ba7e1ea06ad3bada48c1306491792da43023` |

## DualTemporalMOT

公式実装 `65dcd44a4a9c7c94478800b585ef52fe48d337b1` と `dancetrack_mix_ablation.pth`（SHA-256 `fb6197a226317183c218c6a9f2100d0834b5443f131080397694c9e604c3bd4d`）を使用。公開フォルダの MOT17 用ファイルはエンコーダー重みで、取得できた End-to-End の追跡重みは DanceTrack 用だった。RGB の短辺360・長辺上限640 px、FP32で、3区間各8フレームを追跡した。変形Attentionは公式の PyTorch 参照演算を使い、時系列Attentionマスクを入力と同じデバイスに置いた。公開コードが要求する `score` キーは重みに含まれないため、保存済みの `score_thresh=0.70` を採用した。 [公式実装](https://github.com/altkddhfcjs/DualTemporalMOT/tree/65dcd44a4a9c7c94478800b585ef52fe48d337b1) · [公式の重み一覧](https://github.com/altkddhfcjs/DualTemporalMOT#pre-trained-models)

## FDTA

公式実装 `b3b3b778acf93fa4269663b5ea1fd1d5ff8c6730`、DanceTrack 公式重み（SHA-256 `8fed9a07ab281e1cc733aa3d89a5f22c06ad3985ae5be35ba184ca1ca8bc56c9`）を使用。RGB の短辺360・長辺上限640 px、FP32で、モデルの内部深度推定と公式 `RuntimeTracker` の `object-max` 割り当てを実行した。信頼度しきい値0.30、新規IDのしきい値0.60、ID予測のしきい値0.20。変形Attentionは推論時に PyTorch 参照演算を使い、学習用深度損失の初期化を CPU 上に置いた。 [公式実装](https://github.com/Spongebobbbbbbbb/FDTA/tree/b3b3b778acf93fa4269663b5ea1fd1d5ff8c6730) · [公式重み](https://huggingface.co/Spongebobbbbbbbb/FDTA/tree/main/checkpoints)

## 各8フレームの共通比較

Co-DETR と MMPedestron の比較時のリサイズ上限は640×384 px、縦横比を維持した。モデル入力の解像度は YOLO26x が1280 px、RF-DETR Large が704 px。検出器の評価は追跡器に入力する人物枠を対象に、MOT17 の評価対象の人物アノテーションを使い、COCO形式（最大100件/フレーム）で AP と AP50 を算出した。人物の足元位置の誤差は測っていない。

MMPedestron と YOLO26x の統合も試した。IoU 0.60 以上の枠を一対一で対応付け、座標は検出信頼度で加重平均し、対応した枠のスコアは2モデルの単純平均とした。対応のない枠は信頼度を0.75倍して残し、BoT-SORT で追跡した。

| 構成（3区間、各8フレーム） | HOTA | IDF1 | MOTA | IDSW | 補正後 HOTA |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMPedestron＋OC-SORT | **64.76** | **75.80** | **57.12** | 1 | 63.11 |
| MMPedestron＋BoT-SORT＋外観特徴 | 64.50 | 75.60 | 56.53 | 1 | **63.17** |
| MMPedestron＋YOLO26xの検出枠統合＋BoT-SORT | 61.17 | 68.35 | 43.03 | 9 | 59.97 |
| YOLO26x＋BoT-SORT＋外観特徴 | 57.83 | 61.95 | 38.38 | 0 | 57.08 |
| YOLO26x＋McByte | 57.45 | 62.30 | 39.61 | 0 | 56.75 |
| RF-DETR Large＋ByteTrack（high 0.20 / new 0.25） | 56.84 | 62.02 | 39.77 | 0 | 55.20 |
| Co-DINO R50＋OC-SORT | 53.56 | 58.67 | 37.82 | 0 | 51.67 |
| DualTemporalMOT（DanceTrack重み） | 48.82 | 47.84 | 30.51 | 0 | 45.91 |
| YOLO26x＋原著 TrackTrack 関連付け＋外観特徴 | 44.00 | 50.80 | 28.27 | 0 | 43.22 |
| FDTA（DanceTrack重み） | 40.35 | 40.69 | 22.75 | 0 | 38.42 |

| 検出器（同じ3区間、各8フレーム） | 人物 AP | 人物 AP50 | 人物 AR（上位100件） |
| --- | ---: | ---: | ---: |
| MMPedestron | **37.68** | **69.57** | 46.34 |
| MMPedestron＋YOLO26x の検出枠統合 | 36.72 | 64.54 | **48.68** |
| YOLO26x | 29.30 | 55.11 | 38.54 |
| RF-DETR Large | 28.26 | 54.81 | 37.31 |
| Co-DINO R50 | 26.27 | 53.35 | 35.65 |

MMPedestron＋OC-SORT は、従来の YOLO26x＋BoT-SORT より HOTA で6.93ポイント高く、見逃し枠が339から215に減った。短区間内の IDSW は0件から1件になった。公開特徴を使った構成も同じ8フレームで集計しており、公式人物枠＋BoT-SORT（high 0.40 / new 0.60）が HOTA 79.37、CAMELTrack が79.30だった。 [全構成の計測結果](expanded-model-results.csv)

## GPUでの残りの検証

CB-InternImage-H＋DINO は推論未実施。公式検出チェックポイントの配布サイズは4,362,821,858バイトで、2.18BパラメータのFP32換算は約8.1 GiB。作業環境のメモリ上限は8 GiBで、NVIDIA GPU が割り当てられていなかった。GPU環境で公式のDCNv3を含む独立した環境を用意して評価する。 [公式の検出モデル表](https://github.com/OpenGVLab/InternImage#object-detection)

Co-DETR の Swin-L 版と TrackTrack 原著の YOLOX＋FastReID 一式、CAMELTrack の新規動画からの全段推論は未計測。期間の長い遮蔽や再出現、設置先カメラの精度も未計測。

# 柱・通路の認識とカウント線候補

固定カメラの柱・通路認識には **OneFormer Swin-L（ADE20K）** を採用した。柱と歩行面の IoU を同じ重みで平均すると、比較した公開モデル3種類で最高の 70.99% だった。柱の誤検出は候補線を分断するため、歩行面と柱を両方評価した。[公式実装と学習済みモデル](https://github.com/SHI-Labs/OneFormer#ade20k) · [採用した重みと設定](https://huggingface.co/shi-labs/oneformer_ade20k_swin_large/tree/4a5bac8e64f82681a12db2e151a4c2f4ce6092b2)

## 実推論の比較

ADEChallengeData2016 の検証画像22枚を、同梱のシーン分類一覧の順に事前選択した。空港ターミナル8枚、廊下8枚、ロビー4枚、アトリウム1枚、商業施設1枚で、柱のある画像は6枚。各モデルの公式 ADE20K 重みを CPU で実行し、同じ画像、入力寸法、正解マスクを使った。画像の縦横比を保ち、短辺512・長辺上限768を目安にリサイズした。原寸画像のラベル付き画素を集計し、クラス別に IoU = TP / (TP + FP + FN) を求めた。[ADE20K 公式データ](https://groups.csail.mit.edu/vision/datasets/ADE20K/) · [画像別の集計 CSV](scene-benchmark.csv)

| モデル | 柱 IoU | 床 IoU | 歩行面 IoU | 柱・歩行面の平均 IoU |
| --- | ---: | ---: | ---: | ---: |
| **OneFormer Swin-L** | **56.96%** | **86.32%** | 85.02% | **70.99%** |
| Mask2Former Swin-L | 54.40% | 85.59% | **86.18%** | 70.29% |
| SegFormer-B5 | 28.29% | 82.99% | 82.61% | 55.45% |

柱は ADE20K の `column, pillar` を使う。歩行面は床、歩道、小道、階段、階段室、エスカレーター、段差をひとつにまとめる。通路としての利用は、歩行面と実際の足元軌跡を組み合わせて判断する。テスト対象は静止画22枚で、ユーザーの設置先での認識精度・人数の改善量・GPU メモリ使用量は未計測。

CPU バンドルの新規仮想環境へネットワーク遮断下で導入し、短い MKV から既存の追跡 CSV・JSON・動画とシーンマスクを一括生成した。柱のある ADE20K 画像とテスト用の足元軌跡を使った別の検証では、シーン認識の適用前は上位3候補中2本が柱に重なり、適用後は3候補とも柱を回避した。

OneFormer の公式実装と使用したモデルカードは MIT。Mask2Former の公式実装も MIT。SegFormer は NVIDIA の非商用研究・評価条件に従って比較した。ADE20K の画像を使って再評価する場合はデータセットの配布条件に従う。[OneFormer LICENSE](https://github.com/SHI-Labs/OneFormer/blob/4962ef6a96ffb76a76771bfa3e8b3587f209752b/LICENSE) · [Mask2Former LICENSE](https://github.com/facebookresearch/Mask2Former/blob/main/LICENSE) · [SegFormer LICENSE](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)

比較を再実行するには、展開した ADEChallengeData2016 と各モデルのローカルディレクトリを指定する。OneFormer ではバンドルと同じトークナイザーおよび `ade20k_panoptic.json` を揃える。比較モデルの重みは公開元からオンライン準備時に取得する。[Mask2Former の重み](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic/tree/aa25c92404a40599614215e76514c79b427c7527) · [SegFormer の重み](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640/tree/739f5d4692954e4a185eac280dec1ba5a7d52f1d)

```bash
python -m scripts.benchmark_scene /data/ADEChallengeData2016 recheck.csv \
    --model /models/oneformer --model /models/mask2former --model /models/segformer
```

## 使い方

1. [Ubuntu オフライン導入](offline-ubuntu.md) に従い、`prepare` に `--scene` を付けたバンドルを準備する。既定モデルはバンドル内の `models/scene` に入る。
2. 新しい動画には既存の `analyze` コマンドを使う。ローカルモデルがあればシーン認識も実行される。既存結果には次の `scene` コマンドを使う。元映像を省略した場合は `first_frame.png` を使う。検証済みの CPU では `--device cpu` を指定できる。
3. GUI の「③ 候補」で線を再計算するか、既存の `--suggest` を使う。

```bash
python -m foot_overlay.high_precision scene /results/hall --video /videos/hall.mp4 --device cuda:0
python -m foot_overlay /results/hall --suggest --suggest-mode flow
```

動画では、フレーム番号で等間隔に最大5枚を選んで画素ごとの過半数を採用する。観測が割れる画素は未判定として扱う。固定カメラで柱や床が一時的に隠れる場面への対策で、人物追跡は従来どおり全フレームを処理する。線が柱に重なる箇所で候補を分割し、通過人数・信頼度・重複が同等なら、歩行面上の割合が高い線を優先する。採用済みのカウント線は手動で編集できる。

結果フォルダの `scene_overlay.png` では柱がオレンジ、歩行面が緑。GUI の候補画面と `suggestions.png` にもこの色を表示する。`scene_layout.npz` に元画像と動画の SHA-256、使用フレーム、モデル資産の SHA-256 とマスクを保存する。モデルを入れ替える場合は `scene --model` または `analyze --scene-model` に ADE20K 用ローカルモデルを指定する。新規の解析で認識を省略する場合は `analyze --no-scene` を使う。

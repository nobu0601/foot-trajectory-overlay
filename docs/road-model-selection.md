# 道路認識を使うカウント線候補

柱・屋内通路の検知は OneFormer で実装済み。歩道はその歩行面マスクに含まれる。以下は車道や横断歩道の個別識別を対象とする設計案。[柱・通路のモデル比較と実装](scene-layout.md)

固定カメラで歩行者を数える用途では、道路認識の第一候補を **Mask2Former Swin-L（Cityscapes）** とする。公開チェックポイントが車道 `road` と歩道 `sidewalk` を画素単位で区別する。モデルと前処理をローカルにそろえ、背景の道路・歩道を取得して、既存の足元軌跡と組み合わせる。横断歩道の範囲まで区別する必要があるカメラでは、Mapillary Vistas 版を比較する。 [Mask2Former公式モデル表](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#cityscapes-model-zoo) · [公開重み・ラベル](https://huggingface.co/facebook/mask2former-swin-large-cityscapes-semantic/tree/062c2c0cf95dd6080a50b56ffc1fe2ad2d63513e)

## 候補

| 構成 | 利用できる区分 | 運用・比較上の注意 |
| --- | --- | --- |
| Mask2Former Swin-L（Cityscapes） | 車道、歩道。人物・車両も別区分 | 公式の Cityscapes セマンティック分割は全クラス mIoU 83.3。横断歩道専用クラスなし。Transformers 用の公開 `safetensors` と設定を固定し、ローカルから読める。コードは MIT。 [公式モデル表](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#cityscapes-model-zoo) · [コードライセンス](https://github.com/facebookresearch/Mask2Former/blob/main/LICENSE) · [Cityscapes利用条件](https://www.cityscapes-dataset.com/license/) |
| OneFormer Swin-L（Mapillary Vistas） | 車道、歩道、歩行者エリア、横断歩道、縁石 | Mapillary Vistas 用の公開重みと著者設定がある。車道と横断歩道を分けたい場合の候補。公式実装は Detectron2 系で、オフライン用の依存関係を別途固定する。 [公式重みと設定](https://github.com/SHI-Labs/OneFormer#mapillary-vistas) · [Mapillary Vistasのクラス定義](https://github.com/facebookresearch/Mask2Former/blob/main/mask2former/data/datasets/register_mapillary_vistas.py) · [データセットの利用条件](https://www.mapillary.com/dataset/vistas) |
| SegFormer-B5（Cityscapes） | 車道、歩道 | 軽量な比較基準。公開重みと設定があり、学習済みモデルをオフラインで実行できる。NVIDIA の非商用ライセンスは研究・評価用途に限定する。 [公開重み](https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024) · [ライセンス](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) |

上の mIoU は公開データ上の全クラス指標。固定カメラでの車道・歩道の判定精度、およびカウント線の品質は別途計測する。

## カウント線への利用

1. 固定カメラの代表フレームを複数使い、各画素の車道・歩道・横断歩道の分類を時系列で集約する。人や車で隠れる画素は他フレームの観測を使い、十分な観測がない画素は不確実として扱う。人物追跡は全フレームで行う。
2. 足元軌跡から作る既存の `walk_mask` と道路マスクを照合する。歩道を数える場合は歩道内を通る人流を優先し、道路横断を数える場合は対向する歩道の間を渡る軌跡を対象にする。道路マスクは候補線の端点や順位の評価に使い、歩道の誤分類や欠損がある場所では人流による候補を残す。
3. 既存の `flows.flow_candidates` で人流に直交する候補を作る。`suggest.suggest_lines` が通過人数、重複、誤追跡、信頼度を再評価する。交差点では横断方向・歩道沿いの方向を分け、候補は既存GUIで確認・編集できる形にする。 [既存の人流候補](../foot_overlay/flows.py) · [候補の評価](../foot_overlay/suggest.py)

## 選定の評価方法

固定カメラごとに、昼・夜・雨天、横断歩道の有無、遠景、車両による遮蔽を含む正解付き動画を用意する。同じ追跡結果を入力し、現行の軌跡ベースの候補と道路マスクを使う候補を比較する。

- 画素単位では車道・歩道・横断歩道のクラス別 IoU と、歩道・横断歩道を見落とした割合を測る。
- 実際の用途では上位3候補に採用可能な線が含まれる割合、方向別通過人数の絶対誤差、重複・見逃し、手修正を要する割合を測る。
- 複数の対象外カメラで同じ設定を検証する。交差点の有無や設置先の映像で採用モデルを判断する。

この段階では公式重み・ラベル・評価条件を照合した。道路モデルの実推論とカウント線への組み込みは未実施。

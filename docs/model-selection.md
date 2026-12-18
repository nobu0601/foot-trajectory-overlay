# 人物検出・追跡モデルの調査

2026年12月調査。公式論文・実装・モデルカード・MOTChallenge 公開結果を照合した。表の「公開」は公式配布先を確認したことを示す。初回検証では RF-DETR Large、YOLO26x、YOLO26n-cls、MOTIP DanceTrack の重みを取得し、SHA-256 を記録して読み込んだ。後続の実推論と使用した重みは [追加候補の実測](expanded-model-benchmark.md) を参照。

## 人物検出

| モデル | 公式の評価条件と値 | 重み・ライセンス | 依存関係・固定カメラへの適性 |
| --- | --- | --- | --- |
| MMPedestron (ECCV 2024) | CrowdHuman 人物 AP 97.1、MR 30.8、JI 88.0。COCO-Persons val AP 71.1（微調整版） | CrowdHuman、COCO、マルチモーダル版の重みリンクあり。研究・非商用条件の独自ライセンス | 人物・混雑向けの候補。公式手順は CUDA 10.1 と改変 MMDetection。固定 RGB カメラには RGB 単独設定が必要。[論文](https://arxiv.org/html/2407.10125v1#S5.T2) · [公式実装と配布条件](https://github.com/BubblyYi/MMPedestron) |
| CB-InternImage-H + DINO (CVPR 2023) | COCO test-dev 全クラス AP 65.0、TTA 65.4。2.18B パラメータ、Objects365 事前学習 | 検出設定・チェックポイント公開。実装は MIT | MMDetection、DCNv3 カスタム演算、TTA の計算・メモリが必要。小さい人物への効果はカメラ別に評価。[公式実装とモデル表](https://github.com/OpenGVLab/InternImage#object-detection) |
| Co-DETR / Co-DINO (ICCV 2023) | O365→COCO Swin-L の COCO val 全クラス AP 64.1、test-dev 64.8 | 設定・重み公開。実装は MIT | 公式 MMDetection フォーク・MMCV/CUDA 演算が必要。高解像度の候補。人物固有のカメラ評価が必要。[論文](https://openaccess.thecvf.com/content/ICCV2023/html/Zong_DETRs_with_Collaborative_Hybrid_Assignments_Training_ICCV_2023_paper.html) · [公式モデル表](https://github.com/Sense-X/Co-DETR) |
| RF-DETR Large 2026 | 著者の COCO 2017 val 全クラス AP 56.5（704 px）。同表の YOLO26x は 56.9 | Large 検出重み・実装は Apache-2.0。XL / 2XL 検出は別配布、PML 1.0 | 標準 PyTorch。ローカルチェックポイントから事前学習バックボーン込みで復元できる。固定カメラでの比較基準として採用。[論文](https://arxiv.org/abs/2511.09554) · [公式比較表とライセンス](https://github.com/roboflow/rf-detr) |
| Ultralytics YOLO26x | 公式 COCO val 全クラス AP 57.5（640 px、外部 NMS）、56.9（NMS-free） | 重み・実装は AGPL-3.0。YOLO27l の 60.5 は公開予備値で、確認時点で未リリース | 標準 PyTorch。検出小物体向けに設定は 1280 px。高速化を優先しないため既定構成では外部 NMS を選択。[公式 YOLO26](https://docs.ultralytics.com/models/yolo26/) · [公式 YOLO27 公開状況](https://docs.ultralytics.com/models/yolo27/) |
| LW-DETR-X | RF-DETR 著者の COCO 2017 val 全クラス AP 56.1（640 px） | 公開重み、実装は Apache-2.0 | 標準 PyTorch 系。導入優先順位は RF-DETR の後。[公式実装](https://github.com/Atten4Vis/LW-DETR) · [COCO 比較表](https://github.com/roboflow/rf-detr) |

COCO 全クラス AP と CrowdHuman 人物 AP は別指標・別データである。同名の COCO 指標でも分割・入力サイズ・評価方法・追加学習データを併記する。対象映像での人物 AP は正解付きの `compare` で測る。

## 人物追跡

HOTA、IDF1、MOTA は百分率、IDSW は件数。MOTChallenge の private detector 提出には検出器側の差も含まれる。表は公式のテスト分割ごとに読む。空欄（—）は参照した公式資料から該当条件の値を確定できなかった項目。

| MOT17 test、private detector | HOTA | IDF1 | MOTA | IDSW | 出典 |
| --- | ---: | ---: | ---: | ---: | --- |
| TrackTrack | 67.1 | 83.1 | 81.8 | 822 | [MOT17 提出](https://motchallenge.net/methods/MOT-9463-10.html) |
| BoT-SORT-ReID | 65.0 | 80.2 | 80.5 | — | [公式実装の表](https://github.com/NirAharon/BoT-SORT#tracking-performance) |
| ByteTrack | 63.1 | 77.3 | 80.3 | 2196 | [MOT17 提出](https://motchallenge.net/methods/MOT-4504-10.html) |
| CAMELTrack（bbox、外観、キーポイント） | 62.4 | — | — | — | [公式モデル表](https://github.com/TrackingLaboratory/CAMELTrack#pretrained-models) |
| DualTemporalMOT（CrowdHuman + train） | 61.5 | 75.1 | 73.8 | — | [著者の報告](https://github.com/altkddhfcjs/DualTemporalMOT#results) |
| McByte | 64.2 | 79.4 | 80.2 | — | [論文表6](https://arxiv.org/html/2506.01373v1#S4.T6) |

| MOT20 test、private detector | HOTA | IDF1 | MOTA | IDSW | 出典 |
| --- | ---: | ---: | ---: | ---: | --- |
| TrackTrack | 65.7 | 80.9 | 78.0 | 741 | [MOT20 提出](https://motchallenge.net/methods/MOT-9463-13.html) |
| BoT-SORT-ReID | 63.3 | 77.5 | 77.8 | — | [公式実装の表](https://github.com/NirAharon/BoT-SORT#tracking-performance) |
| ByteTrack | 61.3 | 75.2 | 77.8 | 1223 | [MOT20 提出](https://motchallenge.net/methods/MOT-4504-13.html) |

| DanceTrack test | HOTA | IDF1 | MOTA | IDSW | 条件・出典 |
| --- | ---: | ---: | ---: | ---: | --- |
| DualTemporalMOT | 74.1 | 78.6 | 92.5 | — | CrowdHuman + train。train + val では HOTA 76.2。[公式表](https://github.com/altkddhfcjs/DualTemporalMOT#results) |
| FDTA | 71.7 | 77.2 | 91.3 | — | train のみ。train + val では HOTA 74.4。[公式表・公開重み](https://github.com/Spongebobbbbbbbb/FDTA) |
| MOTIP | 69.6 | — | — | — | train、軌跡拡張あり。[CVPR 論文](https://openaccess.thecvf.com/content/CVPR2025/html/Gao_Multiple_Object_Tracking_as_ID_Prediction_CVPR_2025_paper.html) · [モデル表](https://github.com/MCG-NJU/MOTIP/blob/main/docs/MODEL_ZOO.md) |
| McByte++（online ReID） | 64.5 | 67.8 | 92.2 | — | [公式比較表](https://github.com/tstanczyk95/McBytePlusPlus) |
| CAMELTrack | 69.3 | — | — | — | 外観・キーポイント使用。[論文](https://arxiv.org/abs/2505.01257) · [重み](https://huggingface.co/trackinglaboratory/CAMELTrack) |

| 選択肢 | 重み・ライセンス・運用負荷 | 固定カメラでの使い分け |
| --- | --- | --- |
| DualTemporalMOT | コード MIT。公式 Google Drive に encoder と追跡重みの参照あり。PyTorch 2.0、CUDA 11.8 とカスタム演算 | 混雑時の時間文脈の候補。対象動画を公式データ形式に変換する必要がある。[公式実装](https://github.com/altkddhfcjs/DualTemporalMOT) |
| TrackTrack | コード MIT。複数段の YOLOX と FastReID。公式 README の実行手順に一括配布済みパイプライン重みは記載されていない | MOT17/20 の混雑に強い候補。Python 3.8、PyTorch 1.13 の独立環境と各段の調達が先決。[公式実装・論文](https://github.com/kamkyu94/TrackTrack) |
| FDTA | コード MIT。学習済み追跡重み公開。Deformable DETR と学習済みの深度推定ヘッドを含む。外部深度マップは学習用で、公式の推論器は RGB を入力する | 遮蔽の強い動画に適性を検証する余地がある。公開重みは DanceTrack と SportsMOT 用。README の GPU メモリ値は学習向け。[公式実装](https://github.com/Spongebobbbbbbbb/FDTA) · [重み](https://huggingface.co/Spongebobbbbbbbb/FDTA) |
| CAMELTrack | コード Apache-2.0。関連付けの重み公開。TrackLab と検出・姿勢・外観モデルを同じ環境に揃える | 同一画角内での外観と姿勢の併用が候補。姿勢・人物サイズによる精度差を要評価。[公式実装](https://github.com/TrackingLaboratory/CAMELTrack) |
| McByte / McByte++ | McByte は MIT、McByte++ は Apache-2.0。外部検出器・SAM・Cutie 等の公開重みを使用。保持するマスクに応じて GPU メモリが増える | マスク伝搬による遮蔽補助の候補。最新の McByte++ は長期遮蔽での外観と全系列の結合を試せる。[McByte 論文](https://arxiv.org/abs/2506.01373) · [McByte++ 論文・実装](https://github.com/tstanczyk95/McBytePlusPlus) |
| BoT-SORT / ByteTrack | 原著とも MIT。採用実装 Ultralytics は AGPL-3.0。ByteTrack の関連付けに学習済み重みは不要。BoT-SORT の既定外観重みは同梱手順の YOLO26n-cls | BoT-SORT は固定カメラ向けに GMC を無効にし、外観を併用する。低信頼検出も利用する ByteTrack を対照とする。[BoT-SORT](https://arxiv.org/abs/2206.14651) · [ByteTrack](https://arxiv.org/abs/2110.06864) · [Ultralytics](https://github.com/ultralytics/ultralytics) |
| MOTIP | Apache-2.0、公式 DanceTrack 重み公開。Deformable DETR 演算の PyTorch 参照経路で CPU 実行済み。元の CUDA 拡張はビルドオプション | 検出と ID 予測を一体で評価できる。DanceTrack 学習重みの固定カメラへの適合性と ID スロット数による混雑時の制約を確認する。[モデル表](https://github.com/MCG-NJU/MOTIP/blob/main/docs/MODEL_ZOO.md) |

## 選定と検証範囲

- 初期調査では RF-DETR Large と YOLO26x を優先候補とした。後続の固定カメラ実測に基づく推奨構成は YOLO26x 1280 px＋BoT-SORT＋ローカル外観特徴。公式 BoT-SORT-ReID の表は元実装・人物 ReID 専用重みでの成績であり、分類バックボーン付き実装の成績は [固定カメラ実測](fixed-camera-benchmark.md) に記載した。
- End-to-End は実際に公開重みを取得し、オフライン導入・動画推論まで成立した MOTIP を採用した。公式のより高い報告値を持つ候補は、GPU 演算、モデル一式、同一カメラでの比較が揃った時点で追加検討できる。
- GPU メモリは公式資料に横並びで比較できる推論実測がない。Batch 1 の導入目安は RF-DETR Large / YOLO26x を 12 GiB 以上から、MOTIP 参照演算を 16 GiB 以上から。InternImage-H 2.18B の重みだけでも FP32 で約 8.1 GiB を占めるため、32 GiB 以上を初回プロファイリングの起点とする。その他の候補の推論メモリは未測定。
- 本番判定では同一の固定カメラから、遠景・遮蔽・交差・画面端退出のある正解付き区間を抽出する。検出器比較時は追跡器と閾値、追跡器比較時は検出器を固定し、HOTA／IDF1 と IDSW を中心に判定する。地面座標が必要なら足元正解との画素誤差も別で計測する。

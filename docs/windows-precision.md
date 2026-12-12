# Windows x64 高精度版

Intel版 Surface Pro 9 など、Windows x64 のCPUで実行する。MMPedestron CrowdHuman、OC-SORT、OneFormer Swin-L を使用する。配布フォルダにモデルとPython実行環境を同梱する。

1. FootTrajectoryCounter-precision-win64.zip を新しいフォルダに展開する。
2. 展開したフォルダの FootTrajectoryCounter.exe を起動する。
3. 「速度優先」または「検出精度優先」を選び、「動画を選んで解析」で動画を指定する。結果は動画の隣の 動画名.mp4_precision_fast_compact または 動画名.mp4_precision_compact にできる。
4. 完了後の画面の「③ 候補」でカウント線候補を確認し、必要な線を採用する。

通常の成果物は tracks.csv（追跡履歴）、overlay.png（追跡線付き画像）、count_lines.json（採用したカウント線）の3ファイル。線を採用する前はJSONの線一覧が空で、GUIで編集すると更新される。元画像・柱と通路のマスク・候補線など、GUIで開き直すためのデータは .analysis にある。共有する場合は3ファイルを渡し、結果をこのアプリで開き直す場合はフォルダごと保管する。完了した処理の再開用データベースは削除される。

緑で表示した歩行面をカウント線候補のエリアにする。緑の範囲外や柱を横切る部分は候補から切り落とす。緑のエリアが取れないときは足元軌跡からエリアを探す。初期状態では「誤判定の疑い」の各判定を無効にし、取得した追跡線を候補線の集計に使う。

- **速度優先（初期設定）**はYOLO26n（入力576）とOC-SORTで全フレームを解析する。OneFormerは先頭フレームに適用する。Linux CPUの同じMOT17区間（60フレーム）で候補の入力サイズ8種類を比較し、15フレーム/秒以上だった設定のうち追跡HOTAが最も高かった576を採用した。この比較での追跡工程は約17.3フレーム/秒、HOTAは31.16%。シーン検知・候補線生成の時間は別にかかる。
- **検出精度優先**はMMPedestron CrowdHumanとOC-SORTを使用し、OneFormerは最大5フレームを使う。遠方の小さい人物や混雑の多い映像を確認する場合に使える。Surface Pro 9 実機の処理速度は未計測。

解析には同梱したローカルモデルを使い、Pythonのソケット通信を監査フックで遮断する。PC全体での通信遮断が必要ならネット接続を切って実行する。CPUで全フレームを解析するため、まず短い動画で処理時間と空き容量を確認する。エラー時のログは %LOCALAPPDATA%/FootTrajectoryCounter/log.txt と結果フォルダの analysis.log にある。モデルは非商用で利用する。

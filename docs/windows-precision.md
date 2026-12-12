# Windows x64 高精度版

Intel版 Surface Pro 9 など、Windows x64 のCPUで実行する。MMPedestron CrowdHuman、OC-SORT、OneFormer Swin-L を使用する。配布フォルダにモデルとPython実行環境を同梱する。

1. FootTrajectoryCounter-precision-win64.tar を展開する。
2. 展開した FootTrajectoryCounter フォルダの FootTrajectoryCounter.exe を起動する。
3. 「動画を選んで高精度解析」で動画を指定する。結果は動画の隣の 動画名.mp4_precision などにできる。
4. 完了後の画面の「③ 候補」でカウント線候補を確認し、必要な線を採用する。

解析には同梱したローカルモデルを使い、Pythonのソケット通信を監査フックで遮断する。PC全体での通信遮断が必要ならネット接続を切って実行する。CPUで全フレームを解析するため、まず短い動画で処理時間と空き容量を確認する。エラー時のログは %LOCALAPPDATA%/FootTrajectoryCounter/log.txt と結果フォルダの analysis.log にある。モデルは非商用で利用する。

# Bad Apple!! で比較する輪郭保護とフレーム間の安定性

[全編の9分割比較](output/BadApple_study.mp4)　／　[9.3秒の静止画](output/grid.png)　／　[測定結果CSV](output/results.csv)

![元動画と比較用8本](output/preview.png)

## 実測値と動画

入力は元プロジェクトの `original/BadApple.mp4`。上下に余白を付けて4対3を維持し、全6,572フレームを30 fpsで出力した。埋め込む文字列はすべて[元プロジェクトのサンプル1](https://youtu.be/FtutLA63Cp8?si=nZYJ7F6glsYWrU0k)。個別動画は1080×1080、音声なし、H.264 High、QP 10、白い外枠は4セル以上。9分割版は1920×1920。実機で読み取る場合は個別動画を使用する。

| 比較動画の位置と個別MP4 | QR | 1080px | 360px | 隣接2枚を均等混合 |
|---|---|---:|---:|---:|
| [上中央　Chuらの近似](output/BadApple_chu.mp4) | V5 L | 100% | 100% | 100% |
| [上右　同近似に平均輝度差を追加](output/BadApple_chu_tone.mp4) | V5 L | 100% | 100% | 100% |
| [中左　Zhengの作例設定](output/BadApple_horse6.mp4) | V6 L | 100% | 100% | 4.92% |
| [中中央　Zheng・毎回初期化](output/BadApple_horse20_reset.mp4) | V20 M | 100% | 99.98% | 2.97% |
| [中右　Zheng・履歴あり](output/BadApple_horse20.mp4) | V20 M | 100% | 99.98% | 2.97% |
| [下左　V-AQRCの概要に基づく独自実装](output/BadApple_vaqrc.mp4) | V20 M | 100% | 100% | 100% |
| [下中央　Colored-QRNetの近似](output/BadApple_colored.mp4) | V5 L | 100% | 100% | 5.43% |
| [下右　AnimateQRの輝度制御を近似](output/BadApple_hlg.mp4) | V5 L | 100% | 100% | 82.41% |

**測定条件**　保存したMP4を再度デコードし、ZXing-C++でURLのバイト列を比較した。復号失敗時の通常QRへの置換は行っていない。360pxは面積平均で縮小、2枚混合は元解像度で全6,571組を50%ずつ合成した。これは画面の切り替わりをまたぐ撮影の簡易試験。実機の復号率や読み取り時間、論文掲載の性能を示すものではない。QRの大きさや訂正レベルが異なる方式間の結果には、方式以外の条件差も含まれる。

**測定結果の読み方**　Zhengの中段中央と右では履歴以外の条件を統一した。全セル中心の平均反転率は履歴なし16.140%、履歴あり16.003%。混合時の成功はどちらも195組だった。混合画像での誤読はColored近似版のフレーム3826と3827を合成した1組（0始まり）。元の2枚はそれぞれ正しく復号した。個別CSVは1がURL一致、0が未検出または復号失敗、−1が文字列不一致。履歴の比較以外ではセル中心の変化率を集計していない。

## どこまで原実装を使用したか

### Zheng 2026

[furious-qr 3.0.0 の例](https://github.com/zhengkyl/furious-qr/blob/456a598a3630bb0b1d74421c1f9f0c769b542608/examples/horse.ts)と[PixelArt](https://github.com/zhengkyl/furious-qr/blob/456a598a3630bb0b1d74421c1f9f0c769b542608/typescript/src/extras/PixelArt.ts)を使用。コミット `456a598a3630bb0b1d74421c1f9f0c769b542608` のコードと[MITライセンス](furious-qr/LICENSE)を同梱。前回使用した2024年版はそのまま残した。

[horse.mjs](horse.mjs) と [zheng.py](zheng.py) で馬の透過画像を元動画の輝度128未満の領域に置き換えた。黒いシルエットと8近傍の白縁を指定し、残りを自由にする。白黒が反転する場面でも前景の極性は切り替えない。最近傍で縮小し、回転、マスク0、PixelArtの既定設定を使用。V6 Lは作例の型番とレベルに合わせ、URL・入力・出力サイズ・余白・フレーム数を変更した。V20 Mの追加2本は毎回PixelArtを作り直すか同じインスタンスを使うかだけを変えた。履歴版は空きパディングを使って前フレームの誤り訂正語を可能な範囲で保つ。QR生成の中核は未変更。

### Halftone QR Codes

[Chuらの論文](https://kloet.net/pub/dump/halftoneQR_sigga13.pdf)の式4とコードワード優先制御を基に [chu.py](chu.py) を実装した。前回の公開簡易版とは別実装。3×3の512パターン、SSIMによる類似度、4近傍、平滑化係数0.2、重要度による信頼性の調整を使用。RSブロックごとに8セルの平均重要度で順位を付け、中心色の変更を訂正可能語数の半分以下に制限する（V5 Lでは最大6語）。

独自の代替処理として誤差拡散、局所コントラストと輪郭の重要度、4,096通りのぼけ・位置ずれ・しきい値変動による信頼度推定、候補を絞った反復局所探索を用いた。原論文の実測データベース、グラフカット、語を1つずつ解放する反復処理は再現していない。通常近似では均一な黒や白の領域でSSIMがパターン差を捉えにくかった。追加実験のTone版は距離を「SSIM由来の距離25%＋平均輝度差75%」に変更した。これは独自の変更。

### V-AQRC、Colored-QRNet、AnimateQR

[adaptive.py](adaptive.py) と [qrgrid.py](qrgrid.py) で、それぞれ確認できた考え方を実装した。3本はグレースケールを使用する。

- **V-AQRC**　[公開資料](https://github.com/SwordHolderSH/Videolized-Aesthetic-QR-Codes)で確認できたのは概要とデモ。固定のQRを用い、局所輝度や周囲との差に合わせ、セル中心の大きさと合成強度を4候補から選ぶ。元映像の変化が小さい場所では前フレームと同じ候補を優先する。具体的な評価式とパラメータは独自に設定した。
- **Colored-QRNet**　[論文の第1段階](https://eurasip.org/Proceedings/Eusipco/Eusipco2022/pdfs/0000583.pdf)から、顕著性・Canny輪郭・コントラストの等重み、5×5セルの局所しきい値、ガウス重みの二値化、優先順位付きパディング計算を実装した。顕著性モデルを異なるスケールの局所平均差に置換し、平坦領域では絶対輝度も使う。学習済みの第2段階の代わりに中心部分の輝度を局所しきい値から離す。学習済みネットワークによる推論は行っていない。
- **AnimateQR**　[NeurIPS 2025の論文](https://papers.neurips.cc/paper_files/paper/2025/file/0524ee0a5f7b9f68eebe0b1740479491-Paper-Conference.pdf)と[論文記載のリポジトリ](https://github.com/mulns/AnimateQR)を確認。リポジトリは調査時点で空で、同名の別プロジェクトは使用しなかった。16枚ごとに1・8・16枚目をキーフレームにし、QArtで配列を選択、間のフレームは最近傍でQRを選択する。終端は実在する最後のフレームを使用。3段階の中心領域、8種類の活性化状態、誤差に応じた強化・緩和を輝度空間で6回適用する。中心幅は12、6、4画素。偶数にそろえるため最小幅は3から4に変更した。キーフレームの仕上げも画素上で行う。元動画を入力に使い、AnimateDiff、HLG-ControlNet、潜在空間での更新は使用していない。

## 再実行

Windowsのプロジェクト直下から実行する。uv、Node.js 24（TypeScript直接実行）、FFmpegとArial Boldを使用。追加パッケージはuvの実行時環境に限定した。既存MP4を再生成する場合のみ、各生成コマンドに `--overwrite` を加える。検証結果は再実行時に更新される。

```powershell
$deps = @('--locked','--with','opencv-python-headless==4.11.0.86','--with','numpy==1.26.4','--with','numba==0.61.2')
uv run @deps python privious/study/zheng.py
uv run @deps python privious/study/chu.py
uv run @deps python privious/study/chu.py --tone
foreach ($name in 'vaqrc','colored','hlg') {
    uv run @deps python privious/study/adaptive.py $name
}
uv run @deps python privious/study/validate.py
uv run --locked python privious/study/compare.py
uv run @deps python privious/study/check.py
```

[check.py](check.py) はQArtのURL領域とRSパリティ、サンプルでの機能パターン、Halftoneの変更語数、選択フレームの復号、全動画の終端時刻、CSVの行数を検査する。

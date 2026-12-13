# Bad Apple!! のQR動画比較

[9分割で全編を再生](output/BadApple_comparison.mp4) ／ [静止画を原寸で見る](output/BadApple_comparison.png) ／ [各フレームの検証結果](output/results.csv) ／ [隣接フレームの混合実験](output/blend.csv)

![9.3秒時点の比較](output/view.png)

左上は元動画。上段の中央と右はプロジェクトの現行方式。中段は Kyle Zheng の公開コードを用いた3条件。下段はニコニコ動画の説明に基づく独自実装と、セルを細分化する2方式。カメラで試す場合は表の個別動画を使う。比較動画は縮小と再圧縮をしており、複数のQRが同時に映る。

## 条件

- 入力は `original/BadApple.mp4`、480×360、30 fps、6,572フレーム、219.067秒。SHA-256 は `939bfc71ff67e3c707ceeed516dc5017f75e12d9f05222cef14efd5be4de64c4`。
- 埋め込んだ文字列は全条件で [サンプル1のURL](https://youtu.be/FtutLA63Cp8?si=nZYJ7F6glsYWrU0k)。元の作例の歌詞や日ごとに異なるリンクは使わない。
- 個別動画は1080×1080、H.264 High、yuv420p、QP 10、音声なし。全ファイルを30 fpsで保存し、5 fps版は6枚、10 fps版は3枚ずつ同じ絵を表示。最終区間は元の長さに合わせた。
- QRの1セルはV13が14px、V20が10px、V5が24px。余白は四辺に最低4セル。Zhengの元コードは2セル。映像は4対3で統一し、Amazing-QRとHalftoneでは正方形の入力に合わせ上下を灰色で埋めた。
- V20 M のみで揃えた比較には、現行2本、Zheng 30 fps、Nico、Amazing-QRを使う。V13 L、V5 Lは公開例の設定を優先した。動画の更新頻度、セルの大きさ、画像領域や訂正レベルの差も復号結果に影響する。

## 検証結果

ZXing-C++ 3.2.2 で保存済みの各フレームをデコードし、元のURLとバイト単位で一致した割合を集計。1080pxと、面積平均で360×360に縮小した画像が対象。どの個別動画も全6,572枚でグレースケール画素は0か255の2値だった。

「2枚混合」は隣接する2枚を1080pxで50%ずつ重ねた全6,571組。「変化時」はそのうち画素の異なる組だけを使った値。同じ絵を表示し続ける効果と、絵が変わる瞬間の強さを切り分けるために併記した。これは切り替わり時の簡易試験で、スマートフォンの読み取り時間や成功率を表さない。表示パネル、露光、ピント、手ぶれ、リーダーの検出処理は再現していない。

| 個別動画 | QR | 更新fps | 1080px | 360px | 2枚混合 | 変化時 |
|---|---|---:|---:|---:|---:|---:|
| [現行 ECC 0%](output/BadApple_current0.mp4) | V20 M | 30 | 100% | 100% | 2.77% | 0% |
| [現行 ECC 上限50%](output/BadApple_current.mp4) | V20 M | 30 | 100% | 100% | 2.77% | 0.25% |
| [Zheng 模様あり](output/BadApple_zheng5.mp4) | V13 L | 5 | 100% | 100% | 83.75% | 0.09% |
| [Zheng 模様なし](output/BadApple_zheng10.mp4) | V13 L | 10 | 100% | 100% | 67.57% | 0% |
| [Zheng 模様あり・条件変更](output/BadApple_zheng20.mp4) | V20 M | 30 | 100% | 100% | 3.32% | 0.03% |
| [Nico 独自近似](output/BadApple_nico.mp4) | V20 M | 30 | 100% | 100% | 3.94% | 0% |
| [Amazing-QR](output/BadApple_amazing.mp4) | V20 M | 30 | 100% | 0% | 100% | 100% |
| [Halftone QR](output/BadApple_halftone.mp4) | V5 L | 30 | 100% | 100% | 100% | 100% |

現行方式ではECC上限を0%にしても2枚混合で復号できたのは182組。URLが同じでもパディングを変えると誤り訂正語も変わる。Zheng 5 fps版では復号成功5,503組のうち5,502組が同じ画像どうしだった。固定したQRのセル中心に元の白黒を残す2方式は、混合してもその中心が保たれる。Amazing-QRは360pxへの縮小に弱かった。Halftoneはセル自体が大きいため、方式だけの優劣は判定できない。

## 先行例と実装範囲

1. **Kyle Zheng** — [作者の解説](https://kylezhe.ng/writes/crafting-qr-codes)、[5 fps版](https://www.youtube.com/watch?v=8HG8HJ7tbO8)、[10 fps版](https://www.youtube.com/watch?v=1ems029Rln4)。[当時のRust作例](https://github.com/zhengkyl/furious-qr/blob/69889e61de3f06cced68a2b77a514e3f0bdf6b8f/examples/bad_apple.rs)が残る版を `furious-qr` に取得した。MIT。元ライブラリの `generate_qart` を使い、[zheng.rs](zheng.rs) で画像の回転、入力の二値化、模様、領域内のタイミング・位置合わせパターンの上書きを再現した。文面、余白、ファイル形式は上記の通り変更。V20 M版は追加実験。
2. **ニコニコ動画** — [sm47153994](https://www.nicovideo.jp/watch/sm47153994) の[投稿説明と補足](https://www.nicozon.net/watch/sm47153994)から、パディングを調整して意図的な符号誤りを加えず、単色の塊を減らすためにノイズを加える点を採用。公開実装や詳細な調整値は確認できなかった。[nico.py](nico.py) は独自近似。QRを90度回転してデータ部を配置し、URLと終端を固定して、操作できる埋め草ビットを画像に合わせる。ノイズは固定シード、画素反転確率12.5%と仮定。RSパリティを再計算する。原作の個別フレームを再現したものではない。
3. **Amazing-QR** — [x-hw/amazing-qr](https://github.com/x-hw/amazing-qr/tree/f5841f4a4eef6ce697be145939ab02b55ff88e64) を `amazing-qr` に取得。GPL-3.0。元実装のQR生成関数と合成マスクを再利用。各セルの3×3の中心と一部の機能パターンを残し、白黒の背景画像を合成する。GIF用のファイル入出力をメモリ上の処理に変更した。
4. **Halftone QR** — [Chuらの研究](https://cgv.cs.nthu.edu.tw/projects/Recreational_Graphics/Halftone_QRCodes)を参考にした[ychalierの実装](https://github.com/ychalier/halftone-qrcode/tree/9b498e4844d9a1730533ab58b36cf6ddfc9f62f3)を `halftone-qrcode` に取得。公開実装が扱うV5 Lで、3×3の階調パターンと機能領域のマスクを使用。論文全体の追試ではない。上流の `best_score` が上側の3画素を繰り返し参照する挙動も含めて表に事前計算した。上流に明示的なライセンスファイルは見当たらない。再配布は想定していない。

[check_adapters.py](check_adapters.py) で0、9、14、48、180秒の5枚を検査。Amazing-QRとHalftoneの画像部分は同じ正方形入力で上流実装と画素一致。Nicoは変更後のデータから別途 `qrcode` で再符号化し、全コードワードの一致を確認した。

### 関連例

[Russ Cox の QArt Codes](https://research.swtch.com/qart) はURLの末尾に数字列を追加する原型で、今回は復号文字列を固定できるZhengの発展形を使用。[V-AQRCs](https://github.com/SwordHolderSH/Videolized-Aesthetic-QR-Codes) は概要とデモのみ。[AnimateQR](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0524ee0a5f7b9f68eebe0b1740479491-Abstract-Conference.html) は生成モデルを使う研究で、調査時に[リンク先](https://github.com/mulns/AnimateQR)にコードが見当たらなかった。この3件単体での変換結果は含めていない。

## 再実行

Windowsのプロジェクト直下で実行する。既存の `pyproject.toml` や `uv.lock` は変更していない。OpenCVと元実装に合わせたNumPyを実行時に指定する。外部の3実装はGitサブモジュールで取得する。Rust実行ファイルのビルドにはRust MSVC版（使用版1.88.0）とVisual Studio C++ビルド環境で `.\privious\build.ps1` を実行する。比較動画にはFFmpegのdrawtextとArial Boldを使用した。

```powershell
git submodule update --init
.\privious\build.ps1
$deps = @('--locked', '--with', 'opencv-python-headless==4.11.0.86', '--with', 'numpy==1.26.4')
uv run @deps python privious/check_adapters.py
uv run @deps python privious/convert.py
uv run @deps python privious/verify.py
uv run @deps python privious/blend.py
uv run --locked python privious/compare.py
```

`convert.py` は既存MP4をスキップする。個別の再変換は例として `uv run @deps python privious/convert.py nico --overwrite`。検証用CSVは再実行で更新される。比較用のMP4とPNGは上書きを防止しているので、再作成時は既存の `BadApple_comparison.mp4`、`BadApple_comparison.png`、`view.png` を別名にしておく。

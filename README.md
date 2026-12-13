# QRanimation

同じURLを読み取れるQRコードの中に、白黒の動画を描く実験です。パディングと誤り訂正の使い方を変え、映像の再現性と読み取りやすさを比較します。

Python 3.12 と uv を使用する。依存関係は pyproject.toml と uv.lock で管理し、プロジェクト直下の .venv にインストールする。

## 動画素材なしで試す

リポジトリ直下で次を実行すると、2秒間のデモ動画が `output/` に生成されます。

```powershell
uv sync --locked
uv run --locked python main.py --demo --spatial --ecc-rate 0
```

元動画、撮影データ、生成物は同梱していません。以下の `original/` や `output/` へのリンクは、手元で素材を用意したり実験を実行したりした後の保存先です。先行例の比較を実行するときは [privious の手順](privious/README.md) も参照してください。

## 局所的な読み取りやすさの最適化

`--local` はartモードの同時最適化を使い、各フレームを独立に処理する。ECC上限の既定値は50%。以前の `--joint` と `--readability` は引き続き指定できる。新方式を試すには次のように実行する。

```powershell
uv run --locked python main.py --sample 1 --input original/binary/normal/Hourglass.mp4 --local
uv run --locked python evaluate.py --local
uv run --locked python joint_preview.py --local
uv run --locked python local_check.py
uv run --locked python evaluate.py summary --local
```

- [評価レポートと実機用プレーヤー](output/local_evaluation/index.html) ／ [全14作品の比較動画](output/local_evaluation/comparison.mp4)
- [画質比較](output/local_evaluation/matched.csv) ／ [復号・模様の評価](output/local_evaluation/stress.csv) ／ [通常版全編](output/local_evaluation/full.csv)
- [停止と混合](output/local_evaluation/reader_check/motion.csv) ／ [Blocksの白黒比較](output/local_evaluation/reader_check/blocks_paired.csv)

### 手順

1. 全体の白黒比に関係なく、目標の各セル周辺で同色の割合を調べる。5×5、9×9、15×15の重みは順に45%、35%、20%。同色が78%を超える分と縦横の連続長から点を入れる優先度を決める。白黒に同じ規則を使う。候補位置は5セル四方ごとに傾きと位相を変え、動画中で固定する。機能パターン・余白・輪郭は点の候補から除く。
2. 調整した目標を使ってパディングと補正語を同時に探索する。書き換え済みの語ではマスクペナルティと映像の誤差も評価する。
3. 完成後に16セルを超える連続部分を検査し、12セルを超える長さの二乗をペナルティに追加して再調整する。輪郭上の変更は36セル以上続き、横に同色の3セルが残る場合に限定し、内部より高い変更コストを課す。上限内で未使用の補正語を使う場合にも追加コストを課す。最後に各RSブロックの変更語数を検査する。これらの閾値は実験的な設定で、長い線の完全な除去を保証しない。

### 実験条件

`evaluate.py --local` で通常版14作品を全編変換し、通常・反転各180枚で3方式を比較する。OpenCVは同じ区間から各60枚を使用。horizontal40、vertical40は40セル以上連続する同色の線の本数。bias5、bias9、bias15は、完成したQR本体の該当サイズの全窓で一方の色が90%以上を占める窓の割合（%）。

追加の `local_check.py` は既存の joint_evaluation、readability_evaluation と今回の出力のフレームとfpsを照合する。全編から等間隔に60組ずつ、Blocksのみ全359組を採用。OpenCVとZXing-C++で540pxの単独、75対25、60対40、50対50の混合と1080pxの単独を検査する。主比較とは抽出時刻と解像度が異なる。Blocksは生成処理に基づき切り替え中を分け、同じ時刻の通常・反転版の静止比較も行う。反転版では物体の色も変わる。iPhoneの認識速度や実際の撮影条件は再現していない。

入力や実装の変更で評価先にハッシュが付いた場合、比較動画と追加試験のスクリプトには出力ディレクトリも位置引数で指定する。

## 読み取りやすさを考慮した空間最適化

`--readability` を指定すると同時最適化をベースに、完成したQRのマスク評価を使う。標準の生成方法と `--joint` の動作は維持した。art専用でECC上限は省略時50%。`--ecc-rate 0` ではパディングだけを変更する。時間方向の処理は行わない。

```powershell
uv run --locked python main.py --sample 1 --input original/binary/normal/Dance.mp4 --readability
uv run --locked python evaluate.py --readability
uv run --locked python reader_check.py --readability
uv run --locked python joint_preview.py --readability
uv run --locked python evaluate.py summary --readability
```

- [評価と実機比較用プレーヤー](output/readability_evaluation/index.html) ／ [全14作品の比較動画](output/readability_evaluation/comparison.mp4) ／ [3作品の静止画試験](output/readability_evaluation/reader_check/index.html)
- [全編](output/readability_evaluation/full.csv) ／ [画質](output/readability_evaluation/matched.csv) ／ [ZXing-C++・OpenCVとペナルティ](output/readability_evaluation/stress.csv)
- 入力やコードが変わると評価先にハッシュが付く。追加試験と比較動画のスクリプトにはその場合、表示された出力ディレクトリも引数として渡す。レポートで従来版と切り替えるには同じ条件で生成した `output/joint_evaluation` の動画が必要。

### 候補の作り方

1. 従来の同時最適化で初期候補を作る。QRのマスク番号は固定。機能パターンを含むQR本体で、同色の連続 N1、同色の2×2 N2、位置検出パターンに似た列 N3、白黒の偏り N4 を python-qrcode 8.2 の配点で計算する。余白は採点対象外。
2. 既にECC上限に計上した語の中で輪郭を避け、1セル反転によるペナルティの差分を計算する。映像内の不一致に16点を加えた値が減る変更を採用する。最大2周。変更後に語数を再集計する。
3. 片方の色が60%を超えるときは、その色の平坦部に反対色の点を分散させる目標も試す。固定の位置候補から段階的に点を増やし、73%以上で最大約5セルに1点。パディングと補正語を再探索して同じ局所調整を行う。点が規則的に見える場合がある。
4. 完成候補は `N1 + N2 + N3 + 100×N4 + 10×(内部不一致数 + 4×輪郭不一致数)` が小さい方を採用する。N4の倍率などは実験上の設定。出力CSVのpenaltyは通常配点の合計。輪郭は従来の輝度差条件を使って保護するため、8近傍だけで判定する評価上の輪郭一致率は変動し得る。

### 評価方法

以降の `evaluate.py` の all・update・trial と `benchmark.py` ではOpenCVも使う。OpenCVは候補選択に使わない。生成時のZXing-C++による全フレーム検査と通常QRへのフォールバックは維持する。

- 2値14作品の通常版全編を保存後に再デコードして画素と360pxのZXing-C++復号を確認。比較は通常版と反転版の各6区間×30枚で実施。OpenCV 4.12のQRCodeDetectorはその各区間内の2枚目から3枚おきに10枚、各方式合計1,680枚を1080pxと540pxで評価する。540pxは面積平均。pointsは位置検出数、cvは正しいURLの復号数、errorsは例外数で、失敗を含む全試行数cv_nを分母にする。
- `reader_check.py` はCountdown・Dance・Hourglassの全編をそれぞれ60等分し、各区間の中央から1枚を調べる独立の抽出方法。60枚の選び方が区間比較と違うため数値も異なる。OpenCVでの改善が実機での認識や読取時間の改善につながるかは実測が必要。

## パディングとECC補正の同時最適化

`--joint` を指定すると、artモードの空間最適化を使い、ECC使用上限は省略時50%となる。上限0%では従来の空間最適化と同じ結果になる。従来の1候補版・4候補版も引き続き選べる。

```powershell
# Koiを同時最適化で変換する。QRの内容はサンプル1のURL
uv run --locked python main.py --sample 1 --input original/binary/normal/Koi.mp4 --joint --ecc-rate 0.5

# 全編を同時最適化で生成し、14作品について同じ6区間で各方式を比較する
uv run --locked python evaluate.py --joint
```

- [比較レポート](output/joint_evaluation/index.html)
- [各作品3秒の比較動画](output/joint_evaluation/comparison.mp4)
- [通常版全編の評価](output/joint_evaluation/full.csv) ／ [通常版・反転版の区間比較](output/joint_evaluation/matched.csv) ／ [復号試験](output/joint_evaluation/stress.csv)

### 何を探索するか

各RSブロックで従来の空間最適化を初期値とする。パディングの自由ビットとパリティの変化を表す行列をGF(2)上で行簡約し、独立して指定できるセルを1つ反転する変更を列挙する。1回の変更で従属するセルやパリティも変わる。URL・終端・機能パターンは固定する。

試すたびに各コードワード内の誤差を合計する。輝度差を考慮した既存の輪郭検出に該当するセルの不一致を4点、その他の映像セルを1点、余白を0点とする。1語の書き換えでその語の誤差はすべて解消できるため、点数の高い順にブロックの上限まで補正した後の残りを最小化する。このため、補正前に誤差が増える変更でも、少数の補正対象に集約されて補正後の誤差が下がれば採用できる。固定したパディングに対する補正先はこの採点の下で最適。パディングは各ブロックで最大3回の改善を行う局所探索で、大域的な最適性は保証しない。フレーム間の情報は使わない。

`--joint` と `--candidates 4` は別々の方式として使う。V20 Mで50%指定時は最大6語/ブロック、96語/フレーム。実際に変更したコードワードは、最終的に採用した補正前のRS符号との差で数える。復号はZXing-C++による。隣接フレームの混合は実機のスキャン性能を調べるための簡易試験であり、撮影を伴う読み取り成功率とは異なる。

### 追加の対照実験と動画

`evaluate.py --joint` が表示した出力先を以下の2コマンドに渡す。入力やコードを変更した場合はハッシュ付きの出力先になる。対照実験は通常版だけで、パディングを従来の1候補版に固定して同時最適化の採点方法で補正先を選ぶ。比較動画は各作品から連続3秒を30fpsで抜き出し、目標と各方式のQRを並べる。レポートの数値はこれとは別に、各作品を6等分して区間の中央30枚ずつで集計する。

```powershell
uv run --locked python joint_control.py output/joint_evaluation
uv run --locked python joint_preview.py output/joint_evaluation
uv run --locked python evaluate.py summary --joint
```

## 2値映像の評価

対象は `binary_set.py` に列挙した14作品。生成11本は正方形6本、横長2本、縦長3本。ダウンロード済みの3本は BadApple、Countdown、Dance。通常版は `original/binary/normal`、反転版は `original/binary/inverted` に置く。カラー素材は評価に含めない。フレームの処理時間に上限は設けず、出力の再生fpsと変換速度を分けて扱う。

- [新作8本の一覧](output/binary_evaluation/new_sources.png)
- [2値動画の比較レポート](output/binary_evaluation/index.html)
- [生成動画の全画素検証結果](original/binary/generated_pairs.csv)

```powershell
# 既存の生成動画3本は koi.py と motion_samples.py で作成済み
# 新作と反転版の不足分を作成し、全11組を検証
uv run --locked python silhouettes.py

# 2値動画の評価とレポートの作成
uv run --locked python evaluate.py

# ブロックごとに4通りから選択する場合
uv run --locked python main.py --sample 1 --input original/binary/normal/Cat.mp4 --spatial --ecc-rate 0.5 --candidates 4
```

全編は従来の空間最適化1候補、V20 M、ECC上限50%で測る。作品ごとに6区間を選び、各区間の連続30枚について通常版・反転版と4候補版を比較する。評価用QRの内容はすべてサンプル1のURL。入力や符号化処理を変更した後は、再実行時に表示される出力先を参照する。

### ブロックごとの候補選択

`--spatial --candidates N` で art モードの候補数を指定できる。既定値は1。候補ごとに固定した異なる乱数列でパディングの優先順位に変化を加え、ECC補正後の映像内の不一致が最少の候補をRSブロック単位で選ぶ。同数なら輪郭の不一致が少ないものを採用する。各ブロックは元の候補と同じコードワード上限を守る。フレームごとの候補の変更がちらつきや混合時の復号に影響するため、評価では不変部反転率と混合時の復号率も参照する。

## 最初の動作確認

PowerShell で次を実行する。仮想環境を手動で有効化する必要はない。

```powershell
uv sync --locked
uv run python main.py --demo
uv run python main.py --sample all --seconds 5
```

--demo はインターネット接続不要。オリジナルの帆船を2秒間動かし、QRの内容をサンプル1のURLにする。出力先は output。先頭の1ビットPNGと音声なしのMP4ができる。Windows で再生するときは、末尾が `_play.mp4` のファイルを開く。同名MP4は --overwrite を付けた場合のみ置き換える。先頭PNGは試行時に更新される。

## サンプル

| 番号 | original 内のファイル名 | 埋め込むURL |
|---|---|---|
| 1 | BadApple.mp4 | https://youtu.be/FtutLA63Cp8?si=nZYJ7F6glsYWrU0k |
| 2 | Lemon.mp4 | https://youtu.be/SX_ViT4Ra7k?si=LsS1meEbW_rBHZRP |
| 3 | RunAway.mp4 | https://youtube.com/shorts/uIoSjzq-mCs?si=A-7jusXlnZmY6Frz |

--input で指定したファイルを最優先する。指定がなければ上表の original 内のファイル、次に input 内の動画IDと同名のファイル（.mp4、.mkv、.webm、.mov）を探す。見つからない場合に限り yt-dlp で取得する。--seconds は変換時間の上限で、ダウンロードは原則全編。秒数を指定した出力には _5s などの接尾辞が付く。検証済みの出力と同名のファイルを置き換える場合は --overwrite を付ける。

```powershell
uv run python main.py --sample 1
uv run python main.py --sample 1 --version 30 --seconds 10
uv run python main.py --sample all
uv run python main.py --sample 2 --mode ecc --seconds 5
uv run python main.py --url "https://youtu.be/FtutLA63Cp8" --input ".\original\FtutLA63p8.mp4" --seconds 10
```

--sample all は1本の取得に失敗しても次を処理する。--url で動画IDを指定した場合も同じ順でファイルを探す。入力は通常の正立・正方画素動画を想定。縦横比を維持し、足りない部分はグレーで埋める。回転メタデータ、音声は引き継がない。全入力フレームを独立に処理し、入力の平均fpsで一定間隔に出力する。可変fpsの個別の時刻は維持しない。

## 白黒対称の空間最適化

通常の変換に `--spatial` を付ける。省略すると従来の方式を使う。静止判定や履歴の利用は行わず、各フレームの情報だけで決める。出力名には `_spatial` が付く。

```powershell
# Bad Apple!! の全編。パディングだけで輪郭を保護
uv run --locked python main.py --sample 1 --spatial --ecc-rate 0

# さらに各ブロックの訂正可能語数の50%まで書き換えを許可
uv run --locked python main.py --sample 1 --spatial --ecc-rate 0.5
```

- 元映像をセル解像度に縮小し、輝度128を境に白黒を決める。8近傍に反対色があり、輝度差が32以上の場所では、輪郭の両側を優先する。反対色の隣接セルが4個以上ある細線や孤立点にはさらに重みを加える。縦横比の調整用に加えた余白は輪郭検出から外す。
- art モードでは、各RSブロックのパディングビットと対応するパリティ変化をまとめて扱う。重みの高いセルから順に、すでに確定したセルを保ちながらGF(2)上で消去法を適用する。余白より映像内部を優先し、輪郭以外の中間調は白黒を反転しても同じ規則でディザ処理する。QR機能パターンは従来どおり保持する。
- ECC上限が正なら、残った輪郭誤差と局所的な明暗の偏りをコードワード単位で補正する。5×5の範囲で元映像が同じ色のセルを数え、一致率が80%を下回った場所の優先度を上げる。80%は重みを決める目安で、一致率の下限保証はない。`--mode ecc` では通常QRに対するこの補正だけを使う。
- 白と黒に同じ評価規則を使う。URLやQRの構造が固定されるため、元画像を反転したときにQR全体がそのまま反転するわけではない。フレームごとに制御対象が変わり、ちらつきが増える場合がある。Numbaの初回コンパイルには数秒かかる。

### Bad Apple!! 全編の比較

[比較動画](output/BadApple_spatial_comparison.mp4) ／ [画素評価](output/BadApple_spatial_metrics.csv) ／ [復号結果](output/BadApple_spatial_decode.csv)

Version 20 M、1080px、30 fps、6,572枚。左列は従来版、右列は空間最適化、上段はECC上限0%、下段は50%。従来版は `privious/output/BadApple_current0.mp4` と `BadApple_current.mp4` を使用。

|方式|輪郭の一致率|黒い内部の一致率|白い内部の一致率|フレーム間の反転率|
|---|---:|---:|---:|---:|
|従来 0%|74.20%|78.71%|78.26%|15.14%|
|空間最適化 0%|96.30%|85.47%|85.11%|16.86%|
|従来 50%|76.95%|83.95%|83.81%|14.15%|
|空間最適化 50%|98.98%|89.31%|89.11%|16.07%|

一致率は縮小後の元映像を基準に、余白と機能パターンなどを除くデータ・パリティセルで集計。評価時は8近傍に反対色がある全セルを輪郭とし、最適化の輝度差条件は課していない。反転率は外枠を除く97×97セル全体の隣接フレーム間の平均。新方式2本は保存後の1080pxと面積平均で縮小した360pxの両方で、ZXing-C++が全フレームから正しいURLを復元した。隣接2枚を50%ずつ合成する簡易試験では従来の182/6,571組から167/6,571組に低下した。スマートフォンでの読み取り時間は未測定。

## 固定の使用上限と並列処理

`--ecc-rate` で、各Reed–Solomonブロックの訂正可能語数のうち絵柄に使ってよい割合を0〜1で指定する。動画全体に同じ上限を適用し、各フレームを独立に処理する。省略時は art で 0、ecc で 0.5。指定した場合は出力名に `_ecc50` などの百分率が入る。`--level` はQR自体の誤り訂正レベルを選ぶ。

```powershell
# サンプル1の全編を50%上限で生成
uv run python main.py --sample 1 --ecc-rate 0.5

# 冒頭15秒を5段階で比較
foreach ($rate in '0','0.25','0.5','0.75','1') {
    uv run python main.py --sample 1 --seconds 15 --ecc-rate $rate
}

# 並列数を手動で調整する例
uv run python main.py --sample 2 --ecc-rate 0.25 --workers 4 --threads 8
```

art では、パディング最適化後のQRを基準にする。各コードワードを元の濃淡に近い白黒に置き換えたときの画素誤差の減少量を求め、改善の大きい語からブロックごとに選ぶ。機能パターンは変更しない。

1ブロックごとに「訂正可能語数 × 指定率」の小数部分を切り捨てる。Version 20 M では各ブロック13語で全16ブロック。0.5 を指定すると各6語まで、合計96/208語（46.15%）が上限になる。`mean ECC` は全フレームで実際に変更した語数の平均と割合。1 を指定すると撮影時の誤りに備えた余裕を使い切る場合がある。

`--workers` はフレーム生成と保存後の検証にそれぞれ使うワーカー数。`--threads` はH.264エンコーダーのスレッド数。両方とも正の整数で、省略時は論理CPU数から自動設定する。動画のデコードにも別途スレッドを使用する。フレームの順序は保持する。

## 解像度と符号化

標準は --version 20 --size 1080。QR本体は97×97セル、1セル10px、各辺の白い余白は55px。--version 30 は137×137セル、1セル7px。余白は最低4セル。各セルは全面白または全面黒。誤り訂正レベルは --level L/M/Q/H で設定する。出力サイズは偶数。小さい型番では長いURLが収まらない場合がある。

- --mode art（標準、M）は終端の後の埋め草を画像に合わせて変え、Reed–Solomon符号を整合させる。URLと終端を固定したまま、GF(2)上で独立なビットを各ブロック全体から選び、階調をディザで近似する。所定の交互パディングを変えているため規格完全準拠ではなく、厳格なリーダーでの互換性は保証できない。画素誤差の大域最適解は保証しない。
- --mode ecc（既定H）は通常のパディングで符号化した後、各RSブロックの指定上限まで、画素誤差が大きく減る語の順に上書きする。
- 生成時に全フレームでZXing-C++を使ってURLの完全一致を確認する。失敗したフレームは通常のQRに戻し、fallback件数を表示する。
- 標準の `_play.mp4` は再生互換性を重視した H.264 High（yuv420p、QP 10）。圧縮自体は非可逆。黒と白に輝度の余裕を持たせ、グレースケールに戻したときに微小な圧縮誤差が残りにくくしている。
- `--lossless` は従来の H.264 可逆圧縮（QP 0）を使用し、末尾に `_play` を付けずに保存する。High 4:4:4 Predictive に対応していないプレーヤーでは再生できない場合がある。
- どちらの形式も動画を再度デコードし、全フレームの白黒2値とURLを検査してから確定する。--skip-verify で保存後の検査だけを省略できる。再投稿・再エンコード後の二値性や実機での認識は別途確認が必要。

## 再現テスト

`uv run python -m unittest` で訂正語数の上限、デコード、並列処理の順序を検査できる。

uv run python benchmark.py で各型番について3種類のURLと合成の帆船映像（4対3、16対9、9対16を各20枚）を使い、1080px画像とその縮小結果を検証する。実際のYouTube映像は使用しない。ZBarの追加テストは pyzbar と ZBar が使える場合のみ実行する。

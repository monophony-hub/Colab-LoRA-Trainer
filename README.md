# Colab LoRA Trainer

Google Colab で SDXL / Illustrious 系の LoRA を学習するための日本語 Notebook です。
Google Drive 上の画像データから、WD14 による自動タグ付け、キャプション編集、kohya sd-scripts による学習、途中保存・再開、LoRA ファイルの保存まで行えます。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/monophony-hub/Colab-LoRA-Trainer/blob/main/Colab-LoRA-Trainer.ipynb)

## 特徴・動作環境

- Google Colab 無料枠の T4 GPU を想定（GPU の割り当て・利用時間は保証されません）。
- Illustrious 系の SDXL キャラクター LoRA で学習完了を確認済み。
- Google Drive の画像フォルダ、ZIP ファイルの両方に対応。
- Civitai から学習用チェックポイントを取得。
- WD14 の自動タグ付けと手動修正。
- SDXL U-Net の LoRA 学習、アスペクト比に応じたバケット処理。
- fp16 / AdamW8bit / gradient checkpointing / latents・text encoder outputs のディスクキャッシュによる省メモリ化。
- 学習途中の safetensors と学習状態を Drive に保存。
- 学習済みの標準LoRAの固定Rank圧縮・拡張（QR-SVD、学習不要、元ファイルは保持）。

Illustrious 固有の学習アルゴリズムではなく、SDXL 用の学習方式を使用しています。他の対応 SDXL チェックポイントや画風 LoRA にも応用できますが、動作・品質を確認したのは Illustrious 系のキャラクター学習です。SD1.5、FLUX 等には対応していません。

> [!IMPORTANT]
> Colab の環境や依存ライブラリは変化します。この Notebook は sd-scripts v0.13.1 を使用します。無料枠の T4 での動作実績はありますが、将来の Colab 環境での動作や必要な RAM を保証するものではありません。

## 学習設計・品質改善ガイド

Notebook の操作手順に加え、SDXL / Illustrious LoRA の目的別データセット、キャプション、パラメータ、症状別対処を調査出典と実証レベル付きで整理しています。

- [総合ガイド（学習設定と追加学習）](docs/LORA_TRAINING_GUIDE.md)
- [目的別データセット・キャプション](docs/DATASET_CAPTION_GUIDE.md)
- [トラブルシューティング・評価・比較実験](docs/LORA_EVALUATION.md)
- [調査出典と実証レベル](docs/LORA_REFERENCES.md)

推奨する初回試験値は未検証の仮説として区別しています。

## 1. 準備

### Google Colab

1. 上の **Open In Colab** をクリックする。
2. 必要に応じて「ファイル」→「ドライブにコピーを保存」で、自分用の Notebook を作成する。
3. 「ランタイム」→「ランタイムのタイプを変更」から、ハードウェア アクセラレータに T4 GPU を選択する。
4. Google Drive へのアクセスを許可する（セル1実行時）。

保存済み Notebook に以前の設定が残っている場合があります。特に Character、Civitai_URL、Run_Name、Mode、Resume_Path、Start_Training を確認し、意図しない学習を開始しないようにしてください。最初から「すべてのセルを実行」するのではなく、順番に実行することを推奨します。

### Google Drive

デフォルトの Root は `/content/drive/MyDrive/LoRA` です。Google Drive の「マイドライブ」に、次のような構成で学習データを置きます。

**フォルダ形式の場合**

```text
マイドライブ/
└── LoRA/
    └── datasets/
        └── example_char/
            ├── 001.png
            ├── 002.jpg
            ├── 003.webp
            └── ...
```

セル1で Character = `example_char`、Dataset_Mode = `folder` に設定します。

**ZIP 形式の場合**

```text
マイドライブ/
└── LoRA/
    └── datasets/
        └── example_char.zip
```

セル1で Character = `example_char`、Dataset_Mode = `zip`、Zip_File = `example_char.zip` に設定します。
ZIP 内に画像と同名の .txt キャプションを含めることもできます。画像のベース名（拡張子を除いた名前）は ZIP 内で一意にしてください。

ZIP は Drive 内の `datasets/_zip_imports/<Character>/<ZIPのハッシュ>/` に展開されます。同じ ZIP を再利用すると編集済みのタグが保持されます。ZIP の内容を変更すると、新しい展開先になります。元の ZIP は変更されません。

### ベースモデル

Civitai の **SDXL / Illustrious 系チェックポイント（safetensors）** を用意します。LoRA 自体や別アーキテクチャのモデルをベースモデルとして指定しないでください。

Civitai_URL にモデルページの URL（バージョン指定を推奨）、またはダウンロード URL を入力します。例えば：

```text
https://civitai.com/models/モデルID?modelVersionId=バージョンID
https://civitai.red/api/download/models/バージョンID?fileId=ファイルID
```

civitai.com / civitai.red の HTTPS URL に対応しています。上記の ID は実際の値に置き換えてください。

認証が必要なモデルの場合は、Colab 左側の鍵アイコン（シークレット）で `CIVITAI_API_TOKEN` を登録し、Notebook からのアクセスを許可した上で Use_Civitai_Auth = True にします。API キーを URL や Notebook に直接書かないでください。

## 2. パラメータの設定（セル1）

### データ・保存先

| パラメータ | 設定例 | 説明 |
| --- | --- | --- |
| Root | /content/drive/MyDrive/LoRA | Drive 内の作業ルート |
| Character | example_char | データの識別名、出力フォルダ名、LoRA のファイル名に使用 |
| Run_Name | test01 / run01 | 同一キャラクター内での実験名。新規実験ごとに変更 |
| Dataset_Mode | folder / zip | 入力データの形式 |
| Zip_File | example_char.zip | ZIP のファイル名。zip モードで使用 |
| Trigger | mychar01 | 生成時に LoRA の対象を呼び出すためのトリガーワード |
| Civitai_URL | モデルの URL | 学習のベースとなる SDXL モデル |
| Use_Civitai_Auth | False | 認証が必要なら True |
| Cache_Model_To_Drive | False | True でベースモデルを Drive にキャッシュ。再接続時の再取得を減らせるが数 GB の空き容量が必要 |

Character、Run_Name は英数字・アンダースコア等の扱いやすい名前を推奨します。Character は管理用の名前であり、生成プロンプトで使う名前は Trigger です。新規学習時に既存の Run_Name を上書きすることはできません。

### 学習設定

まず 100 steps で一通り動作することを確認し、その後、別の Run_Name で本学習することを推奨します。

| パラメータ | 動作確認 | 本学習の開始例 | 説明 |
| --- | ---: | ---: | --- |
| Resolution | 1024 | 1024 | 学習解像度。縦長・横長もバケットで処理 |
| Repeats | 10 | 10 | 1エポック中の画像の繰り返し数 |
| Total_Steps | 100 | 2000 | 学習の目標ステップ数（再開時の既知の注意点は後述） |
| Save_Every | 50 | 200 | 途中保存するステップ間隔 |
| Rank | 32 | 32 | LoRA の表現容量（4 / 8 / 16 / 32 / 64） |
| Alpha | 16 | 16 | LoRA のスケーリング係数 |
| LR | 0.0001 | 0.0001 | 学習率 |
| Seed | 42 | 42 | 乱数シード |
| Optimizer | AdamW8bit | AdamW8bit | 省メモリのオプティマイザ |
| Low_RAM | True | True | RAM が少ない環境向け |

本学習の値は 20～30 枚程度のキャラクターデータを想定した出発点であり、最適値を保証するものではありません。

- 画像数 × Repeats が、batch size = 1 での1エポックのおおよそのステップ数です。例：27枚 × 10 = 270 steps/epoch。
- Total_Steps は学習の目標更新回数です。Repeats を増やすだけで総更新回数が増えるわけではありません。
- 途中保存した LoRA を比較し、最もよく再現できるものを採用してください。学習しすぎると衣装や構図などが固定され、自由度が低下する場合があります。
- メモリ不足の場合は Resolution = 768、Rank = 16、Alpha = 8 を新しい Run_Name で試します。Low_RAM=True および現在のセル8の full_fp16 設定が T4 での動作確認時に使われています。full_fp16 はメモリを節約しますが、数値の安定性も確認してください。

## 3. Notebook の実行手順

| セル | 内容 | 操作 |
| --- | --- | --- |
| 1 | 基本設定・Drive 接続 | 上記パラメータを入力して実行 |
| 2 | 環境構築 | 依存ライブラリ・sd-scripts の準備 |
| 3 | データ読み込み | 画像の枚数、ZIP 展開結果などを確認 |
| 4 | WD14 自動タグ付け | Threshold を設定して実行 |
| 5 | タグの確認 | 画像とキャプションを確認 |
| 6 | タグの修正 | プレビューしてから Apply_Edit=True で反映 |
| 7 | モデル・学習用データの準備 | Civitai から取得し、学習用データをステージング |
| 8 | 学習設定 | 新規学習なら Mode=new、Resume_Path と Weights_Path は空欄 |
| 9 | 学習開始 | Start_Training=True にして実行 |
| 10 | 結果確認 | 保存済み LoRA と再開用 state の一覧を表示 |
| 11 | Rank変換（任意） | 学習済みLoRAの圧縮・拡張。学習とは独立 |

セル7以降を実行する前に、セル5・6でキャプションが適切か確認してください。セル9のログでエラーが出た場合は、最後の RuntimeError だけでなくその前にある原因メッセージも確認します。

### およその実行時間

無料枠の T4 で実際に学習した際、1024 解像度、Rank 32、batch size 1 で **約2.46～2.51秒/step** でした。

| ステップ数 | 学習ループの概算 | セル9全体の目安 |
| ---: | ---: | ---: |
| 100 | 約4分 | 約9分（実測） |
| 500 | 約21分 | 約26分 |
| 800 | 約33分 | 約38分 |
| 1000 | 約41分 | 約46分 |
| 1500 | 約62分 | 約67分 |
| 2000 | 約82分 | 約87分 |

セル9全体の概算は 1 step = 2.46 秒、モデル読み込み・キャッシュ作成・保存等の初期処理を約5分と仮定しています。セル1～8の環境構築、ベースモデルのダウンロード、自動タグ付けの時間は別途必要です。途中保存の頻度、GPU、画像、Drive やネットワークの速度により変動します。再接続時にも準備時間が発生します。

学習中のログ例：

```text
steps:  50%|...| 1000/2000 [41:00<41:00, 2.46s/it, avr_loss=0.073]
```

- 1000/2000：進捗バーの現在値 / 目標値。
- 2.46s/it：1ステップあたりの平均秒数。残り時間の計算に利用できる。
- avr_loss：平均損失。学習の安定性を見る参考値であり、値が小さいほど生成品質が高いとは限らない。

再開時は後述の既知のステップカウントの問題により、表示される進捗や残り時間が正確でない場合があります。

## 4. Colab が切断した時の再開方法

Colab のランタイムが終了しても、途中保存した学習状態が Google Drive に残っていれば再開できます。ブラウザとの接続だけが切れ、学習がまだ進行している場合は再実行せず、まず実行状況を確認してください。

### 通常の再開手順

1. T4 GPU のランタイムに接続する。
2. セル1で前回と同じ Character、Run_Name、ベースモデル、データ、Trigger、Resolution、Rank、LR、Total_Steps、Save_Every などの設定を指定する。
3. セル1 → 2 → 3 → 7 を実行する。既にキャプションが完成している場合、セル4～6は省略できる。
4. 必要に応じてセル10を実行し、最新の完全な state のパスを確認する。
5. セル8で Mode = `resume`、Resume_Path に再開元の state **フォルダ**のパスを入力する。Weights_Path は空欄。
6. セル8を実行し、設定が一致することを確認する。
7. セル9で Start_Training = True にして実行する。

Resume_Path の例（実際の出力先に置き換えてください）：

```text
/content/drive/MyDrive/LoRA/output/example_char/run01/attempt_20270101_010101_000000/example_char-step00000800-state
```

Resume_Path に指定するのは .safetensors ファイルではなく、末尾が -state のディレクトリです。再開用 state にはモデル、オプティマイザ、スケジューラ、乱数状態などが保存されます。保存中に切断された場合は不完全なことがあるため、ひとつ前の完全な state を使ってください。

再開時はデータやキャプションを変更せず、元の run_config.json と同じ設定を使います。Total_Steps は元の値（例：2000）のままとし、残りステップ数（例：1200）には変更しません。

### Mode の違い

| Mode | 用途 | 必要な入力 |
| --- | --- | --- |
| new | 最初から学習 | 新しい Run_Name |
| resume | 学習状態とオプティマイザ等を復元して再開 | 元の Run_Name、Resume_Path |
| weights | 保存済み LoRA の重みを初期値として新たに学習 | 新しい Run_Name、Weights_Path に LoRA の .safetensors |

weights はオプティマイザ等を復元しないため、resume と同じ厳密な継続学習ではありません。学習条件を変更して追加学習したい場合などに使います。

### 完成済みLoRAから追加学習する（背面・衣装・構図の補強）

この用途では **Mode = `weights`** を使用します。現行Notebookはsd-scriptsの `--network_weights` に対応しており、完成済みLoRAを初期値として追加学習できます。元のLoRAや既存runは上書きしません。

1. 元の学習データに新しい背面画像とキャプション（例: `from behind`）を加えたデータセットを用意。背面だけに偏らず正面・側面も含めます。
2. セル1: `Character` と `Trigger` は元と同じ、`Civitai_URL` は**同一ベースモデル・バージョン**。新しい `Run_Name`（例: `run02_back`）を指定。
3. `Total_Steps = 400`（**追加するステップ数**。元の2000を足して2400にする必要はありません）、`Save_Every = 100`、`LR = 0.00005` など少量・低学習率から試します。元LoRAの `Rank` / `Alpha` は変更しません。
4. セル1～7で準備します。セル4で既存キャプションは上書きされないため、新画像のタグをチェックしてください。
5. セル8: `Mode = "weights"`、`Weights_Path` に**元runのLoRAファイルそのもの**を指定。例:

   ```text
   /content/drive/MyDrive/LoRA/output/charaA/run01/attempt_YYYYMMDD_HHMMSS_xxxxxx/charaA.safetensors
   ```

6. セル8でファイル・U-Net LoRA形式・Rank/Alphaの検査が通り、`--network_weights` が表示されることを確認。セル9で `Start_Training=True`。
7. セル10で新しい `run02_back` のsafetensorsを確認し、**同じSeed・プロンプトで正面と背面の両方**を元LoRAと比較します。

**重要:** weightsモードではoptimizer・スケジューラ・累積ステップは引き継ぎません。新しい `Total_Steps` をゼロから実行します。したがって、Colab切断後に同じ学習を厳密に再開する `resume` とは異なります。学習元ファイルのRank/Alphaに合わせないとエラーになります。背面だけを学習すると正面が劣化する可能性があるため、旧画像を混ぜてください。

学習元LoRAは、セル10のファイル一覧からコピーできます。**末尾が `-state` のフォルダではありません。** モデル形式に異常がある場合はセル8で止まるようにしています。実際のGPU学習と生成結果はColab側で確認してください。

### 既知の注意点：再開時のステップ数

現在の sd-scripts v0.13.1 と Notebook の再開設定（--resume / --skip_until_initial_step）では、再開後の進捗バーや保存ファイルのステップ番号が、実際の累積更新数と一致しないことが確認されています。

実際の学習例：

| 項目 | 記録値 |
| --- | ---: |
| 目標 Total_Steps | 2000 |
| 画像27枚 × Repeats 10 | 270 steps/epoch |
| 再開元のステップ | 800 |
| 再開後の進捗バーの分母 | 1740 |
| 終了時の進捗バー | 1360/1740（78%） |
| 終了時の train_state.json の step（ログ） | 1620 |
| 再開後の学習ループの時間 | 約56分 |

この事例では、元の800 steps の state を読み込んだものの、内部のステップ処理は 800 - 270 × 2 = 260 として扱われ、進捗の分母は 2000 - 260 = 1740 になりました。エポック上限で学習が終了し、進捗100%に達しなくても最終 LoRA と state が保存されました。ログから推定した実際の累積更新数は 800 + 1360 = 約2160 steps です。

これはこの事例の挙動であり、再開時の正確な累積ステップ数や終了タイミングは保証できません。再開後の保存ファイルの名前だけで実際の学習量を判断しないでください。ログと途中の state を保存し、結果を確認してください。特に何度も再開する場合は注意が必要です。正確なステップ管理が必須の場合は、現行 Notebook での再開に依存せず、実装を修正・検証する必要があります。

## 5. 完成した LoRA の確認

### 出力ファイルの場所

セル10を実行すると、各学習試行の LoRA ファイルと state の一覧が表示されます。

```text
LoRA/
└── output/
    └── example_char/
        └── run01/
            ├── run_config.json
            └── attempt_<日時>/
                ├── example_char-step00000200.safetensors
                ├── example_char-step00000200-state/
                ├── ...
                ├── example_char.safetensors
                ├── example_char-state/
                ├── train.log
                └── FINISHED.txt
```

- example_char.safetensors：学習終了時の LoRA。
- example_char-stepXXXXXXXX.safetensors：途中保存した LoRA。
- -state フォルダ：学習再開用。生成ソフトに入れる必要はない。
- train.log：学習ログ。
- FINISHED.txt：学習プロセスが正常終了した場合に作成される目印。生成品質や目標ステップへの厳密な到達を保証するものではない。

### ComfyUI で生成して評価する

1. Drive から確認したい .safetensors をダウンロードする。
2. ComfyUI の `models/loras/` に配置する。
3. 学習に使用したベースモデル（SDXL / Illustrious）を Load Checkpoint で読み込む。
4. Load LoRA ノードで学習済み LoRA を選択し、MODEL と CLIP の接続に挿入する。
5. プロンプトに Trigger（例：mychar01）とポーズ・衣装・背景などの指定を入れる。
6. strength_model はまず 0.8 程度で確認する。0.5、0.8、1.0 なども比較する。この Notebook は U-Net のみを学習するため、strength_clip は 0 でもよい。
7. 同じプロンプト・seed・解像度・サンプラー等で、LoRA なし、途中保存 LoRA、最終 LoRA を比較する。

評価するポイント：

- キャラクターの顔、髪型、目の特徴などが再現されるか。
- 学習データと異なる表情、ポーズ、視点でも同一人物に見えるか。
- 衣装や背景をプロンプトで自由に変更できるか。
- 学習データ特有の構図や背景が不必要に再現されないか。
- 画像が崩れる、特定の表情や服に固定される等の過学習がないか。

最終ステップが常に最良とは限りません。例えば 600、1000、1400、最終モデルなどを比較して、目的に合うものを選びます。

### Rankの圧縮・拡張（セル11・任意）

学習済みの標準kohya LoRAを、学習せずに別の固定Rankへ変換できます。
sd-scripts v0.13.1 の `networks/resize_lora.py` のQR-SVDを利用します。全層を指定Rankにそろえるため、上流のRank変換処理全体ではなく、QR-SVD関数を使用しています。

1. 新しいColabセッションではセル1・2を実行します。既に環境構築済みならそのままセル11を使えます。セル3～10、ベースモデルのダウンロード、画像データは不要です。現行の環境構築はGPUランタイムを要求します。
2. 以下のパラメータを設定し、`Start_Conversion=True` でセル11を実行します。

| パラメータ | 初期値 | 説明 |
| --- | --- | --- |
| LoRA_Path | 空欄 | Drive等にある変換元の `.safetensors` の絶対パス。stateフォルダは不可 |
| New_Rank | 8 | 4 / 8 / 16 / 32 / 64。元より小さければ圧縮、大きければ拡張 |
| Save_Precision | fp16 | fp16 / bf16 / float（float32） |
| Conversion_Device | cpu | cpu / cuda。変換のみCPUで実行可能 |
| Start_Conversion | False | Trueにした場合のみ実行 |

保存先は `Root/rank_converted/<元ファイル名>_rank<Rank>_<UTC日時>/<元ファイル名>_rank<Rank>.safetensors` です。変換前後のRank・Alpha・ファイル容量・重み差分のノルム保持率を表示します。毎回別フォルダに保存し、元LoRAや学習用stateは変更しません。

**変換時の注意**

- 固定Rank・共通のAlpha/Rank比を持つ通常のkohya LoRAを対象とします。U-Net、標準Text Encoder重みを変換できます。可変Rank・層別Alpha・DoRA・LyCORIS等は非対応です。対象Rankが層の次元を超える場合や不正な重みはエラーになります。
- Alpha/Rank比を維持します。例えばRank 32 / Alpha 16をRank 8へ変換するとAlpha 4、Rank 8 / Alpha 4をRank 32へ変換するとAlpha 16になります。
- 圧縮は小さい特異値の成分を削減する非可逆変換です。拡張は既存の重み差分を保存精度の丸め誤差の範囲で維持し、追加学習可能な余地を増やします。圧縮で失われた情報は拡張しても復元しません。
- ノルム保持率は保存精度への丸め前の数学的な値であり、画像品質の保持率ではありません。元LoRAと変換先を同じSeed・プロンプト・強度で比較してください。元の学習ステップ等のメタデータは履歴として残します。
- 同じ保存精度なら主な重み容量はRankにほぼ比例しますが、Alphaやメタデータも含むため容量比は厳密には一致しません。

**変換後のLoRAから追加学習する場合**

- 新しい `Run_Name`、元と同じベースモデル・Triggerを使い、セル1の `Rank` と `Alpha` を変換後の値に設定してください。
- セル8で `Mode=weights`、`Weights_Path` に変換後ファイルを指定します。既存の検査に従い、セル9で新しい追加学習を開始します。
- 現行Notebookの学習・weightsモードはU-Netのみ、Alphaは整数1～Rankです。Text Encoderを含む変換結果や、Alphaがこの範囲にない変換結果はそのまま追加学習できません（生成用には使用可能な場合があります）。
- optimizerやスケジューラのstateは変換しません。元のstateから異なるRankで `resume` することはできません。元のRankでの厳密な再開と区別してください。

新機能の構文・保存処理（模擬変換）・QR-SVDの数学的性質（NumPyによる再現）は確認済みですが、実際のColabのPyTorch/GPU環境と実LoRAによる生成・追加学習は未検証です。

## 6. 学習データの作り方

### キャラクター LoRA

最初は、対象キャラクターの特徴が明確な画像20～30枚程度を用意します。枚数よりも、一貫性と適度な多様性が重要です。

25枚の場合の構成例：

| 構図 | 枚数の目安 |
| --- | ---: |
| 顔アップ | 6 |
| 上半身 | 8 |
| 全身 | 8 |
| 横顔・斜め・異なる視点など | 3 |

表情、ポーズ、背景、光の当たり方も適度に変化させます。衣装を自由に変えたい場合は複数の衣装を含め、特定衣装もキャラクターの一部として覚えさせたい場合はその衣装の一貫性を重視します。

#### 注意点

- 同じキャラクターであること。髪色、目、顔つき、特徴的な装飾などのブレを減らす。
- 低画質、強いぼけ、手や顔などに大きな破綻がある画像、透かしや大きな文字入り画像を避ける。
- ほぼ同一の画像や連続した微小な差分ばかりにしない。
- キャラクターを覚えさせたい場合は、他の人物が写り込む画像をなるべく避ける。
- 学習させたい特徴と、自由に変更したい要素を区別する。
- 利用・学習する権利や許可のあるデータを使い、ベースモデルの利用条件にも従う。

#### 画像の解像度

1024×1024 に統一する必要はありません。SDXL では面積が約100万画素の画像が良い出発点です。

- 1024×1024（正方形）
- 832×1216（縦長）
- 1216×832（横長）

Notebook では aspect ratio bucket が有効です。832×1216 の画像は実際に同サイズのバケットで学習できました。元画像の比率を維持し、無理に1024×1024へ変形したり、重要な部分を切り落としたりする必要はありません。PNG、JPG/JPEG、WEBP に対応しています。

### 画風 LoRA への応用

同じ SDXL 学習方式で画風 LoRA を試すこともできます。その場合は同じ画風の画像を集め、人物、衣装、背景、構図、内容には多様性を持たせる方針にします。特定のキャラクターばかりでは、画風とキャラクターが結びつく恐れがあります。まず30～100枚程度を出発点として検討し、生成結果で調整してください。画風学習での最適設定は未検証です。

## 7. タグのつけ方

各画像に対応する UTF-8 の .txt ファイルを用意し、カンマ区切りでタグを書きます。

```text
001.png
001.txt
002.jpg
002.txt
```

### WD14 自動タグ付け（セル4）

Threshold = 0.35 を初期値として試します。

- 小さくすると多くのタグが付く一方、誤認識が増えることがあります。
- 大きくすると少数の確信度が高いタグに絞られますが、必要なタグが抜ける場合があります。
- この Notebook は WD14 の一般タグを利用し、Trigger を先頭に自動挿入します。
- 既に .txt がある画像は自動タグ付けで上書きされません。必要に応じてセル6で修正します。

### タグの考え方

キャラクター LoRA では、**トリガーに覚えさせたい特徴**と、**プロンプトで変更したい要素**を意識します。

例えば、キャラクターの顔・髪型・目をトリガーで呼び出し、衣装や表情、ポーズ、背景は自由に変更したい場合：

```text
mychar01, 1girl, solo, white shirt, smile, upper body, outdoors
```

```text
mychar01, 1girl, solo, black jacket, serious, standing, full body, indoors
```

- 全画像に共通する Trigger を入れる。
- 衣装、表情、構図、ポーズ、背景など、画像ごとに変わる要素を正しく記述する。
- 誤認識や重複したタグを削除する。
- 髪型・髪色などをトリガーと結びつけて学習させたい場合、対応タグを減らす方法を試せる。逆に個別制御したい場合は残す。タグを消せば必ず特徴を学習できるというわけではない。
- 画風 LoRA では、画風のトリガーと画像の具体的な内容を区別してタグ付けする。

### 手動修正（セル5・6）

セル5で画像とタグを比較し、セル6で編集します。

```python
Apply_Edit = False
Remove_All = "watermark, blurry"
Add_All = "solo"
Edits = {
    "001.png": "1girl, solo, smile, white shirt, upper body",
    "002.jpg": "1girl, solo, standing, outdoors",
}
```

- Remove_All：全画像から削除したいタグをカンマ区切りで指定。
- Add_All：全画像に追加したいタグを指定。実際にすべての画像に該当する場合のみ使用。
- Edits：画像ファイル名をキーにキャプション全文を置き換える。
- Apply_Edit=False：変更内容のプレビューのみ。
- 内容を確認後、Apply_Edit=True にして再実行すると .txt に反映される。Trigger は先頭に保持され、重複は整理される。

学習データやタグを変更した場合は、学習再開ではなく、新規 Run_Name で改めてセル1から実行してください。

## 8. トラブルシューティング

| 状況 | 対応 |
| --- | --- |
| GPU が利用できない | ランタイムのタイプとGPU割り当てを確認。無料枠の割り当てがない場合は時間を置く |
| Civitai のダウンロードに失敗 | HTTPS URL、モデルバージョン、fileId、認証の必要性、アクセス権を確認 |
| CUDA out of memory / SIGKILL | Low_RAM=True を確認。解消しなければ新しいランタイムで試し、Resolution=768、Rank=16、Alpha=8 の別実験も検討 |
| ZIP の画像が見つからない | datasets 以下の ZIP ファイル名、拡張子、重複する画像ベース名を確認 |
| resume で設定不一致 | 前回と同じ設定・画像・キャプション・依存バージョンに戻す |
| resume の state が不完全 | 一つ前の完全な state を指定。state がなく重みのみの場合は weights モードを検討 |
| 学習終了時の進捗が100%でない | 再開時の既知の問題を参照し、FINISHED.txt、最終 LoRA、ログを確認 |

## 9. GitHub への保存時の注意

Notebook を GitHub にコミットする前に、実行結果を消すか、Colab の Notebook 設定でコードセルの出力を保存しない設定を有効にしてください。セルの入力に書いたパラメータは出力を消しても残るため、個人用のパス・キャラクター名など公開不要な設定も確認してください。

API キー、学習用画像、モデル、学習ログなど、公開する必要がないデータはリポジトリに含めないようにしてください。誤って API キーを公開した場合は履歴削除だけでなくキーを失効・再発行してください。

## 参考

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Civitai](https://civitai.com/)
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)

## ライセンス

[LICENSE](LICENSE) を参照してください。使用するベースモデル、タグ付けモデルおよび依存ライブラリについては、それぞれの利用条件を確認してください。

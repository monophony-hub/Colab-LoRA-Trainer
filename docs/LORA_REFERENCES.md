# 出典一覧・実証レベル・調査限界

[総合ガイド](LORA_TRAINING_GUIDE.md) | [データセット・キャプション](DATASET_CAPTION_GUIDE.md) | [評価と実験](LORA_EVALUATION.md)

調査日：2027-01-01（JST）。公式ドキュメント、公開コード、モデルカード、論文、技術記事、Civitai記事、Reddit投稿を対象に調査した。以下は確認できた範囲の要約であり、原文を転載しない。公開ページは更新・削除されることがある。

## 1. 証拠の分類

| レベル | 意味 |
| --- | --- |
| F | 公式仕様、モデルカード、ソースコード。機構・対応可否の根拠 |
| L | 本プロジェクトの学習記録。対象環境の動作実績、単発と反復比較を区別 |
| E | 論文・公開比較実験。比較条件と適用範囲を明記 |
| C | 制作者・技術記事の経験則や手順。再現性・一般化未確認 |
| H | 本ガイドにおける未検証の提案、設計、実験設定 |
| I | 索引・検索抜粋のみ。原ページを取得できなかった。数値推奨の直接根拠にしない |

公式資料であっても、機能仕様の記述と品質上の経験則は別。例えば、U-Netのみ／キャッシュの制約はFだが、Rank32が常に最適という結論にはならない。Eも特定データ、学習コード、ベースモデルに限定され、別条件に自動で移転しない。

## 2. 一次資料（公式、論文、公開実装）

### S1 — LoRA原論文【F/E、画像向け数値には非該当】

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- 低ランク更新を学習する方式の説明。元の実験は言語モデルであり、SDXLの最適rank・stepの証拠ではない。

### S2 — SDXL原論文【F/E】

- Podell et al., *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis* (2023 / ICLR 2024), [arXiv:2307.01952](https://arxiv.org/abs/2307.01952).
- SDXLのアーキテクチャ、2つのText Encoder、複数のアスペクト比での学習など。LoRAに必要な画像枚数の検証ではない。

### S3 — kohya-ss/sd-scripts【F、設定例はC】

- [公式リポジトリ](https://github.com/kohya-ss/sd-scripts)
- 本Notebook固定版と対応するリンク：[v0.13.1](https://github.com/kohya-ss/sd-scripts/tree/v0.13.1)、[sdxl_train_network.py](https://github.com/kohya-ss/sd-scripts/blob/v0.13.1/sdxl_train_network.py)、[networks/lora.py](https://github.com/kohya-ss/sd-scripts/blob/v0.13.1/networks/lora.py)。
- [高度な設定ガイド（main）](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_network_advanced.md)、[Dataset Configuration（main）](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md)。
- 確認内容：LoRAのrank・alpha、U-Net限定、Text Encoderキャッシュとのcaption augmentationの制約、optimizer・省メモリ、network_weightsとresumeの区別、TOMLによるdataset設定。
- GitHubのファイル取得で固定refを指定し、関連ソース・ドキュメントを参照。Web検索では固定版のページ本文は取得できなかった。本ガイドの現Notebook対応表は実際のNotebookのコードを根拠としており、mainで追加された機能をそのままv0.13.1で使用できるとはみなしていない。実行時はセル8の引数検査、固定版ソース、およびrun_configを優先。

### S4 — Diffusers 公式学習ガイド【F/C】

- [LoRA](https://huggingface.co/docs/diffusers/main/training/lora)、[DreamBooth](https://huggingface.co/docs/diffusers/en/training/dreambooth)、[SDXL](https://huggingface.co/docs/diffusers/training/sdxl)、[SDXL DreamBooth例](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_sdxl.md)。
- SDXL学習、rank、学習率、省メモリの理解に利用。Diffusers独自スクリプトの引数・デフォルトを本Notebookにそのまま適用できない。LoRAの学習率例1e-4は出発点であって最適値の実証ではない。

### S5 — Illustrious XL公式モデルカード【F】

- OnomaAIResearch, [初期版v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0), [v1.0](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v1.0), [v2.0](https://huggingface.co/OnomaAIResearch/Illustrious-XL-v2.0)。
- v0.1のDanbooru系データの説明、v1.0のタグと自然文の併用と解像度を参照。派生モデルのタグ推奨、推論設定、ライセンスは各モデルカードを確認すること。

### S6 — WD14モデルカード【F】

- SmilingWolf, [wd-v1-4-vit-tagger-v2](https://huggingface.co/SmilingWolf/wd-v1-4-vit-tagger-v2)。
- Notebookのタグ付けモデルと一致。公開ベンチマークのprecision=recallとなる閾値は0.3537。これが衣装固有のラインや視点タグに最適な閾値であるという証拠はない。

### S10 — LoRAの合成に関する研究【E】

- Shah et al., *ZipLoRA: Any Subject in Any Style by Effectively Merging LoRAs* (2023), [論文](https://arxiv.org/abs/2311.13600), [プロジェクト](https://ziplora.github.io/)。
- 個別学習したstyle/subject LoRAの合成による干渉を研究し、専用の合成方法で改善を報告。衣装とキャラの組み合わせに対する直接実証ではない。本NotebookにはZipLoRAの実装はない。

### S11 — DreamBooth原論文【E】

- Ruiz et al., *DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation* (2022), [arXiv:2208.12242](https://arxiv.org/abs/2208.12242)。
- 少数画像からの対象同定、一般クラスの生成能力を保つための研究。SDXL・IllustriousのU-Net LoRAにおける正則化画像の効果や数値を直接保証しない。

## 3. 技術記事・比較実験

### S7 — Hugging FaceのSDXL LoRA比較実験【E】

- Tsaban et al., [LoRA training scripts of the world, unite!](https://huggingface.co/blog/sdxl_lora_advanced_script) (2024)。
- SDXL base 1.0、Diffusersのadvanced DreamBooth LoRA。キャラ＋画風31枚、Webページ様式27枚、人物顔6–10枚を含む実験。詳細設定、生成例、比較、コードや実験ログへのリンクがある。
- キャラ＋画風の探索範囲：batch1〜4、1000/1500/1800 updates、AdamW/Prodigy、TE学習方法など。画風の例では1000 updatesの複数条件で良いバランスと著者が報告。ただし同時に複数の要因を調整。
- 顔の比較例は6枚で450/600/720 updates。rank4/16/32/64も比較。いずれも他の条件に依存する、限られた対象の実験である。
- 本Notebookと異なるTE学習（通常学習やpivotal tuning）、batch、精度、optimizer、schedulerの実験条件を含むため、結果の方向性を用いて**本Notebookの追加実験を設計する**。数値をそのまま推奨しない。

### S8 — ThinkDiffusionのKohya手順【C】

- [SDXL LoRA Training with Kohya](https://learn.thinkdiffusion.com/new-kohya-training/)。
- SDXLで23枚の人物写真を用いるGUI操作例。rank16/alpha8、batch2、Adafactor、LR3e-4、TEも学習する設定を含む。
- 公開された作業例だが、Illustriousとの比較・多数seedの定量評価ではない。旧版GUIに関する情報も含まれ、Notebookと相違する設定は模倣しない。

### 外部実験を比較する際の整理

| 参照 | 対象・データ | 観察した変数 | 評価の形 | 適用限界 |
| --- | --- | --- | --- | --- |
| S7 Huggy | 31枚、キャラ＋style | optimizer、Min-SNR、TE学習法、steps等 | 生成例、実験リンク | U-Netのみではない |
| S7 Web style | 27枚（14枚部分集合も） | 1500→1000 steps、batch、repeats、Min-SNRなど | 複数条件の作例 | 同時変更があり、単一因子の効果を分離できない比較あり |
| S7 face | 6〜10枚 | rank、450/600/720 updates（6枚の場合）、prior preservation等 | 顔の類似、生成柔軟性の作例 | 写真、TE設定等が異なる |
| S8 | 23枚の人物写真 | 固定の学習手順 | 作例 | 単一レシピ |
| S10 | subjectとstyleの独立LoRA | 合成法 | 論文比較 | 衣装の色・ライン数の直接検証ではない |
| S14 | SDXL人物のrank・alpha等 | 1024/Rank256/1900stepsの一例 | 個人投稿の抜粋 | 多数seed比較未確認 |

S7は本調査内で特に実践的なSDXL比較情報だが、対象が異なれば同じ条件で過学習するという点が重要。同じ枚数のキャラと衣装を同じ2000stepで学ぶことが合理的と証明したものではない。

## 4. Civitai制作者の実践ガイド

### S9 — NanashiAnonのガイド【C】

- NanashiAnon, *Cool LoRA Training Guide for Attractive People*, 2025-04-04。
- [Civitai掲載元（article 8370）](https://civitai.com/articles/8370/nanashianons-cool-lora-training-guide-for-attractive-people) / [閲覧できたCivArchiveの保存版](https://civarchive.com/articles/8370/nanashianons-cool-lora-training-guide-for-attractive-people)。
- 元はPony使用経験中心でIllustriousにも言及。角度・構図の多様性、衣装変更、クロップ、題材の広いstyleデータ、タグ編集に関する経験則を参照。20枚を一つの目安としているが、著者自身が一律の枚数の比較実験を把握していない旨を説明している。衣装クロップで頭切れを誘発した経験も述べており、独立な再現実験は確認できていない。

### S13 — Illustrious固有の学習ガイド【I】

- [Illustrious LoRA Training Guide – kohya_ss config (model 850658)](https://civitai.com/models/850658/illustrious-lora-training-guide)。
- 検索抜粋では自動タグの手動整理と独自のcaption方針を紹介。元ページおよびミラー本文の取得ができず、設定ファイル・条件・結果を確認できなかった。推奨数値の根拠には使用していない。
- [SDXL LoRAs Training Guide - Local PC Training (article 9205)](https://civitai.com/articles/9205/sdxl-loras-training-guide-local-pc-training)。
- 検索抜粋で解像度、captionの項目を確認。本文は取得不可。解像度についての経験的主張を絶対条件とはみなさない。

## 5. Redditの実践報告

以下は検索インデックス上の内容を確認したが、直接ページ本文を取得できなかったものを含む。投稿・コメントは当事者の自己申告で、生成条件や失敗例を完全には確認できない。【I/C：比較結果の再現は未確認】

| ID | 投稿リンク | 調査上の示唆（検索抜粋） | 注意 |
| --- | --- | --- | --- |
| S12 | [Anyone got empirical evidence of best SDXL Lora training settings?](https://www.reddit.com/r/StableDiffusion/comments/1nn3ca2/) | 過去に成功した設定が別の小データに適用できないという相談 | 具体的最適値の根拠なし |
| S14 | [I made a lora of my dog to see if the likeness in SDXL has increased](https://www.reddit.com/r/StableDiffusion/comments/15bdgwb/) | 19画像・1900steps、rank256、alpha1等の単発自己報告 | Illustrious/現Notebookの選択肢と異なる |
| S15 | [Comparison of SDXL Lora training previews, vs actual usage](https://www.reddit.com/r/StableDiffusion/comments/1ckb7r4/) | OneTrainerの学習中プレビューと実際の生成の差を比較した投稿 | Prodigy、rank96、styleの事例。本文・図は取得不可 |
| S16 | [SDXL LoRA training on Illustrious-XL: Character consistency is good, but the face/style drifts](https://www.reddit.com/r/StableDiffusion/comments/1r318hl/) | 25枚へ精選した後、角度再現は改善したが顔・styleの再現に課題があるという相談 | データ・比較図・解決策を確認できず |
| S17 | [For Style training, do we tag what is in the dataset images or just the trigger word?](https://www.reddit.com/r/StableDiffusion/comments/1rc8nag/) | タグの量・trigger有無・TE学習について意見が異なる | コミュニティの意見であって比較実験ではない |

Redditの数値は現ガイドの初回試験値の根拠にしていない。上記からは一般化に慎重になる必要性や評価観点のみを得た。

## 6. 本プロジェクトの実績・未検証項目

### S18 — Colab-LoRA-Trainer【F/L】

- [README（main）](https://github.com/monophony-hub/Colab-LoRA-Trainer/blob/main/README.md)
- [Notebook（main）](https://github.com/monophony-hub/Colab-LoRA-Trainer/blob/main/Colab-LoRA-Trainer.ipynb)
- 調査時のREADME blob SHA: d93cb6dbe94620932d66cca7105b76ca3b305ab6。
- Notebookの実装を確認。T4、SDXL/IllustriousキャラクターLoRAの学習、速度約2.46–2.51秒/step、再開時のstep処理不整合はREADME記録による。画像の生成品質はこの調査で再評価していない。

### 現時点で確認できていないもの

- 本Notebook・同一Illustrious checkpointでのキャラ/衣装/styleのrank・LR・stepsの全面比較。
- 固定デザイン衣装の色分離、ライン数正答率、着用者の独立性を統制した大規模比較。
- 単色＋色タグだけで任意色が出せるか、固有詳細をタグに書く／書かないどちらが優位かの一般的な結論。
- 追加学習時の新旧画像の最適比率・旧特徴保持の定量的検証。
- 本PRではGPU学習・ComfyUI生成を実行していない。公開資料の条件を整理し、現Notebook用の検証計画を作成した。
- CivitaiとRedditの一部は直接閲覧できず、保存版または検索抜粋に限られた。一次資料の確認レベルが下がるものはIとして区別した。
- 文献調査は網羅的な系統レビューではない。資料に見つからなかったことは、研究が存在しないことの証明ではない。

今後の追加情報は [評価・比較実験テンプレート](LORA_EVALUATION.md) に沿って記録し、実証値と仮説を別として更新する。

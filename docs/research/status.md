# 研究の現状と未完了事項

更新日：2026-12-10（JST）。この日付は引き継ぎ文書の作成日であり、実験実行日ではない。

## 根拠の区分
- **リポジトリ確認**：mainのcommit `07dc42e85cd89813f34fe3b213702ed11aac1d0e` に加え、後続commit `78bb0a8` / `fcce6a3` で追加されたnotebook（14 C4版およびAlpha-rank LoRA 15〜17）を確認。
- **保存資料確認**：既存の卒論・スライド成果物の下記ファイルを読んだ。数値の元CSVからの再集計は今回未実施。
- **会話由来**：過去のユーザー指示・経緯。実行完了の証拠としては扱わない。

## 保存資料が記録する状態
| 項目 | 12月5日改訂ログの記載 | 残件・制約 |
|---|---|---|
| C4評価 | Llama主CSV187件＋別対照の非重複3件＝190件完了 | Gemma、Llama任意full KS4件、09/12等のC4拡張は未完了 |
| notebook09 | MAIN153行を51組に対応付け | HとLHは一般に同rankでない。下側保持とrank増加を分離する |
| notebook17 | 保存済み50条件＝再利用26＋新規系列24 | 環境A/Bを区別。残り条件は未完了 |
| notebook17の0.5%削減 | 環境Bで18条件が揃う | PPLと生成指標で一貫した配分優位性なし。1%削減は途中 |
| ViT pruning | 過去ログを利用 | 現行コード修正後の再実行ではない。cacheと実測削減率に制約 |

同ログではLHが同rankの上位保持より良かった条件をDEなし4/26、あり2/25と記録している。これはログの転記であり、新たな統計検証ではない。
C4共通50行列ではDEによる悪化軽減、未圧縮LoRAはWikiText-2で改善・C4で悪化と記録されている。適応と圧縮回復を区別し、一般的な優位性を主張しない。

## notebook17の保存設定
`nb17_common.json`で確認した値：
- model：Qwen/Qwen2.5-0.5B、revision：060db6499f32faf8b98477b0a26969ef7d8b9987
- max_length=256、completion+EOSのみのtoken加重loss、adapter未mergeで評価。
- greedy生成、generation_limit=200、max_new_tokens=128。
- α：log_esd_peak_hill_v1、bins=100、min_tail=50。
- LRA：preDE BEMA由来の共通rank境界、元のα昇順で全体選択。α欠損はLRA対象外。
- 最終行列は目標に合わせた部分削減。分母は元モデルの重複を除いたパラメータ数。dense再構成。
- LoRA配分のαはLRA前の元重み由来。

このJSON一つが全50条件の実行環境を代表するとは限らない。比較時は各runの環境・再利用元を確認する。記録されたGPU/dtypeの組合せはログ上の値であり、動作保証ではない。

## 会話から引き継ぐ実験履歴
- 14：β=[-0.8,-0.5,0,0.5,0.8]、seed=42等の試行。β差・LoRA効果が小さく、小型タスクへ移行した経緯がある。現行コードの既定値として固定しない。
- 15：小型モデルでUNIFORMを先に検証し、その後ALLOCATION。αの一部欠損と中断後の結果保存が論点。
- 16：15と同条件で全体α配分、rank=2,4。同seedの既存uniformを重複実行しない方針。
- 17：LRAとAlpha-rank LoRAの統合。計画削減率は0.0025, 0.005, 0.01, 0.05, 0.1, 0.2、DEあり/なしとβの正・零・負を比較。13圧縮設定・78学習runという過去表示は計画数であって完了数ではない。
- 圧縮率0・DE=False・対象行列0は通常は未圧縮対照を表すが、具体的なログの意味はそのコードで確認する。

## 次の作業の候補
以下は引き継ぎ候補であり、この文書だけを根拠に自動実行しない。
1. リポジトリに追加済みの14（C4版）・15〜17のnotebookコードと外部保存結果（Drive等）を対応づけ、ハッシュ・出自・環境別の実験台帳を作る。
2. 17の保存済み条件と計画条件を照合して未完了一覧を確定する。
3. C4未完了条件の優先順位を、最新の論文/発表方針に照らして決める。
4. ViTの過去結果と修正後コードの差分を整理する。
5. 新たな結果が出たら本文・図表と本ファイルを出典付きで更新する。

## 確認した資料
| 資料識別名 | 確認内容 | 別のCodexでの入手 |
|---|---|---|
| RMT_utils README.md / notebooks/README.md / docs/notebook_execution.md | API、計算規約、ノート一覧、実行制約 | このリポジトリ |
| thesis_20261205/README.md | 章順、保存結果と未完了条件 | 外部の卒論改訂稿。Gitには同梱していない |
| thesis_20261205/REVISION_LOG_20261205.md | 上記件数・比較の観察・残件 | 同上 |
| thesis_20261205/data/revision1205/nb17_common.json | 17の保存設定 | 同上 |
| graduation_slides_revision2_20261207/README.md | 発表日・構成 | 外部の発表資料 |
| 過去の会話要約 | 方針、15/16の経緯、実験計画 | この文書に必要部分を転記。独立検証なし |

外部資料の探索先として会話で示された場所はDriveのTUS/卒論関連、TUS/卒論発表、hashiguchi/codes/prog_own。これらの最新Drive ID・最新版との一致は今回未確認。以前の作業環境の絶対パスを別マシンで有効だと仮定しない。

## 作業記録

### 2026-12-10 引き継ぎパッチ適用とリポジトリ整理
- 目的：`research_handoff_20261210` の引き継ぎパッチ適用、一時ファイルの除去、追加済みnotebook（14 C4版・15〜17）の索引反映
- 対象ファイル・コードcommit：基準 `fcce6a3` からブランチ `codex/research-handoff-20261210` を作成し、[AGENTS.md](../../AGENTS.md)、[README.md](../../README.md)、[docs/research/](.)、[notebooks/README.md](../../notebooks/README.md)、[.gitignore](../../.gitignore) を更新
- 入力と出典：`research_handoff_20261210/research-handoff.patch`、リポジトリ内commit `78bb0a8` / `fcce6a3`
- 条件：ドキュメント・構成整理のみ（研究コード・数値処理・実験出力の変更なし）
- 実施内容：
  - `git am` で引き継ぎ文書一式をルートおよび `docs/research/` に適用し、重複する一時フォルダ `research_handoff_20261210/` を削除
  - `notebooks/alpha_rank_lora/17_alpha_lra_rank_lora_qwen_e2e_old.ipynb`（2026-11-29版）を [notebooks/archive/](../../notebooks/archive/17_alpha_lra_rank_lora_qwen_e2e_old.ipynb) へ移動し、`alpha_rank_lora/` を現行版（14〜17）に整理
  - ルートに残存していた空の未追跡 `peft/` ディレクトリ（pip版 `peft` との名前空間衝突リスク）および追跡済み `.DS_Store` を除去、`.gitignore` に `.venv*/` を追加
  - [experiment_map.md](experiment_map.md) と [notebooks/README.md](../../notebooks/README.md) に 11_2・13・14（C4版）・15〜17 を反映
- 実際に行った検証：全markdown相対リンクの実在確認、全41冊のnotebook JSON/Python構文・認証情報パターン検査、`git diff --check` による空白検査
- 結果・観察：17は2026-12-05再開処理修正版（`17_alpha_lra_rank_lora_qwen_e2e.ipynb`）と2026-11-29旧版の2系統がリポジトリ内に存在することを確認
- 未検証・未完了：GPU実行、外部Drive上の保存結果（CSV/JSON）とリポジトリ内14〜17コードのハッシュ照合
- 再利用元と互換性の判断：該当なし（実験未実行）
- 次の作業：外部保存結果と14〜17コードの照合、実験台帳の作成

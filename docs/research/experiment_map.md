# コードと実験の対応

確認日：2026-12-10（基準main commit：`07dc42e85cd89813f34fe3b213702ed11aac1d0e`、`78bb0a8` / `fcce6a3` の追加分および `codex/research-handoff-20261210` での整理を反映）。

## 共通処理
| ファイル | 役割 |
|---|---|
| [funcs1.py](../../funcs1.py) | ESD、α、DE、BEMA、LRA、MP関連 |
| [bulk_diagnostics.py](../../bulk_diagnostics.py) | bulkKS診断・保存 |
| [evaluater.py](../../evaluater.py) / [data_utils.py](../../data_utils.py) | PPL・データ処理 |
| [prune_utils.py](../../prune_utils.py) | LLM/ViT pruning・[layerwrapper.py](../../layerwrapper.py)（Wanda入力統計） |
| [LoRA.py](../../LoRA.py) / [Prompter.py](../../Prompter.py) | 独立した学習ヘルパー。notebook内学習と設定が異なる |
| [notebook_runtime.py](../../notebook_runtime.py) | notebook共通のパス・環境補助 |
| [tests](../../tests/) / [tools](../../tools/) | 回帰テスト・notebook検査・runner |
| [docs/notebook_execution.md](../notebook_execution.md) | VS Code / Colab実行手順と移行構成 |

## 実験系列
| 番号 | リポジトリ上の入口 | 用途・状態 |
|---|---|---|
| 00 / 01 | [00_environment_check.ipynb](../../notebooks/00_environment_check.ipynb) / [01_llm_experiment.ipynb](../../notebooks/01_llm_experiment.ipynb) | 環境確認 / 共通runner入口 |
| 00〜05（bulk） | [bulk_production](../../notebooks/bulk_production/) / [bulk_ks_diagnostics.ipynb](../../notebooks/bulk_ks_diagnostics.ipynb) | 全行列スペクトルとKS、保存結果の可視化（[合成検証](../../notebooks/validation/bulk_ks_synthetic_validation.ipynb)・[ポスターESD](../../notebooks/analysis/llama_esd_normalized.ipynb)） |
| 06 | [06_low_ks_lra_finetune.ipynb](../../notebooks/06_low_ks_lra_finetune.ipynb) | KS選択LRAとLoRA |
| 07 | [07_de_synthetic_lower_edge.ipynb](../../notebooks/07_de_synthetic_lower_edge.ipynb) | 異分散・下側外れ値の合成実験 |
| 08 | [08_de_lra_controlled_experiments.ipynb](../../notebooks/08_de_lra_controlled_experiments.ipynb) | 削減量を統制したDE/LRA |
| 08_2 | [08_2_de_lra_all_single_bulk_order.ipynb](../../notebooks/08_2_de_lra_all_single_bulk_order.ipynb) | 全行列の単独LRAとbulkKS順序 |
| 09 | [09_de_two_edge_lra.ipynb](../../notebooks/09_de_two_edge_lra.ipynb) | H/LH・同rank対照 |
| 09_2 / 09_3 | [09_2](../../notebooks/09_2_de_two_edge_module_all.ipynb) / [09_3](../../notebooks/09_3_llama_main_analysis.ipynb) | モジュール全層処理 / Llama結果分析 |
| 10 | [10_bulkks_ppl_association.ipynb](../../notebooks/10_bulkks_ppl_association.ipynb) | KS変化とPPLの関連 |
| 11 | [11_de_decile_module_pruning.ipynb](../../notebooks/11_de_decile_module_pruning.ipynb) | 特異値10群削除（Llama分析：[11_1_llama_decile_analysis.ipynb](../../notebooks/experiments/11_1_llama_decile_analysis.ipynb)） |
| 11_1 / 11_2 | [11_1](../../notebooks/11_1_gemma_qk_ppl_settings_grid.ipynb)（[ガイド](../ppl_settings_grid.md)） / [11_2](../../notebooks/11_2_staats_sliding_decile_ppl.ipynb) | 評価設定グリッド / sliding decile |
| 12 | [12_de_decile_finetune_order.ipynb](../../notebooks/12_de_decile_finetune_order.ipynb)（[ガイド](../decile_finetune_order.md)） | 削除・学習の順序 |
| 13 | [13_paper_ppl_2048_bos.ipynb](../../notebooks/13_paper_ppl_2048_bos.ipynb) | 論文用PPLの統一再評価（WikiText-2、2048・各ブロックBOS） |
| 14（C4 PPL） | [14_paper_c4_ppl_2048_bos.ipynb](../../notebooks/14_paper_c4_ppl_2048_bos.ipynb) | C4での論文用PPL再評価（2048・各ブロックBOS）。Alpha-rank LoRAの14とは別系列 |
| 14（LoRA） | [14_alpha_rank_lora.ipynb](../../notebooks/alpha_rank_lora/14_alpha_rank_lora.ipynb) | 初期Alpha-rank LoRA（静的・種類別の線形ランク配分） |
| 15 | [15_alpha_rank_lora_qwen_e2e.ipynb](../../notebooks/alpha_rank_lora/15_alpha_rank_lora_qwen_e2e.ipynb) | Alpha-rank LoRA：Qwen2.5-0.5B × E2E NLG（`78bb0a8`で追加。外部保存結果との照合は未実施） |
| 16 | [16_alpha_rank_lora_global_qwen_e2e.ipynb](../../notebooks/alpha_rank_lora/16_alpha_rank_lora_global_qwen_e2e.ipynb) | Alpha-rank LoRA：全行列配分 / Qwen2.5-0.5B × E2E（`78bb0a8`で追加。外部保存結果との照合は未実施） |
| 17 | [17_alpha_lra_rank_lora_qwen_e2e.ipynb](../../notebooks/alpha_rank_lora/17_alpha_lra_rank_lora_qwen_e2e.ipynb) | α順LRA × DE有無 × Alpha-rank LoRA（2026-12-05再開処理修正版。2026-11-29旧版は[archive/17_alpha_lra_rank_lora_qwen_e2e_old.ipynb](../../notebooks/archive/17_alpha_lra_rank_lora_qwen_e2e_old.ipynb)） |

「コードがある」「保存結果がある」「現在のコードで再現した」は別の状態。
notebooks/README.mdの過去の「本番未実行」と、外部資料の後日の結果が異なる場合は、コード版・実行日・保存先の対応を調べる。

## 外部データ
既存ガイドでは入力はMyDrive/TUS/hashiguchi/data、結果は既存Drive/W&B。RMT_DATA_DIR/RMT_OUTPUT_DIRやnotebookのDATA_ROOT等を実環境で確認する。
Gitにモデル・結果がないことを実験未実施と解釈しない。一方、過去の「完了」発言だけで現在の保存物が揃っているとも判断しない。

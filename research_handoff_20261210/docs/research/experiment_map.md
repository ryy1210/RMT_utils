# コードと実験の対応

確認日：2026-12-10、対象main commit：07dc42e85cd89813f34fe3b213702ed11aac1d0e。

## 共通処理
| ファイル | 役割 |
|---|---|
| [funcs1.py](../../funcs1.py) | ESD、α、DE、BEMA、LRA、MP関連 |
| [bulk_diagnostics.py](../../bulk_diagnostics.py) | bulkKS診断・保存 |
| [evaluater.py](../../evaluater.py) / [data_utils.py](../../data_utils.py) | PPL・データ処理 |
| [prune_utils.py](../../prune_utils.py) | LLM/ViT pruning |
| [LoRA.py](../../LoRA.py) | 独立した学習ヘルパー。notebook内学習と設定が異なる |
| [tests](../../tests/) / [tools](../../tools/) | 回帰テスト・notebook検査・runner |

## 実験系列
| 番号 | リポジトリ上の入口 | 用途・状態 |
|---|---|---|
| 02〜05 | [bulk_production](../../notebooks/bulk_production/) | 全行列スペクトルとKS、保存結果の可視化 |
| 06 | [06_low_ks_lra_finetune.ipynb](../../notebooks/06_low_ks_lra_finetune.ipynb) | KS選択LRAとLoRA |
| 07 | [07_de_synthetic_lower_edge.ipynb](../../notebooks/07_de_synthetic_lower_edge.ipynb) | 異分散・下側外れ値の合成実験 |
| 08 | [08_de_lra_controlled_experiments.ipynb](../../notebooks/08_de_lra_controlled_experiments.ipynb) | 削減量を統制したDE/LRA |
| 08_2 | [08_2_de_lra_all_single_bulk_order.ipynb](../../notebooks/08_2_de_lra_all_single_bulk_order.ipynb) | 全行列の単独LRAとbulkKS順序 |
| 09 | [09_de_two_edge_lra.ipynb](../../notebooks/09_de_two_edge_lra.ipynb) | H/LH・同rank対照 |
| 09_2 / 09_3 | [09_2](../../notebooks/09_2_de_two_edge_module_all.ipynb) / [09_3](../../notebooks/09_3_llama_main_analysis.ipynb) | モジュール全層処理 / Llama結果分析 |
| 10 | [10_bulkks_ppl_association.ipynb](../../notebooks/10_bulkks_ppl_association.ipynb) | KS変化とPPLの関連 |
| 11 | [11_de_decile_module_pruning.ipynb](../../notebooks/11_de_decile_module_pruning.ipynb) | 特異値10群削除 |
| 11_1 / 11_2 | [11_1](../../notebooks/11_1_gemma_qk_ppl_settings_grid.ipynb) / [11_2](../../notebooks/11_2_staats_sliding_decile_ppl.ipynb) | 評価設定グリッド / sliding decile |
| 12 | [12_de_decile_finetune_order.ipynb](../../notebooks/12_de_decile_finetune_order.ipynb) | 削除・学習の順序 |
| 13 | [13_paper_ppl_2048_bos.ipynb](../../notebooks/13_paper_ppl_2048_bos.ipynb) | PPL評価設定の共通化 |
| 14 | [14_alpha_rank_lora.ipynb](../../notebooks/alpha_rank_lora/14_alpha_rank_lora.ipynb) | 初期Alpha-rank LoRA |
| 15〜17 | mainに該当notebookなし | 会話・外部保存資料に存在する系列。コード取得・同定が必要 |

「コードがある」「保存結果がある」「現在のコードで再現した」は別の状態。
notebooks/README.mdの過去の「本番未実行」と、外部資料の後日の結果が異なる場合は、コード版・実行日・保存先の対応を調べる。

## 外部データ
既存ガイドでは入力はMyDrive/TUS/hashiguchi/data、結果は既存Drive/W&B。RMT_DATA_DIR/RMT_OUTPUT_DIRやnotebookのDATA_ROOT等を実環境で確認する。
Gitにモデル・結果がないことを実験未実施と解釈しない。一方、過去の「完了」発言だけで現在の保存物が揃っているとも判断しない。

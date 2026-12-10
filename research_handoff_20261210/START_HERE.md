# 研究引き継ぎ資料（2026-12-10）

AGENTS.mdおよびdocs/research以下の4ファイルを作成済み。README.mdには案内を追加しています。
GitHubへのpushは権限・認証の制約により未完了です。mainは変更されていません。

## 手元のCodexに渡す依頼文
RMT_utilsを開き、このZIPのresearch-handoff.patchを確認してください。
未コミット変更を保護し、新規ブランチcodex/research-handoff-20261210を作り、git amで適用してください。
既に同名ブランチ・同じ変更がある場合は重複適用しないでください。
AGENTS.mdとdocs/research以下を読み、リンクと差分を確認した後、作業ブランチをoriginへpushしてください。
mainへのマージは行わないでください。

## 内容
- AGENTS.md：共通ルールと読む順序
- docs/research/context.md：研究背景、論文・発表方針
- docs/research/status.md：進捗、出典、未完了事項
- docs/research/experiment_map.md：実ファイルとの対応
- docs/research/handoff.md：次回からの更新手順
- research-handoff.patch：上記5ファイルとREADMEへの案内を含むコミット

適用先の基準commitは07dc42e85cd89813f34fe3b213702ed11aac1d0e。
差分の空白エラーと新規文書の相対リンクを検査済み。研究コード変更・GPU実験・元CSV再集計は行っていません。

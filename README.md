# deepeval-lab

[DeepEval](https://github.com/confident-ai/deepeval) の実験用リポジトリ。架空の社内規程 Q&A（ダミーデータ）を題材に、小さな RAG を評価する。
回答の生成も採点も、OpenAI API の `gpt-6-luna` で行う。

## 準備

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

API キーは、環境変数 `OPENAI_API_KEY` があればそれを使う。なければ `../openai-query-app/.env` から `OPENAI_API_KEY` だけを読む。別のファイルを使うときは `OPENAI_ENV_FILE` で指定する。

## 実行

```powershell
.venv\Scripts\python -m lab.run_planted          # 実験1: 指標の検証（約 $0.02）
.venv\Scripts\python -m lab.run_rag              # 実験2: RAG の評価（約 $0.01）
.venv\Scripts\python -m pytest -m "not llm"      # API を呼ばないテスト
.venv\Scripts\python -m pytest -m llm            # pytest から DeepEval を使う例（課金あり）
```

判定理由を含む結果は `out/` に JSON で残る。表の `x` は閾値 0.7 未満（不合格）を表す。

## 構成

| ファイル | 内容 |
|---|---|
| `data/knowledge.json` | 架空の社内規程 8 件 |
| `data/goldens.json` | 質問と正解 8 件（1 件は資料に答えがない質問） |
| `data/planted.json` | わざと壊した回答 |
| `lab/rag.py` | 評価対象の RAG（文字バイグラム検索 + 回答生成） |
| `lab/metrics.py` | 使う指標 6 種 |
| `lab/runner.py` | DeepEval の実行、集計、保存 |

## 結果（2026-12-31）

### 実験1: 指標は壊れた回答を見つけられるか

4 つの質問に 4 種類の回答（正しい、資料と矛盾、的外れ、検索ミス）を用意し、16 ケースを 4 回採点した。

| 指標 | 壊れた回答を検出 | 問題ない回答を合格 |
|---|---|---|
| Answer Relevancy | 11/16 | 32/32 |
| Faithfulness | 15/16 | 44/48 |
| Contextual Relevancy | 16/16 | 12/48 |
| Contextual Recall | 16/16 | 48/48 |
| Contextual Precision | 16/16 | 48/48 |
| Correctness（G-Eval の自作指標） | 48/48 | 16/16 |

- Contextual Relevancy は、検索結果の文のうち質問に関係する割合を測る。1 文書に複数の規則があると、正しい文書でも 0.33 になる。閾値 0.7 はこのデータには高すぎる。
- Answer Relevancy は、話題が近いだけの的外れな回答を見逃すことがある。
- Faithfulness は、「資料に記載がない」という回答への判定が実行ごとに揺れる。

### 実験2: RAG の評価

2 回実行した。Correctness は 8 問とも合格だった（0.70〜1.00）。
資料に答えがない質問（`unknown`）では、正しく「わかりません」と答えても検索系の 3 指標が 0 になる。集計から分けて見る必要がある。

## 注意

- 質問は 4〜8 件のダミーなので、数値は傾向を見る程度にとどめる。
- 採点者も LLM なので、同じ入力でもスコアは変わる。
- テレメトリは `lab/config.py` で無効にしている。Confident AI にも送信しない。
- API の応答が止まることがあるため、1 回の呼び出しを 20 秒で打ち切り、再試行する。

## ライセンス

[MIT License](LICENSE)

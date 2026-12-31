"""評価対象の小さな RAG。検索は文字バイグラムの重なり、回答生成は OpenAI。"""
import re

from lab.config import MODEL, load_data

NOT_FOUND = "資料に記載がないため、わかりません。"
PROMPT = """あなたは社内規程の問い合わせ担当です。
次の資料だけを根拠に、質問に1〜2文の日本語で答えてください。
資料に答えがなければ「{not_found}」とだけ答えてください。

# 資料
{context}

# 質問
{question}"""


def bigrams(text: str) -> set[str]:
    text = re.sub(r"[\s、。？?！!]", "", text)
    return {text[i : i + 2] for i in range(len(text) - 1)}


def retrieve(question: str, top_k: int = 2) -> list[str]:
    q = bigrams(question)
    docs = [d["text"] for d in load_data("knowledge")]
    return sorted(docs, key=lambda d: len(q & bigrams(d)), reverse=True)[:top_k]


def answer(client, question: str, context: list[str]) -> str:
    prompt = PROMPT.format(not_found=NOT_FOUND, context="\n\n".join(context), question=question)
    res = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return res.choices[0].message.content.strip()

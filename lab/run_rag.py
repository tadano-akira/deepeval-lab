"""実験2: RAG に実際に回答させ、その結果を採点する。"""
from concurrent.futures import ThreadPoolExecutor

from lab.config import load_api_key, load_data
from lab.rag import answer, retrieve
from lab.runner import print_table, run

from deepeval.test_case import LLMTestCase
from openai import OpenAI


def build_case(client: OpenAI, g: dict) -> LLMTestCase:
    context = retrieve(g["input"])
    return LLMTestCase(
        name=g["id"], input=g["input"], expected_output=g["expected_output"],
        actual_output=answer(client, g["input"], context), retrieval_context=context,
    )


def main() -> None:
    load_api_key()
    client = OpenAI()
    with ThreadPoolExecutor(8) as pool:
        cases = list(pool.map(lambda g: build_case(client, g), load_data("goldens")))
    rows = run("rag", cases)
    for r in rows:
        print(f"- {r['name']}: {r['actual_output']}")
    print()
    print_table(rows)


if __name__ == "__main__":
    main()

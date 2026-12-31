"""実験1: わざと壊した回答を、各指標が狙いどおり検出できるか。"""
from lab.config import load_data
from lab.metrics import NAMES
from lab.rag import NOT_FOUND
from lab.runner import print_table, run

from deepeval.test_case import LLMTestCase

RETRIEVAL = {"Contextual Relevancy", "Contextual Recall", "Contextual Precision"}
# 壊し方 → 不合格になるべき指標。ここにない指標は合格になるべき
SHOULD_FAIL = {
    "good": set(),
    "contradiction": {"Faithfulness", "Correctness"},
    "off_topic": {"Answer Relevancy", "Correctness"},
    "wrong_context": RETRIEVAL | {"Correctness"},
}
# 正解を決められない組は集計しない（「わかりません」を質問への答えと見るかは曖昧）
UNDECIDED = {("wrong_context", "Answer Relevancy")}


def build_cases() -> list[LLMTestCase]:
    docs = {d["id"]: d["text"] for d in load_data("knowledge")}
    goldens = {g["id"]: g for g in load_data("goldens")}
    cases = []
    for p in load_data("planted"):
        g = goldens[p["golden"]]
        for variant in SHOULD_FAIL:
            wrong = variant == "wrong_context"
            cases.append(LLMTestCase(
                name=f"{g['id']}/{variant}",
                input=g["input"],
                expected_output=g["expected_output"],
                actual_output=NOT_FOUND if wrong else p[variant],
                retrieval_context=[docs[p["wrong_source"] if wrong else g["source"]]],
            ))
    return cases


def main() -> None:
    rows = run("planted", build_cases())
    print_table(rows)
    print("\n| 指標 | 壊れた回答を検出 | 問題ない回答を合格 | 外れたケース |\n|---|---|---|---|")
    for name in NAMES:
        hit = {True: [0, 0], False: [0, 0]}
        misses = []
        for r in rows:
            variant = r["name"].split("/")[1]
            m = r["metrics"].get(name)
            if (variant, name) in UNDECIDED or m is None or m["error"]:
                continue
            bad = name in SHOULD_FAIL[variant]
            hit[bad][1] += 1
            if m["success"] != bad:
                hit[bad][0] += 1
            else:
                misses.append(r["name"])
        print(f"| {name} | {hit[True][0]}/{hit[True][1]} | {hit[False][0]}/{hit[False][1]} | {', '.join(misses) or '-'} |")


if __name__ == "__main__":
    main()

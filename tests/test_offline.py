"""API を呼ばないテスト。"""
from lab.config import load_data
from lab.rag import retrieve
from lab.run_planted import SHOULD_FAIL, build_cases


def test_retrieve_puts_source_first():
    docs = {d["id"]: d["text"] for d in load_data("knowledge")}
    for g in load_data("goldens"):
        if g["source"]:
            assert retrieve(g["input"])[0] == docs[g["source"]], g["id"]


def test_planted_cases_are_complete():
    cases = build_cases()
    assert len(cases) == len(load_data("planted")) * len(SHOULD_FAIL)
    assert len({c.name for c in cases}) == len(cases)

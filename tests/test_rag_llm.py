"""pytest から DeepEval を使う例（CI 向けの書き方）。OpenAI API を呼ぶ。"""
import pytest

from lab.config import MODEL, THRESHOLD, load_api_key, load_data
from lab.run_rag import build_case

from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from openai import OpenAI

GOLDENS = [g for g in load_data("goldens") if g["source"]][:3]


@pytest.mark.llm
@pytest.mark.parametrize("golden", GOLDENS, ids=lambda g: g["id"])
def test_rag(golden):
    load_api_key()
    common = dict(model=MODEL, threshold=THRESHOLD, eval_mode="llm")
    assert_test(build_case(OpenAI(), golden),
                [AnswerRelevancyMetric(**common), FaithfulnessMetric(**common)])

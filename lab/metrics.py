from lab.config import MODEL, THRESHOLD

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.test_case import SingleTurnParams

# 表示名 → 何を見る指標か
NAMES = {
    "Answer Relevancy": "回答が質問に答えているか",
    "Faithfulness": "回答が検索結果と矛盾しないか",
    "Contextual Relevancy": "検索結果が質問に関係するか",
    "Contextual Recall": "正解に必要な情報が検索結果にあるか",
    "Contextual Precision": "関係する文書が上位にあるか",
    "Correctness": "回答が正解と一致するか（G-Eval の自作指標）",
}


def build() -> list:
    # eval_mode="llm": 判定もすべて MODEL で行う（他社の判定モデルを使わない）
    common = dict(model=MODEL, threshold=THRESHOLD, eval_mode="llm")
    return [
        AnswerRelevancyMetric(**common),
        FaithfulnessMetric(**common),
        ContextualRelevancyMetric(**common),
        ContextualRecallMetric(**common),
        ContextualPrecisionMetric(**common),
        GEval(
            name="Correctness",
            evaluation_steps=[
                "actual output が expected output と同じ結論・数値・条件を伝えているか確認する。",
                "数値や手段が expected output と食い違う場合は、大きく減点する。",
                "質問への答えが含まれていない場合は、大きく減点する。",
                "言い回しの違いや、矛盾しない補足は減点しない。",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=MODEL,
            threshold=THRESHOLD,
            _include_g_eval_suffix=False,
        ),
    ]

"""DeepEval の実行と、結果の整形・保存。"""
import json
import time
from datetime import datetime

from lab.config import MODEL, ROOT, THRESHOLD, load_api_key
from lab.metrics import NAMES, build

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig


def run(label: str, test_cases: list) -> list[dict]:
    load_api_key()
    start = time.time()
    result = evaluate(
        test_cases=test_cases,
        metrics=build(),
        async_config=AsyncConfig(max_concurrent=20),
        display_config=DisplayConfig(
            show_indicator=False, print_results=False, inspect_after_run=False
        ),
        cache_config=CacheConfig(write_cache=False),
        # 1件の失敗で全体を止めない。失敗は error として必ず表に出す
        error_config=ErrorConfig(ignore_errors=True),
    )
    rows = []
    for t in result.test_results:
        rows.append({
            "name": t.name, "input": t.input, "actual_output": t.actual_output,
            "expected_output": t.expected_output, "retrieval_context": t.retrieval_context,
            "metrics": {
                m.name: {"score": m.score, "success": m.success, "reason": m.reason,
                         "error": m.error, "cost": m.evaluation_cost}
                for m in t.metrics_data
            },
        })
    rows.sort(key=lambda r: [c.name for c in test_cases].index(r["name"]))
    metrics = [m for r in rows for m in r["metrics"].values()]
    summary = {
        "label": label, "model": MODEL, "threshold": THRESHOLD,
        "seconds": round(time.time() - start, 1),
        "cost_usd": round(sum(m["cost"] or 0 for m in metrics), 5),
        "errors": sum(1 for m in metrics if m["error"]),
    }
    out = ROOT / "out" / f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n{summary}\n保存先: {out}\n")
    return rows


def cell(m: dict | None) -> str:
    if m is None or m["error"] or m["score"] is None:
        return "ERR"
    return f"{m['score']:.2f}{'' if m['success'] else ' x'}"


def print_table(rows: list[dict]) -> None:
    """x は閾値未満（不合格）。"""
    print("| ケース | " + " | ".join(NAMES) + " |")
    print("|---" * (len(NAMES) + 1) + "|")
    for r in rows:
        print(f"| {r['name']} | " + " | ".join(cell(r["metrics"].get(n)) for n in NAMES) + " |")

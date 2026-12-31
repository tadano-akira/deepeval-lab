"""設定。deepeval を import する前に、このモジュールを読み込むこと。"""
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
MODEL = os.environ.get("MODEL") or "gpt-6-luna"
THRESHOLD = 0.7

# 評価データを外部に送らず、結果もローカルだけに残す
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
os.environ["DEEPEVAL_NO_INSPECT_PROMPT"] = "1"
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
# 通常は1回5秒以内。応答が止まった呼び出しを早めに打ち切って再試行する
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "20")
os.environ.pop("CONFIDENT_API_KEY", None)

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def load_api_key() -> None:
    """環境変数になければ、openai-query-app の .env からキーだけを読む（複製しない）。"""
    if os.environ.get("OPENAI_API_KEY"):
        return
    path = Path(os.environ.get("OPENAI_ENV_FILE") or ROOT.parent / "openai-query-app" / ".env")
    key = dotenv_values(path).get("OPENAI_API_KEY") if path.exists() else None
    if not key:
        raise SystemExit(f"OPENAI_API_KEY が見つかりません: {path}")
    os.environ["OPENAI_API_KEY"] = key


def load_data(name: str) -> list[dict]:
    return json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))

"""
config.py - single source of model names, pricing, and paths.

Offline analysis and unit tests import this module without needing an API key.
Live-run scripts call require_anthropic_api_key() before making paid calls.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")


def require_anthropic_api_key() -> str:
    """Return ANTHROPIC_API_KEY or fail clearly when a live API script needs it."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to .env only if you intend to run paid live API calls. "
            "Offline analysis (scripts/analyze_break_even.py) and tests do not need an API key."
        )
    return key

# Fixed backbone across every condition. This is the entire point of "same protocol":
# Full-Context, Flat RAG, Mem0, and the accuracy judge all use this same model.
MODEL = "claude-sonnet-5"
JUDGE_MODEL = "claude-sonnet-5"

# Claude 5 models have adaptive thinking on by default, and thinking tokens draw from
# the same max_tokens ceiling as the visible answer. For short factual QA we don't want
# that, both for predictable truncation-free answers and for keeping cost comparable
# across systems, so every generation call in this harness disables it explicitly.
THINKING_CONFIG = {"type": "disabled"}

# Local embedding model, shared between the Flat RAG baseline and Mem0's embedder,
# so any cost/quality difference comes from the memory logic, not the embeddings.
EMBED_MODEL = "multi-qa-MiniLM-L6-cos-v1"

# USD per million tokens, Claude Sonnet 5, checked Sept 2026. Re-verify before trusting
# this if it's been a while, prices move.
PRICE_PER_MTOK = {
    "input": 2.00,
    "output": 10.00,
    "cache_write": 2.50,
    "cache_read": 0.20,
}

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

LOCOMO_PATH = DATA_DIR / "locomo_raw" / "data" / "locomo10.json"
LONGMEMEVAL_PATH = DATA_DIR / "longmemeval" / "longmemeval_s_cleaned.json"

COST_LOG_PATH = RESULTS_DIR / "cost_log.jsonl"

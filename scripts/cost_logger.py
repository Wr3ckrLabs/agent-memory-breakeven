"""
cost_logger.py - append-only event log for every model call in the harness.

Every system (full_context, flat_rag, mem0) and the accuracy judge write through
log_call() so cost, tokens, and latency sit on the same footing, the whole point
of the "same-protocol" comparison the dissertation's break-even analysis depends on.
"""
import json
import time
from datetime import datetime, timezone

from config import COST_LOG_PATH, PRICE_PER_MTOK


def _usage_to_dict(usage) -> dict:
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return {
        "input_tokens": getattr(usage, "input_tokens", 0),
        "output_tokens": getattr(usage, "output_tokens", 0),
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
    }


def _cost_usd(usage: dict) -> float:
    return (
        usage.get("input_tokens", 0) * PRICE_PER_MTOK["input"]
        + usage.get("output_tokens", 0) * PRICE_PER_MTOK["output"]
        + usage.get("cache_creation_input_tokens", 0) * PRICE_PER_MTOK["cache_write"]
        + usage.get("cache_read_input_tokens", 0) * PRICE_PER_MTOK["cache_read"]
    ) / 1_000_000


def log_call(system, dataset, phase, model, usage, latency_ms, **extra):
    """
    system:  "full_context" | "flat_rag" | "mem0"
    dataset: "locomo" | "longmemeval_s"
    phase:   "construction" | "retrieval" | "generation" | "judge"
    usage:   the .usage object/dict from the Anthropic API response
    """
    u = _usage_to_dict(usage)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "system": system,
        "dataset": dataset,
        "phase": phase,
        "model": model,
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "cache_creation_tokens": u.get("cache_creation_input_tokens", 0),
        "cache_read_tokens": u.get("cache_read_input_tokens", 0),
        "cost_usd": round(_cost_usd(u), 6),
        "latency_ms": round(latency_ms, 1),
        **extra,
    }
    with open(COST_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


class Timer:
    """with Timer() as t: ... then log_call(..., latency_ms=t.ms)"""
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.ms = (time.perf_counter() - self._start) * 1000

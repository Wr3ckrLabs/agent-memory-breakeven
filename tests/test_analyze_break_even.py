import importlib
from collections import Counter

import pytest

import analyze_break_even as abe
import config


def test_config_imports_offline_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    reloaded = importlib.reload(config)
    assert reloaded.RESULTS_DIR.exists()
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        reloaded.require_anthropic_api_key()


def test_break_even_math():
    # Build cost $1.00, flat $0.05/q, structured $0.01/q -> saves $0.04/q (80%), N_q* = 25
    r, n_q_star = abe.break_even(c_B=1.00, c_F=0.05, c_S=0.01)
    assert abs(r - 0.80) < 1e-9
    assert abs(n_q_star - 25.0) < 1e-9

    # Zero build cost -> break-even at 0
    r, n_q_star = abe.break_even(c_B=0.0, c_F=0.05, c_S=0.01)
    assert abs(n_q_star - 0.0) < 1e-9

    # Structured more expensive than flat -> no finite break-even
    r, n_q_star = abe.break_even(c_B=1.00, c_F=0.05, c_S=0.06)
    assert r < 0
    assert n_q_star is None

    # Zero baseline -> undefined
    assert abe.break_even(c_B=1.00, c_F=0.0, c_S=0.01) == (None, None)


def test_per_store_reconciliation_ignores_retries_and_unshared_stores():
    """Regression test for two bugs:
    1) Retries on a later store must not clip valid calls from an earlier store.
    2) Unshared stores (e.g. extra LongMemEval-S stores Mem0 never ran on) must be excluded.
    """
    cost_rows = [
        # Shared store A: 1 failed/old attempt ($0.99), then 1 valid attempt ($0.10)
        {"system": "full_context", "dataset": "longmemeval_s", "phase": "generation",
         "store_id": "A", "timestamp": "2026-01-01T00:00:01Z", "cost_usd": 0.99},
        {"system": "full_context", "dataset": "longmemeval_s", "phase": "generation",
         "store_id": "A", "timestamp": "2026-01-01T00:00:02Z", "cost_usd": 0.10},
        # Shared store B: 1 valid attempt ($0.20)
        {"system": "full_context", "dataset": "longmemeval_s", "phase": "generation",
         "store_id": "B", "timestamp": "2026-01-01T00:00:03Z", "cost_usd": 0.20},
        # Unshared store C: 3 late retries ($9.99) that would have evicted A under a global slice
        {"system": "full_context", "dataset": "longmemeval_s", "phase": "generation",
         "store_id": "C", "timestamp": "2026-01-01T00:00:04Z", "cost_usd": 9.99},
        {"system": "full_context", "dataset": "longmemeval_s", "phase": "generation",
         "store_id": "C", "timestamp": "2026-01-01T00:00:05Z", "cost_usd": 9.99},
    ]
    avg = abe.avg_generation_cost(
        cost_rows,
        system="full_context",
        dataset="longmemeval_s",
        store_ids=["A", "B"],
        counts_by_store=Counter({"A": 1, "B": 1, "C": 1}),
    )
    assert abs(avg - 0.15) < 1e-9


def test_real_results_shared_stores_and_offline_analysis():
    """Smoke test against committed results/ files with zero API calls."""
    cost_rows = abe.load_jsonl(abe.RESULTS_DIR / "cost_log.jsonl")
    judgments = abe.load_jsonl(abe.RESULTS_DIR / "judgments.jsonl")

    locomo_stores = abe.shared_store_ids("locomo")
    lme_stores = abe.shared_store_ids("longmemeval_s")
    assert len(locomo_stores) == 3
    assert len(lme_stores) == 5

    # Every judged store in LongMemEval-S must match the shared 5 stores exactly
    judged_lme = sorted({j["store_id"] for j in judgments if j["dataset"] == "longmemeval_s"})
    assert judged_lme == lme_stores

    # Verify break-even verdicts hold on real reconciled data
    c_F_locomo = abe.avg_generation_cost(cost_rows, "full_context", "locomo", store_ids=locomo_stores)
    c_S_locomo = abe.avg_generation_cost(cost_rows, "mem0", "locomo", store_ids=locomo_stores)
    c_B_locomo = abe.per_store_construction_cost(cost_rows, "mem0", "locomo", store_ids=locomo_stores)
    _, n_locomo = abe.break_even(c_B_locomo, c_F_locomo, c_S_locomo)
    assert n_locomo is not None and n_locomo < abe.LOCOMO_AVG_REAL_REUSE

    c_F_lme = abe.avg_generation_cost(cost_rows, "full_context", "longmemeval_s", store_ids=lme_stores)
    c_S_lme = abe.avg_generation_cost(cost_rows, "mem0", "longmemeval_s", store_ids=lme_stores)
    c_B_lme = abe.per_store_construction_cost(cost_rows, "mem0", "longmemeval_s", store_ids=lme_stores)
    _, n_lme = abe.break_even(c_B_lme, c_F_lme, c_S_lme)
    assert n_lme is not None and n_lme > abe.LONGMEMEVAL_REAL_QUESTIONS


def test_flat_rag_comparator_and_token_breakeven():
    """Verify Flat RAG comparator and token-based break-even on real logged data."""
    cost_rows = abe.load_jsonl(abe.RESULTS_DIR / "cost_log.jsonl")

    for dataset, expected_n_stores in [("locomo", 3), ("longmemeval_s", 5)]:
        stores = abe.shared_store_ids(dataset)
        assert len(stores) == expected_n_stores

        c_B_usd = abe.per_store_construction_cost(cost_rows, "mem0", dataset, store_ids=stores)
        c_B_tok = abe.per_store_construction_tokens(cost_rows, "mem0", dataset, store_ids=stores)
        c_fc_usd = abe.avg_generation_cost(cost_rows, "full_context", dataset, store_ids=stores)
        c_rag_usd = abe.avg_generation_cost(cost_rows, "flat_rag", dataset, store_ids=stores)
        c_m0_usd = abe.avg_generation_cost(cost_rows, "mem0", dataset, store_ids=stores)

        c_fc_tok = abe.avg_generation_tokens(cost_rows, "full_context", dataset, store_ids=stores)
        c_rag_tok = abe.avg_generation_tokens(cost_rows, "flat_rag", dataset, store_ids=stores)
        c_m0_tok = abe.avg_generation_tokens(cost_rows, "mem0", dataset, store_ids=stores)

        _, n_vs_fc_usd = abe.break_even(c_B_usd, c_fc_usd, c_m0_usd)
        _, n_vs_rag_usd = abe.break_even(c_B_usd, c_rag_usd, c_m0_usd)
        _, n_vs_fc_tok = abe.break_even(c_B_tok, c_fc_tok, c_m0_tok)
        _, n_vs_rag_tok = abe.break_even(c_B_tok, c_rag_tok, c_m0_tok)

        # Flat RAG is cheaper per query than Full-Context, so Mem0 needs MORE questions to beat Flat RAG
        assert n_vs_rag_usd > n_vs_fc_usd > 0
        assert n_vs_rag_tok > n_vs_fc_tok > 0


def test_cross_family_blind_judge_agreement():
    """Verify high inter-rater agreement between Claude Sonnet 5 and blind Gemini Neon audit."""
    claude_j = abe.load_jsonl(abe.RESULTS_DIR / "judgments.jsonl")
    gemini_j = abe.load_jsonl(abe.GEMINI_JUDGMENTS_PATH)
    agree, total, pct, kappa = abe.judge_agreement(claude_j, gemini_j)
    assert total == 195
    assert pct > 90.0
    assert kappa > 0.80



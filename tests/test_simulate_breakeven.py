import pytest

import analyze_break_even as abe
import simulate_breakeven as sim


def test_cached_query_cost_drops_with_higher_cache_hit():
    c0 = sim.cached_query_cost_usd(100_000, 100, cache_hit_rate=0.0)
    c50 = sim.cached_query_cost_usd(100_000, 100, cache_hit_rate=0.50)
    c95 = sim.cached_query_cost_usd(100_000, 100, cache_hit_rate=0.95)
    assert c0 > c50 > c95 > 0


def test_cached_query_cost_validates_bounds():
    with pytest.raises(ValueError):
        sim.cached_query_cost_usd(1000, 10, cache_hit_rate=1.5)
    with pytest.raises(ValueError):
        sim.cached_query_cost_usd(1000, 10, cache_hit_rate=-0.1)


def test_prefix_caching_increases_mem0_breakeven_on_real_logs():
    cost_rows = abe.load_jsonl(abe.RESULTS_DIR / "cost_log.jsonl")

    for dataset in ("locomo", "longmemeval_s"):
        rows = sim.simulate_dataset(cost_rows, dataset, cache_rates=(0.0, 0.50, 0.90, 0.97))
        nqs = [r["break_even_nq"] for r in rows]
        # Higher prefix cache hit rate -> cheaper Full-Context -> harder for Mem0 to break even
        assert nqs[0] < nqs[1] < nqs[2] < nqs[3]


def test_recommend_strategy_flips_with_reuse_and_caching():
    cost_rows = abe.load_jsonl(abe.RESULTS_DIR / "cost_log.jsonl")

    # 1 question on LongMemEval-S: Mem0 build cost ($2.48) loses badly
    winner_1q, totals_1q = sim.recommend_strategy(cost_rows, "longmemeval_s", questions=1, cache_hit_rate=0.0)
    assert winner_1q != "mem0"
    assert totals_1q["mem0"] > totals_1q["full_context_cached"]

    # 129 questions on LoCoMo with 0% cache: Mem0 beats uncached Full-Context
    _, totals_uncached = sim.recommend_strategy(cost_rows, "locomo", questions=129, cache_hit_rate=0.0)
    assert totals_uncached["mem0"] < totals_uncached["full_context_cached"]

    # 129 questions on LoCoMo with 97% prefix cache: cached Full-Context beats Mem0!
    _, totals_cached = sim.recommend_strategy(cost_rows, "locomo", questions=129, cache_hit_rate=0.97)
    assert totals_cached["full_context_cached"] < totals_cached["mem0"]


def test_multi_provider_pricing_presets():
    """All provider presets run cleanly and show monotonic break-even increase with caching."""
    cost_rows = abe.load_jsonl(abe.RESULTS_DIR / "cost_log.jsonl")
    for provider in ("anthropic", "google", "openai_gpt4o", "openai_modern"):
        rows = sim.simulate_dataset(cost_rows, "locomo", cache_rates=(0.0, 0.50, 0.95), provider=provider)
        nqs = [r["break_even_nq"] for r in rows]
        assert all(n is not None and n > 0 for n in nqs)
        assert nqs[0] < nqs[1] < nqs[2]

    # At 95% cache hit, providers with 90%-95% cache discounts flip LoCoMo (129 Qs) to Full-Context
    for provider in ("anthropic", "google", "openai_modern"):
        winner, totals = sim.recommend_strategy(cost_rows, "locomo", questions=129, cache_hit_rate=0.95, provider=provider)
        assert totals["full_context_cached"] < totals["mem0"]
        assert winner == "full_context_cached"


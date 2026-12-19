"""
simulate_breakeven.py - offline 2026 Prefix Cache & workload simulator ($0 API cost).

Uses the real measured token counts from results/cost_log.jsonl to answer:
  1. How does Prefix Caching (0% -> 50% -> 90% -> 97% cache hit rate) change
     Full-Context's per-query cost and Mem0's break-even point N_q*?
  2. For a custom workload (--questions N --cache-hit H), which strategy is
     cheapest: Full-Context (cached), Flat RAG, or Mem0?

Runs 100% offline with zero API keys.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_break_even import (
    LOCOMO_AVG_REAL_REUSE,
    LONGMEMEVAL_REAL_QUESTIONS,
    answer_counts_by_store,
    avg_generation_cost,
    break_even,
    load_jsonl,
    per_store_construction_cost,
    shared_store_ids,
)
from config import PRICE_PER_MTOK, RESULTS_DIR

DEFAULT_CACHE_RATES = (0.0, 0.50, 0.90, 0.95, 0.97)


def reconciled_avg_io_tokens(cost_rows, system, dataset, store_ids):
    """Per-store reconciled average (input_tokens, output_tokens) for generation calls."""
    counts = answer_counts_by_store(system, dataset)
    matched = []
    for store_id in sorted(store_ids):
        n = counts.get(store_id, 0)
        if not n:
            continue
        subset = [
            r for r in cost_rows
            if r["system"] == system
            and r["dataset"] == dataset
            and r["phase"] == "generation"
            and r["store_id"] == store_id
        ]
        subset.sort(key=lambda r: r["timestamp"])
        matched.extend(subset[-n:])
    if not matched:
        return 0.0, 0.0
    avg_in = sum(r.get("input_tokens", 0) for r in matched) / len(matched)
    avg_out = sum(r.get("output_tokens", 0) for r in matched) / len(matched)
    return avg_in, avg_out


def cached_query_cost_usd(input_tokens, output_tokens, cache_hit_rate, pricing=None):
    """Per-query cost (USD) when `cache_hit_rate` of input tokens hit prefix cache."""
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError("cache_hit_rate must be between 0.0 and 1.0")
    p = pricing or PRICE_PER_MTOK
    cached_in = input_tokens * cache_hit_rate
    uncached_in = input_tokens * (1.0 - cache_hit_rate)
    return (
        uncached_in * p["input"]
        + cached_in * p["cache_read"]
        + output_tokens * p["output"]
    ) / 1_000_000


def simulate_dataset(cost_rows, dataset, cache_rates=DEFAULT_CACHE_RATES, pricing=None):
    """Sweep prefix cache hit rates for Full-Context and compute Mem0 break-even N_q*."""
    stores = shared_store_ids(dataset)
    fc_in, fc_out = reconciled_avg_io_tokens(cost_rows, "full_context", dataset, stores)
    c_B_mem0 = per_store_construction_cost(cost_rows, "mem0", dataset, store_ids=stores)
    c_S_mem0 = avg_generation_cost(cost_rows, "mem0", dataset, store_ids=stores)
    c_S_rag = avg_generation_cost(cost_rows, "flat_rag", dataset, store_ids=stores)

    rows = []
    for h in cache_rates:
        c_F_cached = cached_query_cost_usd(fc_in, fc_out, h, pricing=pricing)
        r, n_q_star = break_even(c_B_mem0, c_F_cached, c_S_mem0)
        rows.append({
            "cache_hit_rate": h,
            "full_context_cost": c_F_cached,
            "flat_rag_cost": c_S_rag,
            "mem0_query_cost": c_S_mem0,
            "mem0_build_cost": c_B_mem0,
            "reduction_r": r,
            "break_even_nq": n_q_star,
        })
    return rows


def recommend_strategy(cost_rows, dataset, questions, cache_hit_rate, pricing=None):
    """Compare total spend over `questions` queries on one store for all 3 strategies."""
    if questions <= 0:
        raise ValueError("questions must be positive")
    p = pricing or PRICE_PER_MTOK
    stores = shared_store_ids(dataset)
    fc_in, fc_out = reconciled_avg_io_tokens(cost_rows, "full_context", dataset, stores)
    c_B_mem0 = per_store_construction_cost(cost_rows, "mem0", dataset, store_ids=stores)
    c_S_mem0 = avg_generation_cost(cost_rows, "mem0", dataset, store_ids=stores)
    c_S_rag = avg_generation_cost(cost_rows, "flat_rag", dataset, store_ids=stores)

    # Turn 1 writes the prefix cache (if caching is enabled); turns 2..N hit cache at `cache_hit_rate`
    if cache_hit_rate > 0 and questions > 1:
        turn1_fc = (fc_in * p["cache_write"] + fc_out * p["output"]) / 1_000_000
        rest_fc = (questions - 1) * cached_query_cost_usd(fc_in, fc_out, cache_hit_rate, pricing=p)
        total_fc = turn1_fc + rest_fc
    else:
        total_fc = questions * cached_query_cost_usd(fc_in, fc_out, 0.0, pricing=p)

    totals = {
        "full_context_cached": total_fc,
        "flat_rag": questions * c_S_rag,
        "mem0": c_B_mem0 + questions * c_S_mem0,
    }
    winner = min(totals, key=totals.get)
    return winner, totals


def print_sweep(cost_rows, cache_rates=DEFAULT_CACHE_RATES):
    print("=" * 76)
    print("2026 PREFIX CACHE SENSITIVITY (replayed on real logged token counts, $0 API)")
    print("=" * 76)
    for dataset, real_reuse in [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]:
        print(f"\n--- {dataset} (real reuse = {real_reuse:.0f} Qs/store) ---")
        print(f"  {'Cache Hit':>9s} | {'Full-Ctx $/q':>12s} | {'Mem0 $/q':>9s} | {'Mem0 N_q*':>12s} | Verdict")
        print("  " + "-" * 66)
        for row in simulate_dataset(cost_rows, dataset, cache_rates):
            h_pct = f"{row['cache_hit_rate'] * 100:5.0f}%"
            nq = row["break_even_nq"]
            if nq is None:
                nq_str = "no break-even"
                verdict = "Mem0 NEVER pays off"
            else:
                nq_str = f"{nq:8.1f} Qs"
                verdict = "RECOVERED" if real_reuse >= nq else "NOT recovered"
            print(
                f"  {h_pct:>9s} | ${row['full_context_cost']:11.5f} | "
                f"${row['mem0_query_cost']:8.5f} | {nq_str:>12s} | {verdict}"
            )
    print("\n" + "=" * 76)


def plot_cache_sensitivity(cost_rows, cache_rates=DEFAULT_CACHE_RATES):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    datasets = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, datasets):
        rows = simulate_dataset(cost_rows, dataset, cache_rates)
        labels = [f"{int(r['cache_hit_rate'] * 100)}%" for r in rows]
        values = [r["break_even_nq"] if r["break_even_nq"] is not None else 0 for r in rows]
        colors = ["tab:green" if (r["break_even_nq"] is not None and real_reuse >= r["break_even_nq"]) else "tab:red" for r in rows]

        bars = ax.bar(labels, values, color=colors)
        for bar, r in zip(bars, rows):
            txt = f"{r['break_even_nq']:.0f}" if r["break_even_nq"] is not None else "∞"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, txt, ha="center", va="bottom", fontsize=9)

        ax.axhline(real_reuse, color="black", linestyle="--", label=f"real reuse ({real_reuse:.0f} Qs)")
        ax.set_xlabel("Full-Context Prefix Cache hit rate")
        ax.set_ylabel("Mem0 break-even N_q* (questions per store)")
        ax.set_title(dataset)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("How 2026 Prefix Caching shifts Mem0's break-even point")
    fig.tight_layout()
    out_path = RESULTS_DIR / "prefix_cache_sensitivity.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Offline Prefix Cache & memory break-even simulator ($0 API cost).")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval_s"], default="locomo",
                        help="Dataset token profile to use for --questions what-if mode.")
    parser.add_argument("--questions", type=int, default=None,
                        help="Run a custom what-if comparison for N questions per store.")
    parser.add_argument("--cache-hit", type=float, default=0.90,
                        help="Prefix cache hit rate between 0.0 and 1.0 (default: 0.90).")
    parser.add_argument("--no-plot", action="store_true", help="Skip regenerating the PNG chart.")
    args = parser.parse_args()

    cost_rows = load_jsonl(RESULTS_DIR / "cost_log.jsonl")
    print_sweep(cost_rows)
    if not args.no_plot:
        plot_cache_sensitivity(cost_rows)

    if args.questions is not None:
        winner, totals = recommend_strategy(cost_rows, args.dataset, args.questions, args.cache_hit)
        print(f"\nWhat-if ({args.dataset} profile, {args.questions} Qs/store, {args.cache_hit*100:.0f}% prefix cache):")
        for name, total in sorted(totals.items(), key=lambda kv: kv[1]):
            tag = "  <-- CHEAPEST" if name == winner else ""
            print(f"  {name:20s}: ${total:.4f}{tag}")


if __name__ == "__main__":
    main()

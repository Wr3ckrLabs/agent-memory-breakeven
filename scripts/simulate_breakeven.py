"""
simulate_breakeven.py - offline Prefix Cache & multi-provider workload simulator ($0 API).

Replays the real reconciled input/output token counts from results/cost_log.jsonl
across published API pricing tiers for Anthropic, Google Gemini, and OpenAI:
  1. How Prefix Caching (0% -> 50% -> 90% -> 95% -> 97% hit rate) shifts
     Full-Context per-query cost and Mem0's break-even point N_q*.
  2. For a custom workload (--provider P --questions N --cache-hit H), which
     strategy is cheapest: Full-Context (cached), Flat RAG, or Mem0.

Runs 100% offline with zero API keys.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_break_even import (
    LOCOMO_AVG_REAL_REUSE,
    LONGMEMEVAL_REAL_QUESTIONS,
    MEM0_CONSTRUCTION_LOG,
    answer_counts_by_store,
    break_even,
    load_jsonl,
    shared_store_ids,
)
from config import PRICE_PER_MTOK, RESULTS_DIR

DEFAULT_CACHE_RATES = (0.0, 0.50, 0.90, 0.95, 0.97)

# Published per-million-token pricing (USD) and prefix-cache terms across providers.
PROVIDER_PRICING = {
    "anthropic": {
        "label": "Anthropic Claude Sonnet 5 (90% cache off, 1.25x 5-min write)",
        "input": PRICE_PER_MTOK["input"],          # $2.00
        "output": PRICE_PER_MTOK["output"],        # $10.00
        "cache_write": PRICE_PER_MTOK["cache_write"],  # $2.50
        "cache_read": PRICE_PER_MTOK["cache_read"],    # $0.20 (90% off)
    },
    "google": {
        "label": "Google Gemini 4 Neon (95% implicit cache off, no write fee)",
        "input": 3.00,
        "output": 15.00,
        "cache_write": 3.00,   # implicit caching: no write surcharge
        "cache_read": 0.15,    # 95% off ($0.15 / MTok)
    },
    "openai_gpt4o": {
        "label": "OpenAI GPT-4o (50% automatic cache off, no write fee)",
        "input": 2.50,
        "output": 10.00,
        "cache_write": 2.50,   # automatic caching: no write surcharge
        "cache_read": 1.25,    # 50% off ($1.25 / MTok)
    },
    "openai_modern": {
        "label": "OpenAI 95%-discount tier (illustrative, 1.25x 30-min write)",
        "input": 2.00,
        "output": 10.00,
        "cache_write": 2.50,   # 1.25x 30-min TTL write
        "cache_read": 0.10,    # 95% off ($0.10 / MTok)
    },
}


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


def reconciled_mem0_construction_io_tokens(cost_rows, dataset, store_ids):
    """Per-store reconciled average (input_tokens, output_tokens) for Mem0 construction."""
    log_rows = load_jsonl(MEM0_CONSTRUCTION_LOG)
    from collections import Counter
    session_counts = Counter(
        r["store_id"] for r in log_rows
        if r["dataset"] == dataset and r["store_id"] in store_ids
    )
    in_totals, out_totals = [], []
    for store_id, k in sorted(session_counts.items()):
        subset = [
            r for r in cost_rows
            if r["system"] == "mem0"
            and r["dataset"] == dataset
            and r["phase"] == "construction"
            and r["store_id"] == store_id
        ]
        subset.sort(key=lambda r: r["timestamp"])
        kept = subset[-k:]
        in_totals.append(sum(r.get("input_tokens", 0) for r in kept))
        out_totals.append(sum(r.get("output_tokens", 0) for r in kept))
    if not in_totals:
        return 0.0, 0.0
    return sum(in_totals) / len(in_totals), sum(out_totals) / len(out_totals)


def cached_query_cost_usd(input_tokens, output_tokens, cache_hit_rate, pricing=None):
    """Per-query cost (USD) when `cache_hit_rate` of input tokens hit prefix cache."""
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError("cache_hit_rate must be between 0.0 and 1.0")
    p = pricing or PROVIDER_PRICING["anthropic"]
    cached_in = input_tokens * cache_hit_rate
    uncached_in = input_tokens * (1.0 - cache_hit_rate)
    return (
        uncached_in * p["input"]
        + cached_in * p["cache_read"]
        + output_tokens * p["output"]
    ) / 1_000_000


def _resolve_pricing(provider="anthropic", pricing=None):
    if pricing is not None:
        return pricing
    if provider not in PROVIDER_PRICING:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {sorted(PROVIDER_PRICING)}")
    return PROVIDER_PRICING[provider]


def simulate_dataset(cost_rows, dataset, cache_rates=DEFAULT_CACHE_RATES, provider="anthropic", pricing=None):
    """Sweep prefix cache hit rates for Full-Context and compute Mem0 break-even N_q*."""
    p = _resolve_pricing(provider, pricing)
    stores = shared_store_ids(dataset)
    fc_in, fc_out = reconciled_avg_io_tokens(cost_rows, "full_context", dataset, stores)
    rag_in, rag_out = reconciled_avg_io_tokens(cost_rows, "flat_rag", dataset, stores)
    m0_in, m0_out = reconciled_avg_io_tokens(cost_rows, "mem0", dataset, stores)
    m0_build_in, m0_build_out = reconciled_mem0_construction_io_tokens(cost_rows, dataset, stores)

    c_B_mem0 = cached_query_cost_usd(m0_build_in, m0_build_out, 0.0, pricing=p)
    c_S_mem0 = cached_query_cost_usd(m0_in, m0_out, 0.0, pricing=p)
    c_S_rag = cached_query_cost_usd(rag_in, rag_out, 0.0, pricing=p)

    rows = []
    for h in cache_rates:
        c_F_cached = cached_query_cost_usd(fc_in, fc_out, h, pricing=p)
        r, n_q_star = break_even(c_B_mem0, c_F_cached, c_S_mem0)
        rows.append({
            "provider": provider,
            "cache_hit_rate": h,
            "full_context_cost": c_F_cached,
            "flat_rag_cost": c_S_rag,
            "mem0_query_cost": c_S_mem0,
            "mem0_build_cost": c_B_mem0,
            "reduction_r": r,
            "break_even_nq": n_q_star,
        })
    return rows


def recommend_strategy(cost_rows, dataset, questions, cache_hit_rate, provider="anthropic", pricing=None):
    """Compare total spend over `questions` queries on one store for all 3 strategies."""
    if questions <= 0:
        raise ValueError("questions must be positive")
    p = _resolve_pricing(provider, pricing)
    stores = shared_store_ids(dataset)
    fc_in, fc_out = reconciled_avg_io_tokens(cost_rows, "full_context", dataset, stores)
    rag_in, rag_out = reconciled_avg_io_tokens(cost_rows, "flat_rag", dataset, stores)
    m0_in, m0_out = reconciled_avg_io_tokens(cost_rows, "mem0", dataset, stores)
    m0_build_in, m0_build_out = reconciled_mem0_construction_io_tokens(cost_rows, dataset, stores)

    c_B_mem0 = cached_query_cost_usd(m0_build_in, m0_build_out, 0.0, pricing=p)
    c_S_mem0 = cached_query_cost_usd(m0_in, m0_out, 0.0, pricing=p)
    c_S_rag = cached_query_cost_usd(rag_in, rag_out, 0.0, pricing=p)

    # Turn 1 pays cache_write (if caching enabled); turns 2..N pay steady-state cached cost.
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


def print_sweep(cost_rows, provider="anthropic", cache_rates=DEFAULT_CACHE_RATES):
    label = PROVIDER_PRICING[provider]["label"]
    print("=" * 78)
    print(f"PREFIX CACHE SENSITIVITY — {label}")
    print("=" * 78)
    for dataset, real_reuse in [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]:
        print(f"\n--- {dataset} (real reuse = {real_reuse:.0f} Qs/store) ---")
        print(f"  {'Cache Hit':>9s} | {'Full-Ctx $/q':>12s} | {'Mem0 $/q':>9s} | {'Mem0 N_q*':>12s} | Verdict")
        print("  " + "-" * 68)
        for row in simulate_dataset(cost_rows, dataset, cache_rates, provider=provider):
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
    print("\n" + "=" * 78)


def print_provider_comparison(cost_rows, dataset="locomo", cache_hit=0.95):
    real_reuse = LOCOMO_AVG_REAL_REUSE if dataset == "locomo" else LONGMEMEVAL_REAL_QUESTIONS
    print("=" * 84)
    print(f"MULTI-PROVIDER COMPARISON ({dataset}, {int(cache_hit*100)}% prefix cache, reuse={real_reuse:.0f} Qs)")
    print("=" * 84)
    print(f"  {'Provider':15s} | {'0% N_q*':>8s} | {f'{int(cache_hit*100)}% N_q*':>10s} | {'FC Total':>9s} | {'Mem0 Tot':>9s} | Cheapest")
    print("  " + "-" * 78)
    for key in ("anthropic", "google", "openai_modern", "openai_gpt4o"):
        r0 = simulate_dataset(cost_rows, dataset, (0.0,), provider=key)[0]
        rh = simulate_dataset(cost_rows, dataset, (cache_hit,), provider=key)[0]
        winner, totals = recommend_strategy(cost_rows, dataset, int(real_reuse), cache_hit, provider=key)
        nq0 = f"{r0['break_even_nq']:6.1f} Q"
        nqh = f"{rh['break_even_nq']:8.1f} Q" if rh["break_even_nq"] is not None else "no b-even"
        print(
            f"  {key:15s} | {nq0:>8s} | {nqh:>10s} | "
            f"${totals['full_context_cached']:8.2f} | ${totals['mem0']:8.2f} | {winner}"
        )
    print("=" * 84)


def plot_cache_sensitivity(cost_rows, cache_rates=DEFAULT_CACHE_RATES):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    datasets = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]
    styles = [
        ("anthropic", "Anthropic Claude Sonnet 5 (90% off)", "tab:blue", "o", "-", 2.0),
        ("google", "Google Gemini 4 Neon (95% off)", "tab:green", "s", "-", 2.8),
        ("openai_modern", "OpenAI 95%-discount tier (95% off)", "tab:purple", "^", "--", 2.0),
        ("openai_gpt4o", "OpenAI GPT-4o (50% off)", "tab:orange", "d", "-", 2.0),
    ]

    # Evenly spaced categorical positions prevent 95% and 97% tick labels from colliding.
    x_pos = list(range(len(cache_rates)))
    x_labels = [f"{int(h * 100)}%" for h in cache_rates]

    for ax, (dataset, real_reuse) in zip(axes, datasets):
        max_y = real_reuse
        for key, label, color, marker, ls, lw in styles:
            rows = simulate_dataset(cost_rows, dataset, cache_rates, provider=key)
            xs, ys = [], []
            for xp, r in zip(x_pos, rows):
                if r["break_even_nq"] is not None:
                    xs.append(xp)
                    ys.append(r["break_even_nq"])
                    max_y = max(max_y, r["break_even_nq"])
            ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=lw, color=color, label=label)

        ax.axhline(real_reuse, color="black", linestyle=":", linewidth=1.5, label=f"Real reuse ({real_reuse:.0f} Qs)")
        ax.set_xlabel("Full-Context Prefix Cache hit rate")
        ax.set_ylabel("Mem0 break-even N_q* (questions per store)")
        ax.set_title(dataset, pad=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(-max_y * 0.04, max_y * 1.15)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Prefix caching sensitivity across Anthropic, Google, and OpenAI pricing", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "prefix_cache_sensitivity.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Offline Prefix Cache & multi-provider break-even simulator ($0 API).")
    parser.add_argument("--provider", choices=list(PROVIDER_PRICING.keys()) + ["all"], default="anthropic",
                        help="Provider pricing preset (default: anthropic; use 'all' to compare all).")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval_s"], default="locomo",
                        help="Dataset token profile to use for --questions what-if mode.")
    parser.add_argument("--questions", type=int, default=None,
                        help="Run a custom what-if comparison for N questions per store.")
    parser.add_argument("--cache-hit", type=float, default=0.95,
                        help="Prefix cache hit rate between 0.0 and 1.0 (default: 0.95).")
    parser.add_argument("--no-plot", action="store_true", help="Skip regenerating the PNG chart.")
    args = parser.parse_args()

    cost_rows = load_jsonl(RESULTS_DIR / "cost_log.jsonl")
    if args.provider == "all":
        print_provider_comparison(cost_rows, dataset="locomo", cache_hit=args.cache_hit)
        print_provider_comparison(cost_rows, dataset="longmemeval_s", cache_hit=args.cache_hit)
    else:
        print_sweep(cost_rows, provider=args.provider)

    if not args.no_plot:
        plot_cache_sensitivity(cost_rows)

    if args.questions is not None:
        p_key = "anthropic" if args.provider == "all" else args.provider
        winner, totals = recommend_strategy(cost_rows, args.dataset, args.questions, args.cache_hit, provider=p_key)
        print(f"\nWhat-if ({p_key}, {args.dataset}, {args.questions} Qs/store, {args.cache_hit*100:.0f}% prefix cache):")
        for name, total in sorted(totals.items(), key=lambda kv: kv[1]):
            tag = "  <-- CHEAPEST" if name == winner else ""
            print(f"  {name:20s}: ${total:.4f}{tag}")


if __name__ == "__main__":
    main()

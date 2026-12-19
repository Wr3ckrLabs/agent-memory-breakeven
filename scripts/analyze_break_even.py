"""
analyze_break_even.py - computes real N_q*, r, and the cost-quality frontier from
measured data: cost_log.jsonl (construction + generation costs) and
judgments.jsonl (LLM-judged accuracy). Runs 100% offline with zero API calls.

cost_log.jsonl is deliberately append-only so every historical attempt is preserved.
To avoid blending in invalidated retries (truncated answers, TOP_K=3 Flat RAG,
retried Mem0 sessions) or unshared stores (Full-Context/Flat RAG ran 25
LongMemEval-S stores while Mem0 was budget-capped at 5), this script reconciles
PER STORE over the exact set of stores shared by all three systems:
  - Generation cost: for each shared store, takes the most recent N calls where
    N = the number of valid final answers for that (system, dataset, store_id).
  - Mem0 construction cost: for each shared store, takes the most recent K calls
    where K = the number of finalized sessions in mem0_construction_log.jsonl.
  - Accuracy: filtered to the exact same shared store set.

Break-even model:
    N_q* = c_B / (c_F - c_S) = c_B / (c_F * r),  r = (c_F - c_S) / c_F
"""
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR

LOCOMO_REAL_QUESTIONS = {"conv-26": 154, "conv-30": 81, "conv-41": 152}
LONGMEMEVAL_REAL_QUESTIONS = 1
LOCOMO_AVG_REAL_REUSE = sum(LOCOMO_REAL_QUESTIONS.values()) / len(LOCOMO_REAL_QUESTIONS)

ANSWER_FILES = {
    "full_context": RESULTS_DIR / "answers_full_context.jsonl",
    "flat_rag": RESULTS_DIR / "answers_flat_rag.jsonl",
    "mem0": RESULTS_DIR / "answers_mem0.jsonl",
}
MEM0_CONSTRUCTION_LOG = RESULTS_DIR / "mem0_construction_log.jsonl"
GEMINI_JUDGMENTS_PATH = RESULTS_DIR / "judgments_gemini.jsonl"


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def answer_counts_by_store(system, dataset, answer_files=None):
    files = answer_files or ANSWER_FILES
    rows = load_jsonl(files[system])
    return Counter(r["store_id"] for r in rows if r["dataset"] == dataset)


def shared_store_ids(dataset, answer_files=None):
    """Stores present in all three systems' final answer files for this dataset."""
    files = answer_files or ANSWER_FILES
    store_sets = [
        set(answer_counts_by_store(system, dataset, files).keys())
        for system in ("full_context", "flat_rag", "mem0")
    ]
    return sorted(set.intersection(*store_sets)) if store_sets else []


def _reconciled_generation_rows(cost_rows, system, dataset, store_ids=None, counts_by_store=None):
    """Return per-store reconciled generation cost-log rows over the shared store set."""
    counts = counts_by_store if counts_by_store is not None else answer_counts_by_store(system, dataset)
    target_stores = sorted(store_ids) if store_ids is not None else sorted(counts.keys())

    matched = []
    for store_id in target_stores:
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
    return matched


def _row_total_tokens(row):
    return (
        row.get("input_tokens", 0)
        + row.get("output_tokens", 0)
        + row.get("cache_creation_tokens", 0)
        + row.get("cache_read_tokens", 0)
    )


def avg_generation_cost(cost_rows, system, dataset, store_ids=None, counts_by_store=None):
    """Per-store reconciled average generation cost (USD) over the shared store set."""
    matched = _reconciled_generation_rows(cost_rows, system, dataset, store_ids, counts_by_store)
    if not matched:
        return None
    return sum(r["cost_usd"] for r in matched) / len(matched)


def avg_generation_tokens(cost_rows, system, dataset, store_ids=None, counts_by_store=None):
    """Per-store reconciled average generation tokens (input + output) over the shared store set."""
    matched = _reconciled_generation_rows(cost_rows, system, dataset, store_ids, counts_by_store)
    if not matched:
        return None
    return sum(_row_total_tokens(r) for r in matched) / len(matched)


def _reconciled_construction_by_store(cost_rows, system, dataset, store_ids=None, construction_log=None):
    """Return {store_id: [reconciled cost rows]} for construction phase."""
    if system == "full_context":
        return {}

    if system == "flat_rag":
        by_store = {}
        for r in cost_rows:
            if (
                r["system"] == system
                and r["dataset"] == dataset
                and r["phase"] == "construction"
                and (store_ids is None or r["store_id"] in store_ids)
            ):
                by_store.setdefault(r["store_id"], []).append(r)
        return by_store

    log_rows = construction_log if construction_log is not None else load_jsonl(MEM0_CONSTRUCTION_LOG)
    final_session_counts = Counter(
        r["store_id"] for r in log_rows
        if r["dataset"] == dataset and (store_ids is None or r["store_id"] in store_ids)
    )

    by_store = {}
    for store_id, k in sorted(final_session_counts.items()):
        subset = [
            r for r in cost_rows
            if r["system"] == system
            and r["dataset"] == dataset
            and r["phase"] == "construction"
            and r["store_id"] == store_id
        ]
        subset.sort(key=lambda r: r["timestamp"])
        by_store[store_id] = subset[-k:]
    return by_store


def per_store_construction_cost(cost_rows, system, dataset, store_ids=None, construction_log=None):
    """Average construction cost (USD) per store over the shared store set."""
    by_store = _reconciled_construction_by_store(cost_rows, system, dataset, store_ids, construction_log)
    if not by_store:
        return 0.0
    store_totals = [sum(r["cost_usd"] for r in rows) for rows in by_store.values()]
    return sum(store_totals) / len(store_totals)


def per_store_construction_tokens(cost_rows, system, dataset, store_ids=None, construction_log=None):
    """Average construction tokens (input + output) per store over the shared store set."""
    by_store = _reconciled_construction_by_store(cost_rows, system, dataset, store_ids, construction_log)
    if not by_store:
        return 0.0
    store_totals = [sum(_row_total_tokens(r) for r in rows) for rows in by_store.values()]
    return sum(store_totals) / len(store_totals)


def break_even(c_B, c_F, c_S):
    if not c_F:
        return None, None
    r = (c_F - c_S) / c_F
    if r <= 0:
        return r, None
    return r, c_B / (c_F * r)


def accuracy(judgments, system, dataset, store_ids=None):
    subset = [
        j for j in judgments
        if j["system"] == system
        and j["dataset"] == dataset
        and (store_ids is None or j["store_id"] in store_ids)
    ]
    if not subset:
        return None
    correct = sum(1 for j in subset if j["correct"] is True)
    return correct / len(subset) * 100


def judge_agreement(primary_judgments, secondary_judgments):
    """Compute exact agreement and Cohen's kappa between two judgment sets."""
    key_fn = lambda r: (r["system"], r["dataset"], r["store_id"], r["question"])
    sec_map = {key_fn(r): bool(r["correct"]) for r in secondary_judgments}

    tp = fp = fn = tn = 0
    for r in primary_judgments:
        k = key_fn(r)
        if k not in sec_map:
            continue
        a = bool(r["correct"])
        b = sec_map[k]
        if a and b:
            tp += 1
        elif a and not b:
            fn += 1
        elif not a and b:
            fp += 1
        else:
            tn += 1

    total = tp + fp + fn + tn
    if total == 0:
        return 0, 0, 0.0, 0.0
    agree = tp + tn
    p_o = agree / total
    p_a = (tp + fn) / total
    p_b = (tp + fp) / total
    p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    kappa = (p_o - p_e) / (1.0 - p_e) if p_e < 1.0 else 1.0
    return agree, total, p_o * 100.0, kappa


def print_analysis(cost_rows, judgments, secondary_judgments=None):
    print("=" * 72)
    print("BREAK-EVEN ANALYSIS (USD & Tokens, per-store reconciled on shared stores)")
    print("=" * 72)

    for dataset, real_reuse_label, real_reuse in [
        ("locomo", "avg questions/conversation (real)", LOCOMO_AVG_REAL_REUSE),
        ("longmemeval_s", "questions/history (real)", LONGMEMEVAL_REAL_QUESTIONS),
    ]:
        stores = shared_store_ids(dataset)
        print(f"\n--- {dataset} (n={len(stores)} shared stores, {real_reuse_label}={real_reuse:.1f}) ---")

        usd_q = {s: avg_generation_cost(cost_rows, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
        tok_q = {s: avg_generation_tokens(cost_rows, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
        usd_b = {s: per_store_construction_cost(cost_rows, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
        tok_b = {s: per_store_construction_tokens(cost_rows, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
        accs = {s: accuracy(judgments, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
        accs_sec = (
            {s: accuracy(secondary_judgments, s, dataset, store_ids=stores) for s in ("full_context", "flat_rag", "mem0")}
            if secondary_judgments else None
        )

        for s in ("full_context", "flat_rag", "mem0"):
            sec_str = f" / Gemini {accs_sec[s]:.1f}%" if accs_sec and accs_sec[s] is not None else ""
            print(
                f"  {s:13s} | build=${usd_b[s]:.2f} ({tok_b[s]/1000:6.1f}k tok) "
                f"| query=${usd_q[s]:.5f} ({tok_q[s]/1000:5.1f}k tok) | acc={accs[s]:.1f}%{sec_str}"
            )

        print("\n  Mem0 break-even N_q* by baseline comparator:")
        for base_label, base_key in [("vs Full-Context", "full_context"), ("vs Flat RAG", "flat_rag")]:
            r_usd, n_usd = break_even(usd_b["mem0"], usd_q[base_key], usd_q["mem0"])
            r_tok, n_tok = break_even(tok_b["mem0"], tok_q[base_key], tok_q["mem0"])
            verdict_usd = "RECOVERED" if (n_usd is not None and real_reuse >= n_usd) else "NOT recovered"
            verdict_tok = "RECOVERED" if (n_tok is not None and real_reuse >= n_tok) else "NOT recovered"
            n_usd_str = f"{n_usd:5.1f} Qs" if n_usd is not None else "no break-even"
            n_tok_str = f"{n_tok:5.1f} Qs" if n_tok is not None else "no break-even"
            print(
                f"    {base_label:16s} | USD: N_q*={n_usd_str} (r={r_usd*100:4.1f}%, {verdict_usd}) "
                f"| Tokens: N_q*={n_tok_str} (r={r_tok*100:4.1f}%, {verdict_tok})"
            )

    if secondary_judgments:
        agree, total, pct, kappa = judge_agreement(judgments, secondary_judgments)
        print(f"\nCross-family blind judge audit (Claude Sonnet 5 vs Gemini Neon):")
        print(f"  Agreement: {agree}/{total} ({pct:.1f}%) | Cohen's kappa: {kappa:.3f}")

    print("\n" + "=" * 72)


def _annotate_frontier_points(ax, points):
    """Plot (cost, acc, system) points with smart left/right label placement so nothing clips."""
    colors = {"full_context": "tab:red", "flat_rag": "tab:blue", "mem0": "tab:green"}
    if not points:
        return
    max_cost = max(p[0] for p in points)
    for cost, acc, system in points:
        ax.scatter(cost, acc, s=120, color=colors[system], zorder=3)
        if cost == max_cost and len(points) > 1:
            ax.annotate(system, (cost, acc), textcoords="offset points", xytext=(-8, 6), ha="right", fontsize=9)
        else:
            ax.annotate(system, (cost, acc), textcoords="offset points", xytext=(8, 6), ha="left", fontsize=9)
    ax.set_xscale("log")
    costs = [p[0] for p in points]
    accs = [p[1] for p in points]
    ax.set_xlim(min(costs) * 0.55, max(costs) * 2.2)
    y_span = max(max(accs) - min(accs), 10.0)
    ax.set_ylim(max(0, min(accs) - y_span * 0.18), min(100, max(accs) + y_span * 0.22))
    ax.grid(alpha=0.3)


def plot_cost_quality_frontier(cost_rows, judgments):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    for ax, dataset in zip(axes, ["locomo", "longmemeval_s"]):
        stores = shared_store_ids(dataset)
        points = []
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            acc = accuracy(judgments, system, dataset, store_ids=stores)
            if c_S is not None and acc is not None:
                points.append((c_S, acc, system))
        _annotate_frontier_points(ax, points)
        ax.set_xlabel("Per-query cost, generation only (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(f"{dataset} (n={len(stores)} stores)", pad=10)

    fig.suptitle("Cost-quality frontier (generation cost only)", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_total_cost_quality_frontier(cost_rows, judgments):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        stores = shared_store_ids(dataset)
        points = []
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            acc = accuracy(judgments, system, dataset, store_ids=stores)
            if c_S is None or acc is None:
                continue
            c_B = per_store_construction_cost(cost_rows, system, dataset, store_ids=stores)
            points.append((c_B / real_reuse + c_S, acc, system))
        _annotate_frontier_points(ax, points)
        ax.set_xlabel("Total cost/query at real reuse (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(f"{dataset} (real reuse={real_reuse:.0f}, n={len(stores)} stores)", pad=10)

    fig.suptitle("Total cost-quality frontier at real reuse (build cost amortised)", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "total_cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_break_even_bars(cost_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        stores = shared_store_ids(dataset)
        c_B = per_store_construction_cost(cost_rows, "mem0", dataset, store_ids=stores)
        c_S = avg_generation_cost(cost_rows, "mem0", dataset, store_ids=stores)
        labels, values = [], []
        for label, base_key in [("Mem0 vs\nFull-Context", "full_context"), ("Mem0 vs\nFlat RAG", "flat_rag")]:
            c_base = avg_generation_cost(cost_rows, base_key, dataset, store_ids=stores)
            _, n_q_star = break_even(c_B, c_base, c_S)
            values.append(n_q_star if n_q_star is not None else 0)
            labels.append(label + ("" if n_q_star is not None else "\n(no break-even)"))

        y_max = max(max(values), real_reuse)
        y_top = y_max * 1.18
        bars = ax.bar(labels, values, width=0.55, color=["tab:green", "tab:orange"])
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + y_top * 0.02,
                f"{val:.1f} Qs",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.axhline(real_reuse, color="black", linestyle="--", label=f"real reuse ({real_reuse:.0f} Qs)")
        ax.set_ylim(0, y_top)
        ax.set_ylabel("Break-even N_q* (questions per store, USD)")
        ax.set_title(f"{dataset} (n={len(stores)} stores)", pad=10)
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Mem0 break-even reuse: vs Full-Context and vs Flat RAG", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = RESULTS_DIR / "break_even_bars.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    cost_rows = load_jsonl(RESULTS_DIR / "cost_log.jsonl")
    judgments = load_jsonl(RESULTS_DIR / "judgments.jsonl")
    gemini_judgments = load_jsonl(GEMINI_JUDGMENTS_PATH) if GEMINI_JUDGMENTS_PATH.exists() else None

    print_analysis(cost_rows, judgments, secondary_judgments=gemini_judgments)
    plot_cost_quality_frontier(cost_rows, judgments)
    plot_total_cost_quality_frontier(cost_rows, judgments)
    plot_break_even_bars(cost_rows)


if __name__ == "__main__":
    main()

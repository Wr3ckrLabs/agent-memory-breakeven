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


def avg_generation_cost(cost_rows, system, dataset, store_ids=None, counts_by_store=None):
    """Per-store reconciled average generation cost over the shared store set."""
    counts = counts_by_store if counts_by_store is not None else answer_counts_by_store(system, dataset)
    target_stores = sorted(store_ids) if store_ids is not None else sorted(counts.keys())

    matched_costs = []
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
        matched_costs.extend(r["cost_usd"] for r in subset[-n:])

    if not matched_costs:
        return None
    return sum(matched_costs) / len(matched_costs)


def per_store_construction_cost(cost_rows, system, dataset, store_ids=None, construction_log=None):
    """Average construction cost per store over the shared store set.

    Full-Context has no construction step ($0). Flat RAG uses local embeddings ($0).
    Mem0 reconciles per store against the finalized session count in
    mem0_construction_log.jsonl so failed/retried attempts are excluded.
    """
    if system == "full_context":
        return 0.0

    if system == "flat_rag":
        subset = [
            r for r in cost_rows
            if r["system"] == system
            and r["dataset"] == dataset
            and r["phase"] == "construction"
            and (store_ids is None or r["store_id"] in store_ids)
        ]
        if not subset:
            return 0.0
        by_store = {}
        for r in subset:
            by_store.setdefault(r["store_id"], 0.0)
            by_store[r["store_id"]] += r["cost_usd"]
        return sum(by_store.values()) / len(by_store)

    log_rows = construction_log if construction_log is not None else load_jsonl(MEM0_CONSTRUCTION_LOG)
    final_session_counts = Counter(
        r["store_id"] for r in log_rows
        if r["dataset"] == dataset and (store_ids is None or r["store_id"] in store_ids)
    )

    store_totals = []
    for store_id, k in sorted(final_session_counts.items()):
        subset = [
            r for r in cost_rows
            if r["system"] == system
            and r["dataset"] == dataset
            and r["phase"] == "construction"
            and r["store_id"] == store_id
        ]
        subset.sort(key=lambda r: r["timestamp"])
        store_totals.append(sum(r["cost_usd"] for r in subset[-k:]))

    return sum(store_totals) / len(store_totals) if store_totals else 0.0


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


def print_analysis(cost_rows, judgments):
    print("=" * 70)
    print("BREAK-EVEN ANALYSIS (per-store reconciled over shared store sets)")
    print("=" * 70)

    for dataset, real_reuse_label, real_reuse in [
        ("locomo", "avg questions/conversation (real)", LOCOMO_AVG_REAL_REUSE),
        ("longmemeval_s", "questions/history (real)", LONGMEMEVAL_REAL_QUESTIONS),
    ]:
        stores = shared_store_ids(dataset)
        print(f"\n--- {dataset} (n={len(stores)} shared stores) ---")
        c_F = avg_generation_cost(cost_rows, "full_context", dataset, store_ids=stores)
        print(f"Full-Context per-query cost (c_F): ${c_F:.5f}")

        for system in ["flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            c_B = per_store_construction_cost(cost_rows, system, dataset, store_ids=stores)
            r, n_q_star = break_even(c_B, c_F, c_S)
            acc = accuracy(judgments, system, dataset, store_ids=stores)
            acc_fc = accuracy(judgments, "full_context", dataset, store_ids=stores)

            print(f"\n  {system}:")
            print(f"    construction cost per store (c_B): ${c_B:.5f}")
            print(f"    per-query cost (c_S): ${c_S:.5f}")
            if r is not None:
                print(f"    r (fractional cost reduction vs Full-Context): {r*100:.1f}%")
            if n_q_star is not None:
                print(f"    break-even N_q*: {n_q_star:.1f} questions per store")
                print(f"    real workload reuse ({real_reuse_label}): {real_reuse:.1f}")
                verdict = "RECOVERED" if real_reuse >= n_q_star else "NOT recovered"
                print(f"    -> construction cost {verdict} at this workload's real reuse level")
            else:
                print(f"    break-even: NO FINITE BREAK-EVEN (c_S >= c_F, structure never pays off here)")
            print(f"    accuracy: {acc:.1f}% (vs Full-Context {acc_fc:.1f}%)")

    print("\n" + "=" * 70)


def plot_cost_quality_frontier(cost_rows, judgments):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"full_context": "tab:red", "flat_rag": "tab:blue", "mem0": "tab:green"}

    for ax, dataset in zip(axes, ["locomo", "longmemeval_s"]):
        stores = shared_store_ids(dataset)
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            acc = accuracy(judgments, system, dataset, store_ids=stores)
            if c_S is None or acc is None:
                continue
            ax.scatter(c_S, acc, s=120, color=colors[system], label=system)
            ax.annotate(system, (c_S, acc), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("Per-query cost, generation only (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(f"{dataset} (n={len(stores)} stores)")
        ax.set_xscale("log")
        ax.grid(alpha=0.3)

    fig.suptitle("Cost-quality frontier (generation cost only)")
    fig.tight_layout()
    out_path = RESULTS_DIR / "cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_total_cost_quality_frontier(cost_rows, judgments):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"full_context": "tab:red", "flat_rag": "tab:blue", "mem0": "tab:green"}
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        stores = shared_store_ids(dataset)
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            if c_S is None:
                continue
            c_B = per_store_construction_cost(cost_rows, system, dataset, store_ids=stores)
            cost = c_B / real_reuse + c_S
            acc = accuracy(judgments, system, dataset, store_ids=stores)
            if acc is None:
                continue
            ax.scatter(cost, acc, s=120, color=colors[system], label=system)
            ax.annotate(system, (cost, acc), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("Total cost/query at real reuse (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(f"{dataset} (real reuse={real_reuse:.0f}, n={len(stores)} stores)")
        ax.set_xscale("log")
        ax.grid(alpha=0.3)

    fig.suptitle("Total cost-quality frontier at real reuse (build cost amortised)")
    fig.tight_layout()
    out_path = RESULTS_DIR / "total_cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_break_even_bars(cost_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        stores = shared_store_ids(dataset)
        c_F = avg_generation_cost(cost_rows, "full_context", dataset, store_ids=stores)
        labels, values = [], []
        for system in ["flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset, store_ids=stores)
            c_B = per_store_construction_cost(cost_rows, system, dataset, store_ids=stores)
            _, n_q_star = break_even(c_B, c_F, c_S)
            values.append(n_q_star if n_q_star is not None else 0)
            labels.append(system + ("" if n_q_star is not None else "\n(no break-even)"))

        ax.bar(labels, values, color=["tab:blue", "tab:green"])
        ax.axhline(real_reuse, color="black", linestyle="--", label=f"real reuse ({real_reuse:.0f})")
        ax.set_ylabel("Break-even N_q* (questions per store)")
        ax.set_title(f"{dataset} (n={len(stores)} stores)")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Break-even reuse vs real workload reuse")
    fig.tight_layout()
    out_path = RESULTS_DIR / "break_even_bars.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    cost_rows = load_jsonl(RESULTS_DIR / "cost_log.jsonl")
    judgments = load_jsonl(RESULTS_DIR / "judgments.jsonl")

    print_analysis(cost_rows, judgments)
    plot_cost_quality_frontier(cost_rows, judgments)
    plot_total_cost_quality_frontier(cost_rows, judgments)
    plot_break_even_bars(cost_rows)


if __name__ == "__main__":
    main()

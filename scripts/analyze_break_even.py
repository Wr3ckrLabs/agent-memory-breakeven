"""
analyze_break_even.py - computes real N_q*, r, and the cost-quality frontier from
measured data: cost_log.jsonl (construction + generation costs) and
judgments.jsonl (LLM-judged accuracy). No API calls, pure analysis on data
already collected.

cost_log.jsonl is deliberately append-only, an honest ledger of every call ever
made, including abandoned attempts from before each fix in this build
(truncated Full-Context answers, the TOP_K=3 Flat RAG batch, retried Mem0
construction sessions). That's the right design for "how much did I actually
spend", but averaging blindly over it for "what does this system currently
cost" would silently blend in invalidated data. This reconciles against the
final, valid answer/construction sets before computing anything: for
generation cost, takes the most recent N cost-log entries per system/dataset
(N = the number of valid final answers, matches how a full clean rerun, like
Flat RAG's, replaces every prior entry chronologically); for Mem0's
construction cost, the same idea per store, using session counts from the
final, pruned mem0_construction_log.jsonl.

Break-even model follows the dissertation's own derivation (Sec 3.5):
    N_q* = c_B / (c_F - c_S) = c_B / (c_F * r),  r = (c_F - c_S) / c_F
Full-Context is the c_F comparator, matching the dissertation's primary framing.
"""
import json
from pathlib import Path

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


def answer_count(system, dataset):
    rows = load_jsonl(ANSWER_FILES[system])
    return sum(1 for r in rows if r["dataset"] == dataset)


def avg_generation_cost(cost_rows, system, dataset):
    """Reconciled: only the most recent N generation entries count, N = the
    number of valid final answers for this system/dataset."""
    n = answer_count(system, dataset)
    subset = [r for r in cost_rows if r["system"] == system and r["dataset"] == dataset and r["phase"] == "generation"]
    subset.sort(key=lambda r: r["timestamp"])
    subset = subset[-n:] if n else []
    if not subset:
        return None
    return sum(r["cost_usd"] for r in subset) / len(subset)


def per_store_construction_cost(cost_rows, system, dataset):
    """Flat RAG's construction is always $0 (local embeddings), naive sum is
    fine. Mem0's had selective retries, reconciled per store against the
    final, pruned construction log's real session count for that store."""
    if system == "flat_rag":
        subset = [r for r in cost_rows if r["system"] == system and r["dataset"] == dataset and r["phase"] == "construction"]
        if not subset:
            return 0.0
        by_store = {}
        for r in subset:
            by_store.setdefault(r["store_id"], 0.0)
            by_store[r["store_id"]] += r["cost_usd"]
        return sum(by_store.values()) / len(by_store)

    # mem0: reconcile per store against the final construction log's session count
    construction_log = load_jsonl(MEM0_CONSTRUCTION_LOG)
    final_session_counts = {}
    for r in construction_log:
        if r["dataset"] != dataset:
            continue
        final_session_counts.setdefault(r["store_id"], 0)
        final_session_counts[r["store_id"]] += 1

    store_totals = []
    for store_id, k in final_session_counts.items():
        subset = [r for r in cost_rows if r["system"] == system and r["dataset"] == dataset
                  and r["phase"] == "construction" and r["store_id"] == store_id]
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


def accuracy(judgments, system, dataset):
    subset = [j for j in judgments if j["system"] == system and j["dataset"] == dataset]
    if not subset:
        return None
    correct = sum(1 for j in subset if j["correct"] is True)
    return correct / len(subset) * 100


def print_analysis(cost_rows, judgments):
    print("=" * 70)
    print("BREAK-EVEN ANALYSIS (cost-reconciled against final valid answers)")
    print("=" * 70)

    for dataset, real_reuse_label, real_reuse in [
        ("locomo", "avg questions/conversation (real)", LOCOMO_AVG_REAL_REUSE),
        ("longmemeval_s", "questions/history (real)", LONGMEMEVAL_REAL_QUESTIONS),
    ]:
        print(f"\n--- {dataset} ---")
        c_F = avg_generation_cost(cost_rows, "full_context", dataset)
        print(f"Full-Context per-query cost (c_F): ${c_F:.5f}")

        for system in ["flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset)
            c_B = per_store_construction_cost(cost_rows, system, dataset)
            r, n_q_star = break_even(c_B, c_F, c_S)
            acc = accuracy(judgments, system, dataset)
            acc_fc = accuracy(judgments, "full_context", dataset)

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
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset)
            acc = accuracy(judgments, system, dataset)
            if c_S is None or acc is None:
                continue
            ax.scatter(c_S, acc, s=120, color=colors[system], label=system)
            ax.annotate(system, (c_S, acc), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("Per-query cost, generation only (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(dataset)
        ax.set_xscale("log")
        ax.grid(alpha=0.3)

    fig.suptitle("Cost-quality frontier (cf. dissertation Figure 3.4)")
    fig.tight_layout()
    out_path = RESULTS_DIR / "cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def plot_total_cost_quality_frontier(cost_rows, judgments):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"full_context": "tab:red", "flat_rag": "tab:blue", "mem0": "tab:green"}
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        for system in ["full_context", "flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset)
            if c_S is None:
                continue
            c_B = per_store_construction_cost(cost_rows, system, dataset)
            cost = c_B / real_reuse + c_S
            acc = accuracy(judgments, system, dataset)
            if acc is None:
                continue
            ax.scatter(cost, acc, s=120, color=colors[system], label=system)
            ax.annotate(system, (cost, acc), textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.set_xlabel("Total cost/query at real reuse (USD, log scale)")
        ax.set_ylabel("LLM-judged accuracy (%)")
        ax.set_title(f"{dataset} (real reuse={real_reuse:.0f})")
        ax.set_xscale("log")
        ax.grid(alpha=0.3)

    fig.suptitle("Total cost-quality frontier at real reuse (matches dissertation Figure 3.4)")
    fig.tight_layout()
    out_path = RESULTS_DIR / "total_cost_quality_frontier.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


def plot_break_even_bars(cost_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    dataset_reuse = [("locomo", LOCOMO_AVG_REAL_REUSE), ("longmemeval_s", LONGMEMEVAL_REAL_QUESTIONS)]

    for ax, (dataset, real_reuse) in zip(axes, dataset_reuse):
        c_F = avg_generation_cost(cost_rows, "full_context", dataset)
        labels, values = [], []
        for system in ["flat_rag", "mem0"]:
            c_S = avg_generation_cost(cost_rows, system, dataset)
            c_B = per_store_construction_cost(cost_rows, system, dataset)
            _, n_q_star = break_even(c_B, c_F, c_S)
            values.append(n_q_star if n_q_star is not None else 0)
            labels.append(system + ("" if n_q_star is not None else "\n(no break-even)"))

        ax.bar(labels, values, color=["tab:blue", "tab:green"])
        ax.axhline(real_reuse, color="black", linestyle="--", label=f"real reuse ({real_reuse:.0f})")
        ax.set_ylabel("Break-even N_q* (questions per store)")
        ax.set_title(dataset)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Break-even reuse vs real workload reuse (cf. dissertation Figure 3.2)")
    fig.tight_layout()
    out_path = RESULTS_DIR / "break_even_bars.png"
    fig.savefig(out_path, dpi=150)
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

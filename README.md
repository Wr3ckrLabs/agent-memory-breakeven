# Agent Memory Break-Even

When is it actually worth paying up front to build structured AI memory—and when are you just burning money?

This repo answers that question using **904 real logged API calls** across three memory setups (`Full-Context`, `Flat RAG`, and `Mem0`), two public benchmarks (`LoCoMo` and `LongMemEval-S`), and an offline **2026 Prefix Cache simulator** that anyone can run locally for **\$0**.

---

## The Idea in Plain English

Imagine someone hands you a **500-page textbook** and wants to ask you questions about it. You have three ways to handle it:

1. **Read the whole book every time (`Full-Context`)** — Zero prep work up front. Every question re-reads all 500 pages. Cheap for **1 question**, expensive for **100 questions**.
2. **Basic search (`Flat RAG`)** — Run a free local vector search on your laptop to grab the 8 most relevant pages per question. \$0 prep, cheap per question, but search can miss context.
3. **Build study notes and flashcards first (`Mem0` / Structured Memory)** — Before anyone asks a single question, pay an LLM to read the history and extract organized memories (\$1.02–\$2.48 up front). After that, each question is dirt cheap (~\$0.003).

The **break-even point** ($N_q^*$) is simply:

$$N_q^* = \frac{\text{Up-front build cost}}{\text{Per-question savings vs. baseline}}$$

How many questions do you need to ask before the flashcards pay for themselves?

---

## Four Questions This Repo Tests

1. **Does memory ROI flip based on how often you query it?**
   Compare a high-reuse conversation (`LoCoMo`: 129 questions per store) against a one-off lookup (`LongMemEval-S`: 1 question per store) using the exact same `Mem0` setup.
2. **Does `Mem0` beat cheap local `Flat RAG`, or only `Full-Context`?**
   Measure break-even against *both* baselines, not just the most expensive one.
3. **Do Tokens and Dollars tell the same story?**
   Compare token-based break-even against USD break-even, where write-time output tokens cost 5x more than read-time input tokens.
4. **Does 2026 Prefix Caching change the answer?**
   Replay the real logged token counts at 0%, 50%, 90%, 95%, and 97% Prefix Cache hit rates to see what happens when "re-reading the whole book" gets a 90% cache discount.

---

## Results (Per-Store Reconciled on Shared Stores)

All runs used one fixed model backbone (`claude-sonnet-5`, \$2/MTok input, \$10/MTok output, \$0.20/MTok cache read) and the same local embedder (`multi-qa-MiniLM-L6-cos-v1`) for both `Flat RAG` and `Mem0`. Cost and accuracy are measured over the exact same shared stores (`n=3` LoCoMo conversations, `n=5` LongMemEval-S histories).

### 1. LoCoMo — High Reuse (129 questions per store)

| System | Build Cost / Store | Query Cost / Question | Accuracy |
|---|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.04882 (24.1k tok) | **76.7%** |
| Flat RAG | \$0.00 (0.0k tok) | \$0.01682 (8.2k tok) | 56.7% |
| Mem0 | \$1.02 (378.7k tok) | \$0.00245 (1.0k tok) | 65.0% |

- **Mem0 vs. Full-Context (uncached):** breaks even at **22.0 questions** (USD) / **16.4 questions** (tokens) -> **recovered** at 129 questions.
- **Mem0 vs. Flat RAG:** breaks even at **71.1 questions** (USD) / **53.0 questions** (tokens) -> **recovered** at 129 questions, though more than 3x harder than beating Full-Context.

### 2. LongMemEval-S — Low Reuse (1 question per store)

| System | Build Cost / Store | Query Cost / Question | Accuracy |
|---|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.31994 (159.3k tok) | 40.0% |
| Flat RAG | \$0.00 (0.0k tok) | \$0.06281 (31.2k tok) | 40.0% |
| Mem0 | \$2.48 (909.6k tok) | \$0.00339 (1.5k tok) | **80.0%** |

- **Mem0 vs. Full-Context (uncached):** breaks even at **7.8 questions** (USD) / **5.8 questions** (tokens) -> **not recovered** at 1 question.
- **Mem0 vs. Flat RAG:** breaks even at **41.7 questions** (USD) / **30.6 questions** (tokens) -> **not recovered** at 1 question.

Notice the **USD vs. Token gap**: USD break-even is ~35% higher than token break-even on both datasets because Mem0's construction writes expensive output tokens (\$10/MTok), while Full-Context is almost entirely cheaper input tokens (\$2/MTok).

![Mem0 break-even reuse vs Full-Context and vs Flat RAG](results/break_even_bars.png)
*Mem0's break-even point against both baselines compared to each benchmark's real reuse level (dashed line).*

![Total cost-quality frontier at real reuse](results/total_cost_quality_frontier.png)
*Total cost per query (build cost amortised over real reuse + query cost) vs. accuracy. On LongMemEval-S, amortising the \$2.48 build cost over 1 question pushes Mem0 from cheapest to most expensive.*

---

### 3. The 2026 Twist: Prefix Caching Flips Even LoCoMo

In 2026, providers cache the unchanged beginning ("prefix") of a conversation between turns and bill cached reads at ~90% off (\$0.20/MTok instead of \$2.00/MTok). Replaying the exact logged LoCoMo token counts under Prefix Caching:

| Full-Context Prefix Cache Hit | Full-Context \$/q | Mem0 \$/q | Mem0 Break-Even $N_q^*$ | Verdict at 129 Qs |
|---:|---:|---:|---:|---|
| 0% (uncached) | \$0.04882 | \$0.00245 | 22.0 Qs | Recovered |
| 50% | \$0.02715 | \$0.00245 | 41.4 Qs | Recovered |
| 90% | \$0.00981 | \$0.00245 | 138.8 Qs | **Not recovered** |
| 95% | \$0.00764 | \$0.00245 | 196.7 Qs | **Not recovered** |
| 97% | \$0.00677 | \$0.00245 | 236.1 Qs | **Not recovered** |

At **97% Prefix Cache** over 129 LoCoMo questions, **Cached Full-Context costs \$0.93 total** (76.7% accuracy) vs. **Mem0's \$1.34** (65.0% accuracy) and **Flat RAG's \$2.17** (56.7% accuracy). With modern prefix caching, Full-Context beats Mem0 on **both cost and accuracy** even on the high-reuse workload.

![Prefix cache sensitivity chart](results/prefix_cache_sensitivity.png)
*As Prefix Cache hit rate rises, Full-Context gets up to 10x cheaper per query and Mem0's break-even point shoots past LoCoMo's 129-question workload.*

---

## Replicate Everything Offline (\$0 API Cost)

All 904 measured API calls, answers, and accuracy judgments are committed in `results/`. You do **not** need an API key to verify the numbers, regenerate every chart, or run your own what-if simulations:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Run all unit + regression tests offline
pytest -v

# 2. Reproduce the break-even tables and charts
python3 scripts/analyze_break_even.py

# 3. Run the 2026 Prefix Cache sensitivity sweep + a custom what-if query
python3 scripts/simulate_breakeven.py --dataset locomo --questions 129 --cache-hit 0.97
```

*(If you ever want to re-run the paid live API experiments from scratch, install `requirements-live.txt`, set `ANTHROPIC_API_KEY` in `.env`, and run `scripts/load_data.py` -> `run_*.py` -> `judge_answers.py`. The original live run cost \$33.84 total.)*

---

## Honest Limitations

- **Small sample size:** `n=3` LoCoMo conversations and `n=5` LongMemEval-S stores for Mem0 (capped by budget because Mem0 makes one paid extraction call per session, ~45–53 sessions per LongMemEval-S store). Treat this as concrete directional evidence, not a statistically powered benchmark.
- **Retrieval-depth asymmetry:** `Flat RAG` retrieved 8 sessions per query, while the installed version of `mem0ai` ignored `limit=8` and returned ~20 memories per query. Mem0's accuracy edge over Flat RAG is partially confounded by this.
- **Self-grading judge:** `claude-sonnet-5` both generated and graded answers (standard LLM-as-a-judge self-grading bias).
- **Prefix cache numbers are simulated from real tokens:** The 0% baseline is directly measured; the 50%–97% prefix cache curves replay those exact measured input/output token counts under Anthropic's published cache-write and cache-read rates.

---

## Repository Structure

```
agent-memory-breakeven/
  scripts/
    config.py                model names, pricing, paths (offline-safe; API key checked only on live runs)
    analyze_break_even.py    per-store reconciled USD + token break-even analysis and charts ($0)
    simulate_breakeven.py    2026 Prefix Cache sensitivity & custom what-if CLI ($0)
    cost_logger.py           append-only token/cost/latency logger
    load_data.py             parses LoCoMo and LongMemEval-S into a shared format
    run_full_context.py      Full-Context live runner (paid)
    run_flat_rag.py          Flat RAG live runner (paid)
    run_mem0.py              Mem0 construct/query runner with SDK-level cost instrumentation (paid)
    judge_answers.py         LLM-as-a-judge accuracy scorer (paid)
  tests/
    test_cost_logger.py      cost formula unit tests
    test_analyze_break_even.py  offline import, break-even math, per-store reconciliation tests
    test_simulate_breakeven.py  prefix cache sensitivity and strategy-flip tests
  results/                   committed logs (cost_log.jsonl, answers, judgments) and charts
  requirements.txt           lightweight offline analysis + test deps
  requirements-live.txt      optional live-run deps
```

## Licence

MIT. See [LICENSE](LICENSE).

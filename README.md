# Agent Memory Break-Even

An empirical cost-and-accuracy study of a single engineering question: **under what workload does paying up front to build structured agent memory actually save money over simpler baselines?**

This repo is the maintenance-plane experiment from my MSc dissertation (*Memory Architectures in AI Agent Systems*, Warwick Business School), refactored so every table, chart, and test runs locally for **\$0 API cost** on the 904 real API calls already recorded in `results/`.

---

## The Short Answer

Whether structured agent memory (`Mem0`) pays for itself is **not a property of the memory architecture—it depends on how many questions each built store serves, which baseline you compare against, and whether prefix caching is active**:

- **Low reuse (1 question/store, `LongMemEval-S`):** **No.** Building Mem0 costs \$2.48 up front and needs 7.8 questions vs. Full-Context (or 41.7 vs. Flat RAG) to break even. Local `Flat RAG` is the cheapest option.
- **High reuse, uncached (129 questions/store, `LoCoMo`):** **Yes.** Mem0 recovers its \$1.02 build cost after 22.0 questions vs. uncached `Full-Context` (5.9x margin) and 71.1 questions vs. `Flat RAG` (1.8x margin).
- **High reuse with modern 90%–95% Prefix Caching:** **No—it flips back.** When questions arrive within the cache TTL window (95%–97% cache hit), cached `Full-Context` beats `Mem0` on **both cost and accuracy** across Anthropic, Google Gemini, and OpenAI's 95%-discount tier.

---

## The Idea in Plain English

Suppose someone hands you a **500-page textbook** and wants to ask questions about it. You have three options:

1. **Read the whole book every time (`Full-Context`)** — No prep work up front. Every question sends the full history to the model. Cheap if you ask **1 question**; expensive if you ask **100 questions**.
2. **Basic local search (`Flat RAG`)** — Embed each session locally on your laptop (\$0 build cost) and send only the top 8 matching sessions per question. Cheaper per question, but retrieval can miss relevant context.
3. **Build structured notes first (`Mem0`)** — Before answering anything, pay an LLM to read every session and extract organized memories (\$1.02–\$2.48 per store up front). Every question after that uses a small prompt (~\$0.003).

The **break-even point** ($N_q^*$) is the number of questions a store must serve before the lower per-question cost pays back the up-front build cost:

$$N_q^* = \frac{c_B}{c_F - c_S}$$

where $c_B$ is the up-front construction cost per store, $c_F$ is the baseline per-question cost, and $c_S$ is the structured-memory per-question cost.

---

## What This Repo Tests

1. **Workload sensitivity:** Does the same `Mem0` setup pay off on a high-reuse workload (`LoCoMo`, 129 questions/store) and fail to pay off on a single-question workload (`LongMemEval-S`, 1 question/store)?
2. **Baseline sensitivity:** How much harder is it for `Mem0` to beat cheap local `Flat RAG` than to beat `Full-Context`?
3. **Tokens vs. USD:** Does counting raw tokens understate break-even when write-time output tokens cost 5x more than read-time input tokens?
4. **Prefix caching across providers:** When repeated prefixes are discounted 50%–95% (Anthropic, Google Gemini, OpenAI), does cached `Full-Context` overtake `Mem0`?

---

## Empirical Results (Reconciled on Shared Stores)

All live runs used one fixed model (`claude-sonnet-5`: \$2/MTok input, \$10/MTok output) and one shared local embedder (`multi-qa-MiniLM-L6-cos-v1`) for both `Flat RAG` and `Mem0`. Every metric is reconciled **per store** over the exact intersection of stores run by all three systems (`n=3` LoCoMo conversations, `n=5` LongMemEval-S histories).

To check self-grading bias (since Claude Sonnet 5 both generated and initially graded answers), all 195 answers were shuffled, anonymized (system labels and prior scores stripped), and re-graded offline by an independent cross-family judge (**Gemini 4 Neon**). The two judges agreed on **182 / 195 items (93.3%, Cohen's $\kappa = 0.853$)**, and no system ranking reversed under either judge.

### 1. LoCoMo — High Reuse (129 questions/store, 60 graded Qs per system)

| System | Build Cost / Store | Query Cost / Question | Accuracy (Claude) | Accuracy (Blind Gemini) |
|---|---:|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.04882 (24.1k tok) | 76.7% (46/60) | 80.0% (48/60) |
| Flat RAG | \$0.00 (0.0k tok) | \$0.01682 (8.2k tok) | 56.7% (34/60) | 55.0% (33/60) |
| Mem0 | \$1.02 (378.7k tok) | \$0.00245 (1.0k tok) | 65.0% (39/60) | 66.7% (40/60) |

- **Mem0 vs. Full-Context (uncached):** $N_q^* = \mathbf{22.0}$ questions (USD) / **16.4** (tokens) — recovered at 129 questions.
- **Mem0 vs. Flat RAG:** $N_q^* = \mathbf{71.1}$ questions (USD) / **53.0** (tokens) — still recovered at 129 questions, though only by a 1.8x margin rather than 5.9x.

### 2. LongMemEval-S — Low Reuse (1 question/store, 5 graded Qs per system)

| System | Build Cost / Store | Query Cost / Question | Accuracy (Claude) | Accuracy (Blind Gemini) |
|---|---:|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.31994 (159.3k tok) | 40.0% (2/5) | 40.0% (2/5) |
| Flat RAG | \$0.00 (0.0k tok) | \$0.06281 (31.2k tok) | 40.0% (2/5) | 20.0% (1/5) |
| Mem0 | \$2.48 (909.6k tok) | \$0.00339 (1.5k tok) | 80.0% (4/5) | 80.0% (4/5) |

- **Mem0 vs. Full-Context (uncached):** $N_q^* = \mathbf{7.8}$ questions (USD) / **5.8** (tokens) — **not recovered** at 1 question.
- **Mem0 vs. Flat RAG:** $N_q^* = \mathbf{41.7}$ questions (USD) / **30.6** (tokens) — **not recovered** at 1 question.

**How sensitive are the uncached verdicts to the small sample?** On LoCoMo (`n=3`), Mem0's build cost (\$1.02) would have to be **5.9x higher (\$5.98)** before it stops paying off against uncached Full-Context; on LongMemEval-S (`n=5`), its build cost (\$2.48) would have to be **7.8x lower (\$0.32)** before it pays off at 1 question. Small sample size limits precision, not the direction of those two uncached verdicts.

**Why USD break-even is ~35% higher than token break-even:** Mem0's construction step generates large volumes of output tokens (priced at 5x input tokens), whereas Full-Context is almost entirely input tokens. Token-only benchmarks systematically understate construction cost in real dollars.

![Mem0 break-even reuse vs Full-Context and vs Flat RAG](results/break_even_bars.png)
*Mem0 break-even reuse against both baselines compared to each benchmark's real reuse (dashed line).*

![Total cost-quality frontier at real reuse](results/total_cost_quality_frontier.png)
*Total cost per query (amortised build cost + query cost) vs. accuracy. On LongMemEval-S (1 Q/store), amortising the \$2.48 build cost moves Mem0 from cheapest to most expensive.*

---

## Prefix Caching Can Flip the Verdict

The live runs above did not enable prompt caching (0% cache hit). When prefix caching is enabled, repeated context tokens are billed at 50%–95% off depending on the provider. Replaying the exact measured LoCoMo input/output token counts under Anthropic Claude Sonnet 5 pricing (\$2.00 input, \$2.50 Turn-1 cache write, \$0.20 cache read):

| Full-Context Cache Hit | Full-Context \$/q | Mem0 \$/q | Mem0 $N_q^*$ | Status at 129 Qs |
|---:|---:|---:|---:|---|
| 0% (measured) | \$0.04882 | \$0.00245 | 22.0 Qs | Recovered |
| 50% | \$0.02715 | \$0.00245 | 41.4 Qs | Recovered |
| 90% | \$0.00981 | \$0.00245 | 138.8 Qs | Borderline (+8%) |
| 95% | \$0.00764 | \$0.00245 | 196.7 Qs | Not recovered |
| 97% | \$0.00677 | \$0.00245 | 236.1 Qs | Not recovered |

At 97% cache hit over 129 LoCoMo questions, cached Full-Context totals **\$0.93** (128 cached turns at \$0.00677 = \$0.87, plus \$0.06 for the Turn-1 cache write) versus **\$1.34** for Mem0—while also scoring higher accuracy (76.7%–80.0% vs. 65.0%–66.7%). At 90% (`138.8` vs. `129`), the 8% margin is too narrow to call cleanly at `n=3`; the clear flip occurs at 95%–97%.

### Multi-Provider Comparison (LoCoMo, 129 Qs, 95% Prefix Cache)

Re-pricing the same measured input/output token counts under published rates for Anthropic, Google Gemini, and OpenAI shows the flip is driven by modern 90%–95% cache discounts rather than a single vendor's pricing:

| Provider Preset | Cache Discount | 0% $N_q^*$ | 95% $N_q^*$ | Cached FC Total | Mem0 Total | Cheapest |
|---|---:|---:|---:|---:|---:|---|
| Anthropic Claude Sonnet 5 | 90% (1.25x write) | 22.0 Qs | 196.7 Qs | \$1.04 | \$1.34 | Full-Context (cached) |
| Google Gemini 4 Neon | 95% (no write fee) | 22.0 Qs | 351.5 Qs | \$1.10 | \$2.01 | Full-Context (cached) |
| OpenAI 95%-discount tier (illustrative) | 95% (1.25x write) | 22.0 Qs | 351.5 Qs | \$0.75 | \$1.34 | Full-Context (cached) |
| OpenAI GPT-4o (legacy) | 50% (no write fee) | 20.6 Qs | 40.7 Qs | \$4.19 | \$1.57 | Mem0 |

*Pricing reference pages checked December 2026: [Anthropic Pricing](https://docs.anthropic.com/en/docs/about-claude/pricing), [Google Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing), and [OpenAI API Pricing](https://openai.com/api/pricing/). Rates evolve; `scripts/simulate_breakeven.py` accepts any custom pricing dict.*

**Important caveat on cache TTL:** Prefix caches expire after a short idle window (typically 5–30 minutes unless refreshed or paid at higher extended-TTL rates). High hit rates therefore assume questions arrive in dense bursts within an active session; sparse queries spaced across days fall back toward the uncached 0% baseline.

![Prefix cache sensitivity across providers](results/prefix_cache_sensitivity.png)
*Mem0 break-even reuse as Full-Context prefix cache hit rate increases, across Anthropic, Google, and OpenAI pricing tiers.*

---

## Replicate Offline (\$0 API Cost)

All 904 measured API calls, answers, and both judgment sets (`judgments.jsonl` and `judgments_gemini.jsonl`) are committed in `results/`. No API key is required to run tests, regenerate charts, or simulate custom workloads:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Run all 14 offline unit and regression tests
pytest -v

# 2. Print reconciled USD/token break-even tables, cross-judge agreement, and regenerate charts
python3 scripts/analyze_break_even.py

# 3. Compare Anthropic, Google, and OpenAI prefix-cache sensitivity (or test a custom workload)
python3 scripts/simulate_breakeven.py --provider all --cache-hit 0.95
python3 scripts/simulate_breakeven.py --provider google --dataset locomo --questions 129 --cache-hit 0.95
```

*(Optional live re-run: install `requirements-live.txt`, set `ANTHROPIC_API_KEY` in `.env`, and run `load_data.py` -> `run_*.py` -> `judge_answers.py`. The original live run cost \$33.84 total.)*

---

## Limitations

- **Small sample size:** `n=3` LoCoMo conversations and `n=5` LongMemEval-S stores for Mem0 (Full-Context and Flat RAG ran 25 LongMemEval-S stores, restricted here to the shared 5 for fairness). LongMemEval-S accuracy is 5 questions total (`4/5` vs. `2/5`), so results are directional rather than statistically powered.
- **Mem0 retrieval-depth bug in saved runs:** `run_mem0.py` passed `limit=8` to match Flat RAG's `TOP_K=8`, but the installed `mem0ai` version ignored `limit` and returned ~20 memories per query during the original live run. `run_mem0.py` now enforces `hits_list[:TOP_K]` defensively for future runs, while the committed September answers reflect the ~20-memory retrieval.
- **Residual construction truncations:** 9 of 305 Mem0 construction sessions hit `max_tokens` (even after raising the ceiling to 8,000) and yielded zero extracted memories; accepted as a documented residual.
- **Simulated caching:** The 0% baseline is directly measured; the 50%–97% curves replay those exact measured token counts under published provider rates rather than live cached API calls.

---

## Repository Structure

```
agent-memory-breakeven/
  scripts/
    config.py                model names, pricing, paths (offline-safe; key checked on live runs only)
    analyze_break_even.py    per-store reconciled USD/token break-even, cross-judge stats, and charts ($0)
    simulate_breakeven.py    multi-provider Prefix Cache sensitivity & what-if CLI ($0)
    cost_logger.py           append-only token/cost/latency logger
    load_data.py             parses LoCoMo and LongMemEval-S into a shared format
    run_full_context.py      Full-Context live runner (paid)
    run_flat_rag.py          Flat RAG live runner (paid)
    run_mem0.py              Mem0 construct/query runner with SDK-level cost instrumentation (paid)
    judge_answers.py         LLM-as-a-judge accuracy scorer (paid)
  tests/
    test_cost_logger.py
    test_analyze_break_even.py
    test_simulate_breakeven.py
  results/                   committed logs, answers, Claude & blind Gemini judgments, and charts
  requirements.txt           lightweight offline analysis + test deps
  requirements-live.txt      optional live-run deps
```

## Licence

MIT. See [LICENSE](LICENSE).

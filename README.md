# Agent Memory Break-Even

This repository measures when paying upfront to build structured agent memory saves money over simpler retrieval baselines. It is the maintenance-plane experiment from my MSc dissertation (*Memory Architectures in AI Agent Systems*, Warwick Business School). Every table, chart, and test runs locally at \$0 API cost on the 904 measured API calls committed in `results/`.

## The Short Answer

Structured agent memory (`Mem0`) pays for itself only when a built store answers enough questions to recover its upfront construction cost. The exact threshold shifts with your baseline and with prefix caching.

- **Low reuse (one question per store, `LongMemEval-S`):** Building `Mem0` loses money. Construction costs \$2.48 per store and requires 7.8 questions to beat `Full-Context` or 41.7 questions to beat `Flat RAG`. Local `Flat RAG` is the cheapest option.
- **High reuse without caching (129 questions per store, `LoCoMo`):** Building `Mem0` pays off. It recovers its \$1.02 build cost after 22.0 questions against uncached `Full-Context` (a 5.9x margin) and after 71.1 questions against `Flat RAG` (a 1.8x margin).
- **High reuse with 90% to 95% prefix caching:** The verdict flips back. When questions arrive within the cache time to live (TTL) window at 95% to 97% hit rates, cached `Full-Context` beats `Mem0` on both cost and accuracy across Anthropic, Google Gemini, and OpenAI's 95%-discount tier.

## How the Experiment Works

Suppose someone hands you a 500-page textbook and asks questions about it. You have three ways to respond:

1. **Read the whole book every time (`Full-Context`):** Do zero prep work upfront. Send the full conversation transcript to the Large Language Model (LLM) on every query. This is cheap for one question and expensive for 100 questions.
2. **Basic local search (`Flat RAG`):** Use Retrieval-Augmented Generation (RAG) with a local embedding model on your machine (\$0 build cost). Retrieve only the top eight matching sessions per question. Query cost drops sharply, though retrieval can miss relevant passages.
3. **Build structured notes first (`Mem0`):** Pay an LLM upfront to read every session and extract organised memories (\$1.02 to \$2.48 per store). Later queries pull a compact set of memories at roughly \$0.003 per question.

The break-even reuse threshold ($N_q^*$) is the number of questions a store must serve before lower per-question costs recover the build spend:

$$N_q^* = \frac{c_B}{c_F - c_S}$$

Here $c_B$ is the upfront construction cost per store, $c_F$ is the baseline per-question cost, and $c_S$ is the structured-memory per-question cost.

## What This Project Tests

1. **Workload sensitivity:** Does one `Mem0` setup pay off on high-reuse conversations (Long Conversational Memory, `LoCoMo`: 129 questions per store) and lose money on single-question histories (Long-Term Interactive Memory Evaluation short split, `LongMemEval-S`: one question per store)?
2. **Baseline sensitivity:** How many extra questions does `Mem0` need to beat local `Flat RAG` compared with `Full-Context`?
3. **Tokens versus dollars:** Does counting raw tokens understate break-even when write-time output tokens cost five times more than read-time input tokens?
4. **Prefix caching across providers:** When providers discount repeated input prefixes by 50% to 95%, does cached `Full-Context` overtake `Mem0`?

## Measured Results (Reconciled on Shared Stores)

All live runs used one fixed model (`claude-sonnet-5`: \$2.00 per million tokens, MTok, for input and \$10.00 per MTok for output) and one local embedder (`multi-qa-MiniLM-L6-cos-v1`) shared by `Flat RAG` and `Mem0`. Every metric is reconciled per store over the exact set of stores completed by all three systems ($n = 3$ `LoCoMo` conversations; $n = 5$ `LongMemEval-S` histories).

Because `claude-sonnet-5` both generated and initially graded the answers, we audited self-grading bias with a second model family. All 195 answers were shuffled, anonymised (system labels and prior scores removed), and re-graded offline by Gemini 4 Neon. The two judges agreed on 182 of 195 items (93.3%, Cohen's $\kappa = 0.853$). No system ranking reversed under either judge.

### 1. `LoCoMo`: High Reuse (129 Questions per Store, 60 Graded per System)

| System | Build Cost / Store | Query Cost / Question | Accuracy (Claude) | Accuracy (Blind Gemini) |
|---|---:|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.04882 (24.1k tok) | 76.7% (46/60) | 80.0% (48/60) |
| Flat RAG | \$0.00 (0.0k tok) | \$0.01682 (8.2k tok) | 56.7% (34/60) | 55.0% (33/60) |
| Mem0 | \$1.02 (378.7k tok) | \$0.00245 (1.0k tok) | 65.0% (39/60) | 66.7% (40/60) |

- **Mem0 versus Full-Context (uncached):** $N_q^* = 22.0$ questions in United States dollars (USD), or 16.4 questions in tokens. Recovered at 129 questions.
- **Mem0 versus Flat RAG:** $N_q^* = 71.1$ questions in USD, or 53.0 questions in tokens. Recovered at 129 questions, by a 1.8x margin rather than 5.9x.

### 2. `LongMemEval-S`: Low Reuse (One Question per Store, Five Graded per System)

| System | Build Cost / Store | Query Cost / Question | Accuracy (Claude) | Accuracy (Blind Gemini) |
|---|---:|---:|---:|---:|
| Full-Context | \$0.00 (0.0k tok) | \$0.31994 (159.3k tok) | 40.0% (2/5) | 40.0% (2/5) |
| Flat RAG | \$0.00 (0.0k tok) | \$0.06281 (31.2k tok) | 40.0% (2/5) | 20.0% (1/5) |
| Mem0 | \$2.48 (909.6k tok) | \$0.00339 (1.5k tok) | 80.0% (4/5) | 80.0% (4/5) |

- **Mem0 versus Full-Context (uncached):** $N_q^* = 7.8$ questions in USD, or 5.8 questions in tokens. Not recovered at one question.
- **Mem0 versus Flat RAG:** $N_q^* = 41.7$ questions in USD, or 30.6 questions in tokens. Not recovered at one question.

**How sensitive are the uncached verdicts to the small sample?** On `LoCoMo` ($n = 3$), `Mem0`'s build cost (\$1.02) would have to rise 5.9x to \$5.98 before it stops beating uncached `Full-Context`. On `LongMemEval-S` ($n = 5$), its build cost (\$2.48) would have to fall 7.8x to \$0.32 before it pays off at one question. Small sample size limits precision, while the direction of both uncached verdicts has a wide margin.

**Why USD break-even sits roughly 35% above token break-even:** `Mem0` construction writes many output tokens at five times the input-token rate, whereas `Full-Context` spends almost exclusively on input tokens. Token-only benchmarks therefore understate construction cost in real dollars.

![Mem0 break-even reuse against Full-Context and Flat RAG](results/break_even_bars.png)
*Mem0 break-even reuse against both baselines compared with each benchmark's real reuse (dashed line).*

![Total cost-quality frontier at real reuse](results/total_cost_quality_frontier.png)
*Total cost per query (amortised build cost plus query cost) against accuracy. On LongMemEval-S (one question per store), amortising the \$2.48 build cost moves Mem0 from cheapest to most expensive.*

## Prefix Caching Can Flip the Verdict

The live runs above did not enable prompt caching (0% cache hit). When prefix caching is enabled, repeated context tokens are billed at 50% to 95% off depending on the provider. Replaying the exact measured `LoCoMo` token counts under Anthropic `claude-sonnet-5` pricing (\$2.00 input, \$2.50 Turn-1 cache write, \$0.20 cache read per MTok) gives the table below:

| Full-Context Cache Hit | Full-Context \$/q | Mem0 \$/q | Mem0 $N_q^*$ | Status at 129 Qs |
|---:|---:|---:|---:|---|
| 0% (measured) | \$0.04882 | \$0.00245 | 22.0 Qs | Recovered |
| 50% | \$0.02715 | \$0.00245 | 41.4 Qs | Recovered |
| 90% | \$0.00981 | \$0.00245 | 138.8 Qs | Borderline (+8%) |
| 95% | \$0.00764 | \$0.00245 | 196.7 Qs | Not recovered |
| 97% | \$0.00677 | \$0.00245 | 236.1 Qs | Not recovered |

At 97% cache hit across 129 `LoCoMo` questions, cached `Full-Context` totals \$0.93 (128 cached turns at \$0.00677 = \$0.87, plus \$0.06 for the Turn-1 cache write). `Mem0` totals \$1.34 and scores lower accuracy (65.0% to 66.7% versus 76.7% to 80.0%). At 90% (138.8 versus 129), the 8% gap is too thin to call cleanly at $n = 3$. The clear flip occurs at 95% to 97%.

### Multi-Provider Comparison (`LoCoMo`, 129 Questions, 95% Prefix Cache)

Re-pricing the same measured token counts under Anthropic, Google Gemini, and OpenAI rates shows that modern 90% to 95% cache discounts drive the flip across providers. Legacy 50% caching does not flip it.

| Provider Preset | Cache Discount | 0% $N_q^*$ | 95% $N_q^*$ | Cached FC Total | Mem0 Total | Cheapest |
|---|---:|---:|---:|---:|---:|---|
| Anthropic Claude Sonnet 5 | 90% (1.25x write) | 22.0 Qs | 196.7 Qs | \$1.04 | \$1.34 | Full-Context (cached) |
| Google Gemini 4 Neon | 95% (no write fee) | 22.0 Qs | 351.5 Qs | \$1.10 | \$2.01 | Full-Context (cached) |
| OpenAI 95%-discount tier (illustrative) | 95% (1.25x write) | 22.0 Qs | 351.5 Qs | \$0.75 | \$1.34 | Full-Context (cached) |
| OpenAI GPT-4o (legacy) | 50% (no write fee) | 20.6 Qs | 40.7 Qs | \$4.19 | \$1.57 | Mem0 |

*Pricing pages checked 19 December 2026: [Anthropic Pricing](https://docs.anthropic.com/en/docs/about-claude/pricing), [Google Gemini API Pricing](https://ai.google.dev/gemini-api/docs/pricing), and [OpenAI API Pricing](https://openai.com/api/pricing/). Rates change over time; `scripts/simulate_breakeven.py` accepts any custom pricing dictionary.*

**Cache TTL caveat:** Prefix caches expire after a short idle window, typically 5 min to 30 min unless refreshed or billed at higher extended-TTL tiers. High hit rates therefore assume questions arrive in dense bursts during an active session. Queries spaced across days fall back towards the 0% uncached baseline.

![Prefix cache sensitivity across providers](results/prefix_cache_sensitivity.png)
*Mem0 break-even reuse as Full-Context prefix cache hit rate rises, across Anthropic, Google, and OpenAI pricing tiers.*

## Getting Started (\$0 Offline Replication)

All 904 measured API calls, model answers, and both judgment files (`judgments.jsonl` and `judgments_gemini.jsonl`) sit in `results/`. You need Python 3.10 or later and no API key.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 1. Run all 14 offline unit and regression tests
pytest -v

# 2. Print reconciled USD/token tables, cross-judge agreement, and regenerate charts
python3 scripts/analyze_break_even.py

# 3. Compare Anthropic, Google, and OpenAI cache sensitivity, or run a custom query
python3 scripts/simulate_breakeven.py --provider all --cache-hit 0.95
python3 scripts/simulate_breakeven.py --provider google --dataset locomo --questions 129 --cache-hit 0.95
```

### Optional: Re-Running Paid Live API Calls

Only follow this if you intend to pay for fresh API runs. The original live run cost \$33.84 in Anthropic spend. Install `pip install -r requirements-live.txt`, set `ANTHROPIC_API_KEY` in `.env`, download the two datasets into `data/`, and run `load_data.py`, `run_full_context.py`, `run_flat_rag.py`, `run_mem0.py`, and `judge_answers.py` in order.

## Trade-Offs and Limitations

- **Small sample size:** `Mem0` ran on three `LoCoMo` conversations and five `LongMemEval-S` stores (`Full-Context` and `Flat RAG` ran 25 `LongMemEval-S` stores, restricted here to the shared five for fairness). `LongMemEval-S` accuracy rests on five questions (4/5 versus 2/5), so treat accuracy figures as directional.
- **Mem0 retrieval-depth bug in committed answers:** `run_mem0.py` passed `limit=8` to match `Flat RAG`'s `TOP_K=8`, yet the installed `mem0ai` release ignored `limit` and returned roughly 20 memories per query during the live run. `run_mem0.py` now slices `hits_list[:TOP_K]` defensively for future runs, while the committed answers reflect the 20-memory retrieval.
- **Residual construction truncations:** Nine of 305 `Mem0` construction sessions hit `max_tokens` even at an 8,000-token ceiling and returned zero extracted memories. Those nine sessions remain as a documented residual.
- **Simulated caching:** The 0% baseline is measured directly. The 50% to 97% curves replay those measured token counts under published provider rates rather than live cached calls.
- **Non-goals:** This project prices construction and inference tokens only. Storage fees, vector-index hosting, deletion lineage, and latency guarantees sit outside its scope.

## Repository Structure

```
agent-memory-breakeven/
  scripts/
    config.py                model names, pricing, paths (offline-safe; key checked on live runs only)
    analyze_break_even.py    per-store reconciled USD/token analysis, cross-judge stats, charts ($0)
    simulate_breakeven.py    multi-provider prefix-cache simulator and command-line interface ($0)
    cost_logger.py           append-only token, cost, and latency logger
    load_data.py             parses LoCoMo and LongMemEval-S into a shared schema
    run_full_context.py      Full-Context live runner (paid)
    run_flat_rag.py          Flat RAG live runner (paid)
    run_mem0.py              Mem0 construct/query runner with SDK-level cost logging (paid)
    judge_answers.py         LLM-as-a-judge accuracy scorer (paid)
  tests/
    test_cost_logger.py
    test_analyze_break_even.py
    test_simulate_breakeven.py
  results/                   committed logs, answers, Claude and blind Gemini judgments, charts
  requirements.txt           lightweight offline analysis and test dependencies
  requirements-live.txt      optional live-run dependencies
```

## Licence

MIT. See [the licence file](LICENSE).

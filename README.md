# Break-Even Harness

An empirical test of a specific claim from my MSc dissertation: that whether structured agent memory is worth its cost depends on the workload, not the architecture.

## What this is

My dissertation, *Memory Architectures in AI Agent Systems* (Warwick Business School), reviewed the literature on agent memory and argued something counterintuitive at its core: structured, self-evolving memory does not remove the cost of memory, it relocates it, from the geometry of retrieval onto the compute of maintenance. Section 3.5 built a break-even model from Liao et al.'s (2026) same-protocol reanalysis of five memory systems, and found that one widely cited system, A-Mem, does not actually save money once construction cost is properly measured against a common baseline. The finding that made the argument was not "structured memory is expensive", it was "whether structured memory pays for itself depends entirely on how often the resulting store gets queried".

That argument was built entirely from other people's numbers. This project tests it with my own.

Three systems, one fixed model backbone, two published benchmarks, real measured cost for every single call. The question this harness answers is not "which memory system is best", it is "under what conditions does a structured memory system actually earn back what it cost to build".

## Findings at a glance

| Dataset | Real reuse per store | Mem0 break-even (N_q*) | Verdict |
|---|---|---|---|
| LoCoMo | 129 questions | 21.7 questions | Construction cost recovered |
| LongMemEval-S | 1 question | 7.6 questions | Construction cost not recovered |

Same architecture, same construction logic, opposite economic verdict, purely a function of how often the store actually gets asked something. That is the dissertation's central claim, replicated on independently collected data.

## Why these particular choices

**Two datasets, not one.** The dissertation's break-even chapter draws specifically on LoCoMo (Maharana et al., 2024) and LongMemEval-S (Wu et al., 2024), because Liao et al.'s reanalysis uses exactly this pair to show that break-even inverts between a high-reuse conversational workload and a single-question workload. Testing with only one dataset would let this harness reproduce a break-even number, but not the actual claim, which is that the number flips depending on the workload. Both were needed, or the project would be testing a weaker version of the dissertation than the dissertation itself argues.

**Claude Sonnet 5, fixed, throughout.** Every generation call, every judge call, across all three systems, uses the same model. This mirrors the "same-protocol" principle that makes Liao et al.'s reanalysis meaningful in the first place: A-Mem's negative result only exists because the comparison held the backbone constant. Letting each system use whatever model happened to be convenient would have made any cost comparison uninterpretable. One consequence worth stating plainly: the same model also serves as the accuracy judge, which is a known source of self-grading bias in LLM-as-judge setups. It is flagged below rather than hidden.

**Session-level chunking for the Flat RAG baseline**, not fixed-size windows. This decision is grounded directly in the dissertation's own text, specifically Rec 15645 in section 3.6, which reproduces a published comparison under matched retrieval depth and token budget and finds naive retrieval performs comparably to structured memory once that matching is done properly. Sessions are the same unit Mem0 constructs memories from during ingestion, so keeping Flat RAG's retrieval at session granularity is what makes a fair comparison between the two possible at all. Fixed-size windows would have decoupled the two systems' retrieval units and reopened exactly the confound that finding warns about.

**Sample sizes of n=3 (LoCoMo conversations) and n=5 (LongMemEval-S stores) for Mem0**, considerably smaller than would be ideal. This was not the original plan, it was a real budget constraint discovered mid-build (see below), and it is the single largest limitation on this project's statistical confidence. It is not hidden anywhere in this document.

## Architecture

Three systems, run through identical infrastructure so their costs sit on the same footing:

- **Full-Context**, the simplest baseline. The entire conversation transcript goes into context on every query. No construction step, no retrieval risk, just whatever a model with unlimited context and no memory system at all would do.
- **Flat RAG**, a naive retrieval baseline. Each session is embedded locally (sentence-transformers, `multi-qa-MiniLM-L6-cos-v1`, the same model Mem0 uses as its embedder, so any accuracy difference between the two systems comes from the memory logic rather than different embeddings), and the top eight sessions by cosine similarity go into context per query.
- **Mem0**, the structured, self-evolving system this whole project is really about. Sessions are ingested one at a time, and Mem0's own internal LLM calls extract, link and reconcile memories, exactly the "reasoning at storage time" cost the dissertation's maintenance plane describes.

A shared, append-only cost logger (`cost_logger.py`) records every model call across all three systems: tokens, latency, cost in USD, computed from Anthropic's published per-token pricing rather than estimated. The log is deliberately never overwritten, only appended to, so it remains an honest record of every attempt ever made, including the ones that later turned out to be wrong. That design choice mattered more than expected (see the reconciliation bug below).

The one genuinely tricky piece of engineering: Mem0's own `add()` method does not return token usage, and its configuration exposes no way to disable adaptive thinking on its internal Anthropic calls the way this project could for its own calls. Since construction cost is the entire point of this project, estimating it from the outside was not good enough. The fix was to patch the Anthropic SDK's `Messages.create` method at the class level, so that every call passing through it, whether made directly by this harness or internally by Mem0's own LLM provider, gets logged with real measured usage regardless of what Mem0 chooses to report back. This is the only way a genuine `c_B` for Mem0 was obtainable rather than a guess.

## Building this: what broke and what it taught us

Nothing about this project went smoothly on the first attempt, and the failures turned out to be as informative as the results. In roughly the order they happened:

**Answers silently cut off mid-word.** The first full run of the Full-Context baseline produced a handful of answers that stopped mid-sentence, well under the token limit set for them. The cause was Claude 5 models having adaptive thinking enabled by default, with thinking tokens drawn from the same `max_tokens` ceiling as the visible answer. A genuinely reasoning-heavy question could spend most of its budget on invisible reasoning before the model even started the visible answer, then get cut off. The fix was to explicitly disable thinking for every generation call in the harness, both for predictable answers and for keeping token accounting comparable across systems.

**Flat RAG's retrieval was too shallow to be a fair comparison.** An early version retrieved only the top three sessions per query. Against stores of nineteen to fifty-three sessions, that was under sixteen per cent coverage on every single query, and it showed: Flat RAG answered "I don't know" on forty-one per cent of questions, against Full-Context's fifteen per cent. Raising retrieval depth to eight sessions brought that down to twenty-seven per cent, a real improvement, not noise, though still not a fully matched comparison against Mem0 (see below).

**A billing wall, hit more than once.** Running out of Anthropic credit partway through a long batch initially meant losing everything already completed, since the original scripts had no resumability. Every script in this harness was rewritten to be resumable: check what has already been done, skip it, and only spend money on what remains. This turned what could have been repeated, expensive restarts into cheap continuations.

**Mem0's own internal calls hit the same thinking-truncation bug, invisibly.** Because construction cost is measured by patching the Anthropic SDK directly, the same warning mechanism built for this harness's own calls caught Mem0's internal extraction calls failing the same way, silently returning zero extracted memories for a truncated session. The token ceiling on Mem0's internal calls was raised twice, from 4,000 to 8,000, and a small residual, nine of three hundred and five sessions, was accepted as a documented limitation rather than chased to zero. Diminishing returns on a fixed budget.

**The cost estimate for Mem0 construction was wrong by roughly five times.** The original estimate assumed cost scaled with total content volume. It does not. Mem0 processes one session per call, and every call pays its own overhead regardless of session length, so cost scales with the *number* of write operations, not the amount of text. LongMemEval-S needs forty-five to fifty-three sessions per store, so all twenty-five stores would have meant well over a thousand separate calls, and a construction bill several times larger than planned. This is, in its own right, a small empirical confirmation of the dissertation's own maintenance-plane argument: the cost that matters is the number of write operations, and that is easy to underestimate from the outside. The practical consequence was capping Mem0's LongMemEval-S sample at five stores rather than the originally planned twenty-five, chosen to include the store already partway constructed so that spend was not wasted.

**Two library-level API mismatches.** Mem0's `search()` method rejected `user_id` as a direct keyword argument in the installed version, wanting it wrapped in `filters={}` instead, a change that failed loudly and cost nothing to catch. Less resolved: `search()` consistently returned twenty memories per query regardless of the `limit=8` passed to it, a documented parameter that simply was not being honoured, matching a broader pattern of open issues in Mem0's own repository around inconsistent `search()` behaviour. This was not chased further given the cost of debugging a live paid endpoint, and is reported here as exactly what it is: Mem0 retrieved roughly two and a half times the context Flat RAG did per query, which is a real, acknowledged asymmetry in the headline comparison rather than a clean, matched one.

**A reconciliation bug found on final review, not by accident.** The append-only cost log correctly preserves every historical attempt, which is the right design for an honest spending record, but a naive average over every logged call for a given system silently blends invalidated data back in: the discarded three-session retrieval depth, the pre-fix truncated attempts, retried construction sessions. For Flat RAG specifically, this understated its true per-query cost by about thirty-one per cent. The final analysis script reconciles against the actual valid answer and construction sets before computing anything, and the corrected numbers below reflect that fix. Every break-even verdict held after correcting it, the underlying finding was never an artefact of the bug, but the exact figures were.

## Results

Costs below are per query, reconciled against the final valid answer sets (see above), not raw log averages. Full-Context is the comparator (`c_F`) throughout, matching the dissertation's own primary framing.

### LoCoMo (real reuse: 129 questions per conversation, averaged across the three sampled conversations)

| System | Per-query cost | Construction cost per store | Accuracy | Break-even N_q* |
|---|---|---|---|---|
| Full-Context | $0.04954 | none | 76.7% | not applicable |
| Flat RAG | $0.01682 | $0 | 56.7% | 0 (always recovered) |
| Mem0 | $0.00245 | $1.02 | 65.0% | 21.7, recovered |

### LongMemEval-S (real reuse: 1 question per history, by the benchmark's own design)

| System | Per-query cost | Construction cost per store | Accuracy | Break-even N_q* |
|---|---|---|---|---|
| Full-Context | $0.32787 | none | 40.0% | not applicable |
| Flat RAG | $0.06428 | $0 | 40.0% | 0 (always recovered) |
| Mem0 | $0.00339 | $2.48 | 80.0% | 7.6, not recovered |

Three charts sit in `results/`, embedded below.

### Cost-quality frontier, generation cost only

![Cost-quality frontier, per-query generation cost against accuracy](results/cost_quality_frontier.png)

Per-query generation cost against accuracy. This is the chart that makes Mem0 look unambiguously best on LongMemEval-S, cheapest point on the plot and the highest accuracy.

### Cost-quality frontier, construction amortised at real reuse

![Total cost-quality frontier, construction cost amortised over the real reuse level each benchmark provides](results/total_cost_quality_frontier.png)

The same comparison with construction cost properly amortised over the real reuse level each benchmark provides, matching the dissertation's Figure 3.4 definition exactly ("construction plus inference tokens at the reuse level each benchmark provides"). Mem0's point moves from the cheapest position on the chart to the most expensive, without its accuracy changing at all. Nothing about the system is different between these two images, only what got counted. That is the relocation thesis, visible in two pictures of the same data.

### Break-even reuse against real workload reuse

![Break-even N_q* against the real reuse level each benchmark provides](results/break_even_bars.png)

Directly comparable to the dissertation's Figure 3.2.

A genuine, if small, dominance finding worth naming: on LoCoMo, Flat RAG is Pareto-dominated by Mem0, which beats it on both cost and accuracy simultaneously. And on LongMemEval-S, Full-Context and Flat RAG tie exactly on accuracy while Full-Context costs more than five times as much per query, the same shape as the dissertation's own "FullText dominated by Naive RAG" finding, different pairing, same pattern.

## What this confirms, and where it does not match the dissertation exactly

The central claim replicated cleanly: break-even is a property of the workload, not the architecture. The same Mem0 construction logic, tested on two different benchmarks, produced opposite economic verdicts, exactly as the dissertation's decision framework predicts.

Where this diverges from the dissertation's own headline result, and it is worth being precise rather than overclaiming: A-Mem's reported economics in the dissertation showed a *negative* break-even, its own per-question cost actually exceeding the full-context baseline outright, so no finite break-even existed at all. Mem0 in this harness never did that. Its cost-reduction ratio `r` stayed positive and high, ninety-five to ninety-nine per cent, in both conditions. What this project found is milder than that: a *finite* break-even point that the real workload simply does not reach on LongMemEval-S, not a system whose economics are broken in absolute terms. A real result, just not the identical failure mode the dissertation reports for a different system.

## Limitations

Stated plainly, not buried:

- Small samples. Three LoCoMo conversations, five LongMemEval-S stores for Mem0 specifically (Full-Context and Flat RAG were tested against the full twenty-five, but only the shared five are used in the three-way comparison, for fairness). This is directional, portfolio-scale evidence, not a statistically powered replication.
- Mem0 retrieved roughly twenty memories per query against Flat RAG's fixed eight, an unresolved library-level parameter mismatch rather than a deliberate methodological choice. Any accuracy advantage Mem0 shows over Flat RAG is confounded by this, not cleanly attributable to better memory representation alone.
- The same model, Claude Sonnet 5, both generated every answer and judged every answer's correctness. Self-grading is a known source of bias in LLM-as-judge methodology, and no independent judge model was used.
- A different backbone model than the dissertation's own analysis, which used GPT-4.1-mini via Liao et al.'s reanalysis. This project tests whether the dissertation's *claim* holds under an independent protocol, it does not attempt to reproduce Liao et al.'s exact reported figures.
- Nine of three hundred and five Mem0 construction sessions never yielded extracted memories, despite two rounds of raising the token ceiling. Accepted as a small, quantified residual rather than pursued to zero.

## Cost of reproducing this

Approximately $32.85 in Anthropic API spend, across every stage. This project was built and run on a genuinely constrained budget, and that constraint shaped real decisions along the way, most visibly the Mem0 sample size. The breakdown:

| Stage | Cost |
|---|---|
| Full-Context (85 real queries, both datasets) | $13.65 |
| Flat RAG (85 real queries, both datasets) | $2.62 |
| Mem0 construction (305 sessions, both datasets) | $16.26 |
| Mem0 queries (65 real queries) | $0.16 |
| LLM-judged accuracy (195 judgments) | $0.16 |

Full-Context and Mem0 construction account for nearly all of it. Anyone reproducing this on a similarly tight budget should expect the same two line items to dominate.

## Repository structure

```
break-even-harness/
  scripts/
    config.py                model, pricing, path configuration, single source of truth
    cost_logger.py            append-only cost/token/latency log every system writes through
    load_data.py               parses LoCoMo and LongMemEval-S into a common format
    run_full_context.py        Full-Context baseline
    run_flat_rag.py            Flat RAG baseline, session-level chunking
    run_mem0.py                 Mem0 construction and query phases, with SDK-level cost patching
    judge_answers.py           LLM-judged accuracy across all three systems
    analyze_break_even.py      the actual break-even analysis, reconciled cost aggregation, charts
  tests/
    conftest.py
    test_cost_logger.py         unit tests for the cost calculation itself
  data/                         downloaded datasets, gitignored (see below)
  results/                      cost log, answers, judgments, generated charts
  .env                          holds ANTHROPIC_API_KEY, gitignored
  .gitignore
  README.md
```

`results/processed_locomo.json` and `results/processed_longmemeval.json` are gitignored deliberately: they contain full copied transcripts from third-party licensed datasets (LoCoMo is CC BY-NC 4.0), and redistributing them is not this project's place. Everything else in `results/`, the cost log, answers, judgments and charts, is this project's own generated output and is committed.

## Reproducing this

```
python3 -m venv venv
source venv/bin/activate
pip install mem0ai chromadb sentence-transformers anthropic python-dotenv pandas matplotlib pytest
```

Download the datasets:

```
git clone --depth 1 https://github.com/snap-research/locomo.git data/locomo_raw
mkdir -p data/longmemeval
curl -L -o data/longmemeval/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
```

Set `ANTHROPIC_API_KEY` in `.env`, then run the pipeline in order:

```
python3 scripts/load_data.py
python3 scripts/run_full_context.py
python3 scripts/run_flat_rag.py
python3 scripts/run_mem0.py construct
python3 scripts/run_mem0.py query
python3 scripts/judge_answers.py
python3 scripts/analyze_break_even.py
```

Every script beyond `load_data.py` is resumable. If a run is interrupted by a billing limit or anything else, simply run the same command again, it will skip whatever already succeeded and only pay for what remains.

## Background and where this sits

This project applies and tests ideas from my MSc dissertation, *Memory Architectures in AI Agent Systems* (Warwick Business School), a systematic literature review of agent memory architectures whose central contribution was a three-plane framework, representation, maintenance and integrity, and a break-even model for when structured memory is actually worth its cost. That model was built from other researchers' reported figures. This project is the first of four planned tests of the dissertation's own future-work section, applying its framework to independently collected data rather than citing it.

It is a sibling project to Award Value, a three-subagent flight-rewards evaluator that implements the same dissertation's representation, maintenance and integrity planes as a working system, and to two further projects still to come: a combined Ghost Memory and Autocatalytic Drift build testing the dissertation's erasure-lineage and error-propagation claims, and a separate N* crowding verification testing its embedding-geometry derivation.

## Licence

MIT. See LICENSE.

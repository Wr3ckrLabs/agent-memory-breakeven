"""
judge_answers.py - LLM-judged accuracy for every system's answers, matching the
dissertation's own methodology (Figure 3.4: "LLM-judged accuracy (%)").

Scores every system on the SAME shared question set for a fair comparison:
LoCoMo (60 questions, all three systems already share this) and LongMemEval-S
restricted to the 5 stores Mem0 was budget-capped to. Full-Context and Flat
RAG's other 20 LongMemEval-S stores aren't judged here, no benefit to the
three-way comparison, costs money for nothing, can be added later if wanted.
"""
import json

from anthropic import Anthropic

from config import JUDGE_MODEL, RESULTS_DIR, THINKING_CONFIG, require_anthropic_api_key
from cost_logger import Timer, log_call

client = Anthropic(api_key=require_anthropic_api_key())

SYSTEM_PROMPT = (
    "You are grading whether a candidate answer correctly answers a question, "
    "given a reference answer. Minor phrasing or formatting differences don't "
    "matter, only whether the factual content matches. Respond with ONLY a JSON "
    "object, no other text: {\"correct\": true or false, \"reasoning\": \"one "
    "short sentence\"}"
)

ANSWER_FILES = {
    "full_context": RESULTS_DIR / "answers_full_context.jsonl",
    "flat_rag": RESULTS_DIR / "answers_flat_rag.jsonl",
    "mem0": RESULTS_DIR / "answers_mem0.jsonl",
}

JUDGMENTS_PATH = RESULTS_DIR / "judgments.jsonl"


def judge(question, reference_answer, model_answer):
    with Timer() as t:
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=200,
            thinking=THINKING_CONFIG,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": (
                f"Question: {question}\n"
                f"Reference answer: {reference_answer}\n"
                f"Candidate answer: {model_answer}"
            )}],
        )
    text = "".join(b.text for b in response.content if b.type == "text")
    try:
        parsed = json.loads(text)
        correct = bool(parsed["correct"])
        reasoning = parsed.get("reasoning", "")
    except Exception:
        correct = None  # unparseable, flagged rather than silently guessed
        reasoning = f"UNPARSEABLE: {text[:200]}"
    return correct, reasoning, response.usage, t.ms, response.stop_reason


def load_existing_judgments():
    if not JUDGMENTS_PATH.exists():
        return set()
    done = set()
    for line in JUDGMENTS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add((rec["system"], rec["dataset"], rec["store_id"], rec["question"]))
    return done


def main():
    already_done = load_existing_judgments()
    print(f"Resuming, {len(already_done)} judgment(s) already made.\n")

    mem0_rows = [json.loads(l) for l in ANSWER_FILES["mem0"].read_text().splitlines() if l.strip()]
    mem0_longmemeval_stores = {r["store_id"] for r in mem0_rows if r["dataset"] == "longmemeval_s"}

    with open(JUDGMENTS_PATH, "a") as out:
        for system, path in ANSWER_FILES.items():
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            for r in rows:
                if r["dataset"] == "longmemeval_s" and r["store_id"] not in mem0_longmemeval_stores:
                    continue

                key = (system, r["dataset"], r["store_id"], r["question"])
                if key in already_done:
                    continue

                try:
                    correct, reasoning, usage, latency_ms, stop_reason = judge(
                        r["question"], r["reference_answer"], r["model_answer"]
                    )
                except Exception as e:
                    print(f"  FAILED [{system}/{r['store_id']}]: {e}")
                    continue

                if stop_reason == "max_tokens":
                    print(f"  WARNING max_tokens hit [{system}/{r['store_id']}]")

                log_call(
                    system=system,
                    dataset=r["dataset"],
                    phase="judge",
                    model=JUDGE_MODEL,
                    usage=usage,
                    latency_ms=latency_ms,
                    store_id=r["store_id"],
                    stop_reason=stop_reason,
                )
                out.write(json.dumps({
                    "system": system,
                    "dataset": r["dataset"],
                    "store_id": r["store_id"],
                    "question": r["question"],
                    "correct": correct,
                    "reasoning": reasoning,
                }) + "\n")
                already_done.add(key)
                print(f"  [{system}/{r['dataset']}/{r['store_id']}] correct={correct}")

    print(f"\nDone. Judgments written to {JUDGMENTS_PATH}")


if __name__ == "__main__":
    main()

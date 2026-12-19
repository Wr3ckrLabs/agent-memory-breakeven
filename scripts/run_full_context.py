"""
run_full_context.py - the Full-Context baseline: no store, no construction cost,
just the whole conversation transcript stuffed into context on every query.

This is deliberately the simplest system. It pays c_F, the per-question inference
cost every other system in this harness gets compared against.

Resumable: if interrupted (billing, network, whatever), re-running this script
skips any (dataset, store_id, question) already answered rather than re-paying
for calls you've already made.
"""
import json
import random

from anthropic import Anthropic

from config import MODEL, RESULTS_DIR, THINKING_CONFIG, require_anthropic_api_key
from cost_logger import Timer, log_call

random.seed(42)

LOCOMO_QUERY_SAMPLE_SIZE = 20  # of the ~130-200 questions per conversation, not all of them

SYSTEM_PROMPT = (
    "Answer the question using only information from the conversation below. "
    "If the conversation doesn't contain the answer, say \"I don't know\" rather "
    "than guessing. Keep your answer short and direct."
)

client = Anthropic(api_key=require_anthropic_api_key())

ANSWERS_PATH = RESULTS_DIR / "answers_full_context.jsonl"


def ask(transcript, question):
    with Timer() as t:
        response = client.messages.create(
            model=MODEL,
            max_tokens=500,
            thinking=THINKING_CONFIG,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"{transcript}\n\nQuestion: {question}"}],
        )
    answer = "".join(block.text for block in response.content if block.type == "text")
    return answer, response.usage, t.ms, response.stop_reason


def load_existing_answers():
    if not ANSWERS_PATH.exists():
        return set()
    done = set()
    for line in ANSWERS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add((rec["dataset"], rec["store_id"], rec["question"]))
    return done


def run_dataset(path, dataset_name, already_done, sample_size=None):
    stores = json.loads(path.read_text())
    with open(ANSWERS_PATH, "a") as out:
        for store in stores:
            qa_pairs = store["qa_pairs"]
            if sample_size:
                qa_pairs = random.sample(qa_pairs, min(sample_size, len(qa_pairs)))

            for qa in qa_pairs:
                key = (dataset_name, store["id"], qa["question"])
                if key in already_done:
                    continue

                try:
                    answer, usage, latency_ms, stop_reason = ask(store["transcript"], qa["question"])
                except Exception as e:
                    print(f"  FAILED [{store['id']}]: {e}")
                    continue

                if stop_reason == "max_tokens":
                    print(f"  WARNING truncated at max_tokens [{store['id']}]: {qa['question'][:50]}")

                log_call(
                    system="full_context",
                    dataset=dataset_name,
                    phase="generation",
                    model=MODEL,
                    usage=usage,
                    latency_ms=latency_ms,
                    store_id=store["id"],
                    stop_reason=stop_reason,
                )
                out.write(json.dumps({
                    "system": "full_context",
                    "dataset": dataset_name,
                    "store_id": store["id"],
                    "question": qa["question"],
                    "reference_answer": qa["answer"],
                    "model_answer": answer,
                    "stop_reason": stop_reason,
                }) + "\n")
                already_done.add(key)
                print(f"  [{dataset_name}/{store['id']}] {qa['question'][:60]}...")


def main():
    already_done = load_existing_answers()
    print(f"Resuming, {len(already_done)} question(s) already answered in a previous run.\n")

    print("Full-Context baseline: LoCoMo")
    run_dataset(RESULTS_DIR / "processed_locomo.json", "locomo", already_done, sample_size=LOCOMO_QUERY_SAMPLE_SIZE)

    print("\nFull-Context baseline: LongMemEval-S")
    run_dataset(RESULTS_DIR / "processed_longmemeval.json", "longmemeval_s", already_done)

    print(f"\nDone. Answers written to {ANSWERS_PATH}")


if __name__ == "__main__":
    main()

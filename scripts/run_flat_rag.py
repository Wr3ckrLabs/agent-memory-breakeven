"""
run_flat_rag.py - the Flat/Naive RAG baseline: embed each session as a chunk,
retrieve the top-k most similar chunks by cosine similarity, answer from those.

Chunking is session-level, not fixed-window, deliberately: the dissertation's own
evidence (Rec 15645, Sec 3.6) is that naive retrieval performs comparably to
structured memory once retrieval depth and token budget are matched. Keeping the
retrieval unit at session granularity, the same granularity Mem0 constructs memories
from, is what makes that matched comparison possible. Fixed-window chunking would
decouple the two systems' retrieval units and reopen the confound Rec 15645 flags.

No API cost to construct, embeddings run locally via sentence-transformers.
"""
import json
import random

import numpy as np
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

from config import MODEL, EMBED_MODEL, RESULTS_DIR, THINKING_CONFIG, require_anthropic_api_key
from cost_logger import Timer, log_call

random.seed(42)

LOCOMO_QUERY_SAMPLE_SIZE = 20
TOP_K = 8

SYSTEM_PROMPT = (
    "Answer the question using only the retrieved conversation excerpts below. "
    "If they don't contain the answer, say \"I don't know\" rather than guessing. "
    "Keep your answer short and direct."
)

client = Anthropic(api_key=require_anthropic_api_key())
embedder = SentenceTransformer(EMBED_MODEL)  # downloads once, cached locally after

ANSWERS_PATH = RESULTS_DIR / "answers_flat_rag.jsonl"

ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0}


def chunk_by_session(store):
    chunks = []
    for s in store["sessions"]:
        lines = [f"--- {s['session_id']} ({s['date']}) ---"]
        for t in s["turns"]:
            lines.append(f"{t['speaker']}: {t['text']}")
        chunks.append("\n".join(lines))
    return chunks


def build_index(store):
    with Timer() as t:
        chunks = chunk_by_session(store)
        embeddings = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    log_call(
        system="flat_rag",
        dataset=store["dataset"],
        phase="construction",
        model=f"local:{EMBED_MODEL}",
        usage=ZERO_USAGE,
        latency_ms=t.ms,
        store_id=store["id"],
        n_chunks=len(chunks),
    )
    return chunks, embeddings


def retrieve(question, chunks, embeddings, k=TOP_K):
    q_emb = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
    scores = embeddings @ q_emb
    top_idx = np.argsort(-scores)[:k]
    return [chunks[i] for i in top_idx]


def ask(retrieved_chunks, question):
    context = "\n\n".join(retrieved_chunks)
    with Timer() as t:
        response = client.messages.create(
            model=MODEL,
            max_tokens=500,
            thinking=THINKING_CONFIG,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"{context}\n\nQuestion: {question}"}],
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
            chunks, embeddings = build_index(store)

            qa_pairs = store["qa_pairs"]
            if sample_size:
                qa_pairs = random.sample(qa_pairs, min(sample_size, len(qa_pairs)))

            for qa in qa_pairs:
                key = (dataset_name, store["id"], qa["question"])
                if key in already_done:
                    continue

                retrieved = retrieve(qa["question"], chunks, embeddings)
                try:
                    answer, usage, latency_ms, stop_reason = ask(retrieved, qa["question"])
                except Exception as e:
                    print(f"  FAILED [{store['id']}]: {e}")
                    continue

                if stop_reason == "max_tokens":
                    print(f"  WARNING truncated at max_tokens [{store['id']}]: {qa['question'][:50]}")

                log_call(
                    system="flat_rag",
                    dataset=dataset_name,
                    phase="generation",
                    model=MODEL,
                    usage=usage,
                    latency_ms=latency_ms,
                    store_id=store["id"],
                    stop_reason=stop_reason,
                    n_chunks_retrieved=len(retrieved),
                    n_chunks_total=len(chunks),
                )
                out.write(json.dumps({
                    "system": "flat_rag",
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

    print("Flat RAG: LoCoMo")
    run_dataset(RESULTS_DIR / "processed_locomo.json", "locomo", already_done, sample_size=LOCOMO_QUERY_SAMPLE_SIZE)

    print("\nFlat RAG: LongMemEval-S")
    run_dataset(RESULTS_DIR / "processed_longmemeval.json", "longmemeval_s", already_done)

    print(f"\nDone. Answers written to {ANSWERS_PATH}")


if __name__ == "__main__":
    main()

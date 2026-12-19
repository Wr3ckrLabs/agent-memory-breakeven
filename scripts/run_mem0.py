"""
run_mem0.py - the structured/evolving memory system: Mem0 extracts and links
memories via its own internal LLM calls at write time (construction cost c_B),
then answers queries from retrieved memories rather than raw transcript (c_S).

Mem0's own add() doesn't return token usage, and its config doesn't expose a way
to disable adaptive thinking on its internal Anthropic calls the way we can on our
own. So this script patches the Anthropic SDK's Messages.create at the class
level: every call through it, ours or Mem0's internal ones, gets logged with real
measured usage, and flagged if it hits max_tokens. This is the only way to get a
real c_B for Mem0 instead of an estimate.

Two phases, run separately on purpose. Mem0 is the least controllable system in
this harness, checkpoint after construction (inspect mem0_construction_log.jsonl
and the cost log) before spending on the query phase.

    python3 scripts/run_mem0.py construct
    python3 scripts/run_mem0.py query

Construction is NOT resumable/idempotent the way query is, if you need to redo
it, delete results/chroma_db_mem0/ first or Mem0 may double up or no-op against
what's already stored rather than cleanly rebuilding.
"""
import sys
import json
import random

from anthropic import Anthropic
from mem0 import Memory

from config import MODEL, EMBED_MODEL, RESULTS_DIR, THINKING_CONFIG, require_anthropic_api_key
from cost_logger import Timer, log_call

random.seed(42)

LOCOMO_QUERY_SAMPLE_SIZE = 20
TOP_K = 8  # matched against Flat RAG's retrieval depth, same principle, Rec 15645

# Budget cap: Mem0's construction cost scales with number of calls (one per
# session), not total content volume, LongMemEval-S needs ~45-53 sessions per
# store, so all 25 stores is 1,100+ calls, well beyond what this project's budget
# allows. Capped here; the final three-way comparison restricts to this same
# subset across all systems for a fair comparison, Full-Context and Flat RAG's
# answers for the other 20 stores aren't discarded, just not used in that
# comparison.
MEM0_LONGMEMEVAL_N_STORES = 5

SYSTEM_PROMPT = (
    "Answer the question using only the retrieved memories below. "
    "If they don't contain the answer, say \"I don't know\" rather than guessing. "
    "Keep your answer short and direct."
)

CHROMA_PATH = str(RESULTS_DIR / "chroma_db_mem0")
CONSTRUCTION_LOG_PATH = RESULTS_DIR / "mem0_construction_log.jsonl"
ANSWERS_PATH = RESULTS_DIR / "answers_mem0.jsonl"

client = Anthropic(api_key=require_anthropic_api_key())

# --- transparent instrumentation ---
# Patch at the class level so it catches every call through this class, ours and
# whatever internal client Mem0's "anthropic" LLM provider creates, not just calls
# we make directly. A global context dict tells the patch what to tag each call
# with, set right before each memory.add() / client.messages.create() call below.
_current_context = {"phase": "unknown", "dataset": "unknown", "store_id": "unknown"}
_MessagesClass = type(client.messages)
_original_create = _MessagesClass.create


def _patched_create(self, *args, **kwargs):
    with Timer() as t:
        response = _original_create(self, *args, **kwargs)
    if getattr(response, "stop_reason", None) == "max_tokens":
        print(f"  WARNING max_tokens hit [{_current_context['phase']}/{_current_context['store_id']}]")
    log_call(
        system="mem0",
        dataset=_current_context["dataset"],
        phase=_current_context["phase"],
        model=kwargs.get("model", MODEL),
        usage=response.usage,
        latency_ms=t.ms,
        store_id=_current_context["store_id"],
        stop_reason=getattr(response, "stop_reason", None),
    )
    return response


_MessagesClass.create = _patched_create
# --- end instrumentation ---

mem0_config = {
    "vector_store": {
        "provider": "chroma",
        "config": {"collection_name": "break_even_harness", "path": CHROMA_PATH},
    },
    "llm": {
        "provider": "anthropic",
        "config": {"model": MODEL, "temperature": 0.1, "max_tokens": 8000},
    },
    "embedder": {
        "provider": "huggingface",
        "config": {"model": EMBED_MODEL},
    },
}
memory = Memory.from_config(mem0_config)


def chunk_by_session(store):
    chunks = []
    for s in store["sessions"]:
        lines = [f"--- {s['session_id']} ({s['date']}) ---"]
        for t in s["turns"]:
            lines.append(f"{t['speaker']}: {t['text']}")
        chunks.append("\n".join(lines))
    return chunks


def load_existing_construction():
    if not CONSTRUCTION_LOG_PATH.exists():
        return set()
    done = set()
    for line in CONSTRUCTION_LOG_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done.add((rec["dataset"], rec["store_id"], rec["session_id"]))
    return done


def construct(path, dataset_name, already_done):
    stores = json.loads(path.read_text())
    if dataset_name == "longmemeval_s":
        stores = stores[:MEM0_LONGMEMEVAL_N_STORES]
    with open(CONSTRUCTION_LOG_PATH, "a") as log_out:
        for store in stores:
            sessions_text = chunk_by_session(store)
            for session_text, session in zip(sessions_text, store["sessions"]):
                key = (dataset_name, store["id"], session["session_id"])
                if key in already_done:
                    continue

                _current_context.update(phase="construction", dataset=dataset_name, store_id=store["id"])
                try:
                    result = memory.add(session_text, user_id=store["id"])
                except Exception as e:
                    print(f"  FAILED [{dataset_name}/{store['id']}/{session['session_id']}]: {e}")
                    continue

                extracted = result.get("results", []) if isinstance(result, dict) else result
                log_out.write(json.dumps({
                    "dataset": dataset_name,
                    "store_id": store["id"],
                    "session_id": session["session_id"],
                    "extracted": extracted,
                }) + "\n")
                already_done.add(key)
                print(f"  [{dataset_name}/{store['id']}] {session['session_id']} -> {len(extracted)} memories")


def ask(question, user_id, dataset_name):
    hits = memory.search(question, filters={"user_id": user_id}, limit=TOP_K)
    hits_list = hits.get("results", []) if isinstance(hits, dict) else hits
    # Defensive cap: some mem0ai versions ignore `limit` and return ~20 items.
    hits_list = hits_list[:TOP_K]
    retrieved_text = "\n".join(f"- {h.get('memory', h)}" for h in hits_list)

    _current_context.update(phase="generation", dataset=dataset_name, store_id=user_id)
    response = client.messages.create(
        model=MODEL,
        max_tokens=500,
        thinking=THINKING_CONFIG,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"{retrieved_text}\n\nQuestion: {question}"}],
    )
    answer = "".join(block.text for block in response.content if block.type == "text")
    return answer, response.stop_reason, len(hits_list)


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


def run_queries(path, dataset_name, already_done, sample_size=None):
    stores = json.loads(path.read_text())
    if dataset_name == "longmemeval_s":
        stores = stores[:MEM0_LONGMEMEVAL_N_STORES]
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
                    answer, stop_reason, n_retrieved = ask(qa["question"], store["id"], dataset_name)
                except Exception as e:
                    print(f"  FAILED [{store['id']}]: {e}")
                    continue

                out.write(json.dumps({
                    "system": "mem0",
                    "dataset": dataset_name,
                    "store_id": store["id"],
                    "question": qa["question"],
                    "reference_answer": qa["answer"],
                    "model_answer": answer,
                    "stop_reason": stop_reason,
                    "n_memories_retrieved": n_retrieved,
                }) + "\n")
                already_done.add(key)
                print(f"  [{dataset_name}/{store['id']}] {qa['question'][:60]}...")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("construct", "query"):
        print("Usage: python3 scripts/run_mem0.py [construct|query]")
        sys.exit(1)

    if sys.argv[1] == "construct":
        already_done = load_existing_construction()
        print(f"Resuming, {len(already_done)} session(s) already constructed.\n")
        print("Mem0 construction: LoCoMo")
        construct(RESULTS_DIR / "processed_locomo.json", "locomo", already_done)
        print("\nMem0 construction: LongMemEval-S")
        construct(RESULTS_DIR / "processed_longmemeval.json", "longmemeval_s", already_done)
        print(f"\nConstruction done. Log at {CONSTRUCTION_LOG_PATH}")

    elif sys.argv[1] == "query":
        already_done = load_existing_answers()
        print(f"Resuming, {len(already_done)} question(s) already answered.\n")
        print("Mem0 query: LoCoMo")
        run_queries(RESULTS_DIR / "processed_locomo.json", "locomo", already_done, sample_size=LOCOMO_QUERY_SAMPLE_SIZE)
        print("\nMem0 query: LongMemEval-S")
        run_queries(RESULTS_DIR / "processed_longmemeval.json", "longmemeval_s", already_done)
        print(f"\nDone. Answers written to {ANSWERS_PATH}")


if __name__ == "__main__":
    main()

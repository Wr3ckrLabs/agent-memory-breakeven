"""
load_data.py - parses LoCoMo and LongMemEval-S into a common internal format,
then subsamples to a size this harness can actually afford to run for real.

Output: results/processed_locomo.json, results/processed_longmemeval.json
Run this once, the system scripts read the processed files, not the raw ones.
"""
import json

from config import LOCOMO_PATH, LONGMEMEVAL_PATH, RESULTS_DIR

# How much of each dataset to actually run against Claude.
# LoCoMo: few conversations, each queried many times (high reuse condition).
LOCOMO_N_CONVERSATIONS = 3
# LongMemEval-S: many independent one-question histories (low reuse condition),
# picked from the shortest haystacks so the Full-Context baseline stays affordable.
LONGMEMEVAL_N_QUESTIONS = 25


def parse_locomo(path):
    raw = json.load(open(path))
    stores = []
    for conv in raw:
        c = conv["conversation"]
        session_keys = sorted(
            [k for k in c if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda k: int(k.split("_")[1]),
        )
        sessions = []
        for key in session_keys:
            date = c.get(f"{key}_date_time", "")
            turns = [{"speaker": t["speaker"], "text": t["text"]} for t in c[key]]
            sessions.append({"session_id": key, "date": date, "turns": turns})

        transcript_lines = []
        for s in sessions:
            transcript_lines.append(f"--- {s['session_id']} ({s['date']}) ---")
            for t in s["turns"]:
                transcript_lines.append(f"{t['speaker']}: {t['text']}")
        transcript = "\n".join(transcript_lines)

        qa_pairs = [
            {
                "question": qa["question"],
                "answer": qa["answer"],
                "evidence": qa.get("evidence"),
                "category": qa.get("category"),
            }
            for qa in conv["qa"]
            if qa.get("answer")  # drop adversarial/unanswerable items, no ground truth to judge against
        ]

        stores.append({
            "id": conv["sample_id"],
            "dataset": "locomo",
            "sessions": sessions,
            "transcript": transcript,
            "qa_pairs": qa_pairs,
        })
    return stores


def parse_longmemeval(path):
    raw = json.load(open(path))
    stores = []
    for item in raw:
        sessions = []
        for sid, date, turns in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        ):
            norm_turns = [{"speaker": t["role"], "text": t["content"]} for t in turns]
            sessions.append({"session_id": sid, "date": date, "turns": norm_turns})

        transcript_lines = []
        for s in sessions:
            transcript_lines.append(f"--- {s['session_id']} ({s['date']}) ---")
            for t in s["turns"]:
                transcript_lines.append(f"{t['speaker']}: {t['text']}")
        transcript = "\n".join(transcript_lines)

        stores.append({
            "id": item["question_id"],
            "dataset": "longmemeval_s",
            "sessions": sessions,
            "transcript": transcript,
            "qa_pairs": [{
                "question": item["question"],
                "answer": item["answer"],
                "question_type": item["question_type"],
                "question_date": item.get("question_date"),
            }],
        })
    return stores


def subsample(stores, n, shortest_first=False):
    if shortest_first:
        stores = sorted(stores, key=lambda s: len(s["transcript"]))
    return stores[:n]


def main():
    locomo_stores = subsample(parse_locomo(LOCOMO_PATH), LOCOMO_N_CONVERSATIONS)
    longmemeval_stores = subsample(
        parse_longmemeval(LONGMEMEVAL_PATH), LONGMEMEVAL_N_QUESTIONS, shortest_first=True
    )

    (RESULTS_DIR / "processed_locomo.json").write_text(json.dumps(locomo_stores, indent=2))
    (RESULTS_DIR / "processed_longmemeval.json").write_text(json.dumps(longmemeval_stores, indent=2))

    total_qa = sum(len(s["qa_pairs"]) for s in locomo_stores)
    print(f"LoCoMo: {len(locomo_stores)} conversations, {total_qa} questions total")
    for s in locomo_stores:
        print(f"  {s['id']}: {len(s['qa_pairs'])} questions, {len(s['transcript'])} chars")

    lens = [len(s["transcript"]) for s in longmemeval_stores]
    print(f"\nLongMemEval-S: {len(longmemeval_stores)} independent histories")
    print(f"  transcript length range: {min(lens)} to {max(lens)} chars")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter eval jsonl records by negative score from another jsonl file, "
            "and keep only the messages field."
        )
    )
    parser.add_argument("--score-file", required=True, help="Path to score jsonl.")
    parser.add_argument("--eval-file", required=True, help="Path to eval jsonl.")
    parser.add_argument("--output-file", required=True, help="Path to output json.")
    parser.add_argument(
        "--score-key",
        default="contribution_score",
        help="Score field used for filtering (default: contribution_score).",
    )
    parser.add_argument(
        "--score-index-key",
        default="sample_index",
        help="Index field in score file (default: sample_index).",
    )
    parser.add_argument(
        "--eval-index-key",
        default="source_index",
        help="Index field in eval file (default: source_index).",
    )
    parser.add_argument(
        "--messages-key",
        default="messages",
        help="Messages field name to keep (default: messages).",
    )
    return parser.parse_args()


def load_negative_indices(
    score_file: Path,
    score_key: str,
    score_index_key: str,
) -> set:
    negative_indices = set()
    with score_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in score file at line {line_no}: {exc}") from exc

            score = obj.get(score_key)
            idx = obj.get(score_index_key)
            if score is None or idx is None:
                continue
            if score < 0:
                negative_indices.add(idx)
    return negative_indices


def filter_eval_records(
    eval_file: Path,
    negative_indices: set,
    eval_index_key: str,
    messages_key: str,
) -> list:
    kept = []
    with eval_file.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in eval file at line {line_no}: {exc}") from exc

            idx = obj.get(eval_index_key)
            if idx in negative_indices:
                kept.append({messages_key: obj.get(messages_key, [])})
    return kept


def main() -> None:
    args = parse_args()

    score_file = Path(args.score_file)
    eval_file = Path(args.eval_file)
    output_file = Path(args.output_file)

    negative_indices = load_negative_indices(
        score_file=score_file,
        score_key=args.score_key,
        score_index_key=args.score_index_key,
    )
    kept = filter_eval_records(
        eval_file=eval_file,
        negative_indices=negative_indices,
        eval_index_key=args.eval_index_key,
        messages_key=args.messages_key,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)

    print(f"negative_indices={len(negative_indices)}")
    print(f"matched_records={len(kept)}")
    print(f"output={output_file}")


if __name__ == "__main__":
    main()

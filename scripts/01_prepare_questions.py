"""Step 1 (role A): select the evaluation questions from NQ-open.

    python scripts/01_prepare_questions.py --root $ROOT --n 1000 --seed 42

Writes $ROOT/questions.jsonl  ({"qid", "question", "answers"} per line).
NQ-open 'validation' (3,610 q.) is the standard NQ-open test set used in the DPR/RAG/FiD papers.
"""

import argparse

import _common  # noqa: F401
from ragqa.data import load_nq_open, sample_questions
from ragqa.io_utils import validate_question, write_jsonl
from ragqa.paths import Paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=1000, help="number of questions (<=0: all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths = Paths(args.root).ensure()
    rows = load_nq_open(args.split)
    rows = sample_questions(rows, args.n if args.n > 0 else None, args.seed)
    for r in rows:
        validate_question(r)
    n = write_jsonl(paths.questions, rows)
    print(f"[questions] wrote {n} questions to {paths.questions}")


if __name__ == "__main__":
    main()

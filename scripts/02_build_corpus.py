"""Step 2 (role A): build the pooled retrieval sub-corpus.  See src/ragqa/data.py for the why.

Skeleton (tiny, minutes):
    python scripts/02_build_corpus.py --root $ROOT --pool_depth 20 --other_question_distractors 300

Final experiments (recommended):
    python scripts/02_build_corpus.py --root $ROOT --pool_depth 50 \
        --bm25_fullwiki_pool \
        --psgs https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz --n_random 100000

Outputs
    $ROOT/corpus/passages.jsonl                      the sub-corpus
    $ROOT/corpus/stats.json                          passages per source (goes into the report)
    $ROOT/runs/retrieval/dpr_fullwiki.jsonl          DPR over FULL Wikipedia (published run)
    $ROOT/runs/retrieval/bm25_fullwiki.jsonl         BM25 over FULL Wikipedia (if --bm25_fullwiki_pool)
The two *_fullwiki runs let the report compare sub-corpus vs full-Wikipedia retrieval.
"""

import argparse
from collections import Counter

import _common  # noqa: F401
from ragqa.data import (DPR_NQ_TEST_RESULTS_URL, ensure_local, iter_dpr_results, iter_psgs_w100,
                        normalize_pid, pyserini_bm25_pool, question_key, reservoir_sample)
from ragqa.io_utils import load_questions, write_json, write_jsonl
from ragqa.paths import Paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--dpr_results", default=DPR_NQ_TEST_RESULTS_URL,
                    help="path or URL of DPR's nq-test retriever results (json.gz)")
    ap.add_argument("--pool_depth", type=int, default=50,
                    help="top-N passages per question taken from each full-Wikipedia run (>=10)")
    ap.add_argument("--bm25_fullwiki_pool", action="store_true",
                    help="also pool BM25 over full Wikipedia via Pyserini (needs pyserini + Java 21)")
    ap.add_argument("--pyserini_index", default="wikipedia-dpr-100w")
    ap.add_argument("--psgs", default=None,
                    help="path or URL of psgs_w100.tsv.gz, for random Wikipedia distractors")
    ap.add_argument("--n_random", type=int, default=0, help="number of random distractor passages")
    ap.add_argument("--other_question_distractors", type=int, default=0,
                    help="add the DPR pools of this many NON-selected questions as distractors "
                         "(cheap alternative to --psgs, used by the skeleton)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.pool_depth < 10:
        ap.error("--pool_depth must be >= 10 (generation uses up to k=10 passages)")

    paths = Paths(args.root).ensure()
    questions = load_questions(paths.questions)
    key2qid = {question_key(q["question"]): q["qid"] for q in questions}

    passages: dict[str, dict] = {}
    source_counts: Counter = Counter()

    def add(pid: str, title: str, text: str, source: str) -> None:
        if pid not in passages:
            passages[pid] = {"pid": pid, "title": title, "text": text}
            source_counts[source] += 1

    # 1) DPR pool (+ published full-Wikipedia DPR run) -------------------------------------
    dpr_file = ensure_local(args.dpr_results, paths.downloads)
    dpr_run, found, others = [], set(), 0
    for item in iter_dpr_results(dpr_file):
        key = question_key(item["question"])
        ctxs = item.get("ctxs", [])[: args.pool_depth]
        qid = key2qid.get(key)
        if qid is not None and qid not in found:
            found.add(qid)
            dpr_run.append({
                "qid": qid, "method": "dpr_fullwiki",
                "hits": [{"pid": normalize_pid(c["id"]), "score": float(c.get("score", 0.0)),
                          "rank": r + 1} for r, c in enumerate(ctxs)],
            })
            for c in ctxs:
                add(normalize_pid(c["id"]), c["title"], c["text"], "dpr_pool")
        elif qid is None and others < args.other_question_distractors:
            others += 1
            for c in ctxs:
                add(normalize_pid(c["id"]), c["title"], c["text"], "other_question_pool")
    write_jsonl(paths.retrieval_run("dpr_fullwiki"), dpr_run)
    missing = [q["qid"] for q in questions if q["qid"] not in found]
    print(f"[corpus] DPR pool: matched {len(found)}/{len(questions)} questions "
          f"({len(missing)} not found in DPR file)")

    # 2) BM25 pool over full Wikipedia (Pyserini) --------------------------------------------
    if args.bm25_fullwiki_pool:
        bm25_passages, bm25_run = pyserini_bm25_pool(questions, args.pool_depth, args.pyserini_index)
        for p in bm25_passages.values():
            add(p["pid"], p["title"], p["text"], "bm25_pool")
        write_jsonl(paths.retrieval_run("bm25_fullwiki"), bm25_run)
        print(f"[corpus] BM25 pool: {len(bm25_passages)} passages")

    # 3) Random Wikipedia distractors ------------------------------------------------------
    if args.n_random > 0:
        if not args.psgs:
            ap.error("--n_random needs --psgs")
        psgs = ensure_local(args.psgs, paths.downloads)
        print("[corpus] sampling random passages (streams 21M rows, takes a few minutes)...")
        for pid, text, title in reservoir_sample(iter_psgs_w100(psgs), args.n_random,
                                                 args.seed, exclude=set(passages)):
            add(pid, title, text, "random_wikipedia")

    n = write_jsonl(paths.corpus, passages.values())
    stats = {
        "n_passages": n,
        "by_source": dict(source_counts),
        "n_questions": len(questions),
        "questions_missing_from_dpr_file": missing,
        "args": vars(args),
    }
    write_json(paths.corpus_stats, stats)
    print(f"[corpus] wrote {n} passages -> {paths.corpus}")
    print(f"[corpus] by source: {dict(source_counts)}")


if __name__ == "__main__":
    main()

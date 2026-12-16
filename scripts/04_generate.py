"""Step 4 (role B): generate answers.

RAG over a retrieval run (k passages per question):
    python scripts/04_generate.py --root $ROOT --model rag-sequence --retriever dpr  --k 5
    python scripts/04_generate.py --root $ROOT --model rag-token    --retriever bm25 --k 10
    python scripts/04_generate.py --root $ROOT --model rag-sequence --retriever oracle --k 1
    python scripts/04_generate.py --root $ROOT --model rag-sequence --retriever dpr --k 5 --doc_scores uniform

Closed-book baselines (no passages):
    python scripts/04_generate.py --root $ROOT --model t5-closed-book
    python scripts/04_generate.py --root $ROOT --model rag-no-context

Output: $ROOT/runs/predictions/<name>.jsonl with
    {"qid", "prediction", "model", "retriever", "k", "doc_scores", "pids"}
Default name: <model>__<retriever>__k<k>[__<doc_scores>]. Runs are RESUMABLE: re-running the
same command after a Colab disconnect skips questions already answered.
"""

import argparse

import _common  # noqa: F401
from ragqa.io_utils import append_jsonl, load_corpus, load_questions, load_run, read_jsonl
from ragqa.paths import Paths

RAG_MODELS = ("rag-sequence", "rag-token")
CLOSED_BOOK = ("t5-closed-book", "rag-no-context")


def run_name(args) -> str:
    if args.name:
        return args.name
    if args.model in CLOSED_BOOK:
        return f"{args.model}__none__k0"
    name = f"{args.model}__{args.retriever}__k{args.k}"
    return name if args.doc_scores == "dense" else f"{name}__{args.doc_scores}"


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True, choices=RAG_MODELS + CLOSED_BOOK)
    ap.add_argument("--retriever", default=None, help="name of a run in runs/retrieval/")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--doc_scores", default="dense", choices=["dense", "uniform", "retriever"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--max_answer_length", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (debug)")
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.model in RAG_MODELS and not args.retriever:
        ap.error("--retriever is required for RAG models")

    paths = Paths(args.root).ensure()
    questions = load_questions(paths.questions)[: args.limit]
    name = run_name(args)
    out_path = paths.prediction_run(name)
    done = {r["qid"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [q for q in questions if q["qid"] not in done]
    print(f"[generate] {name}: {len(done)} already done, {len(todo)} to go")
    if not todo:
        return

    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731

    meta = {"model": args.model, "doc_scores": args.doc_scores}

    # ---------------- closed-book -------------------------------------------
    if args.model in CLOSED_BOOK:
        if args.model == "t5-closed-book":
            from ragqa.generation.closed_book import T5ClosedBook

            gen = T5ClosedBook(num_beams=args.num_beams, max_answer_length=args.max_answer_length)
            answer = gen.answer
        else:
            from ragqa.generation.rag_reader import RagReader

            gen = RagReader("rag-sequence", fp16=not args.no_fp16, num_beams=args.num_beams,
                            max_answer_length=args.max_answer_length)
            answer = gen.answer_without_context
        for batch in tqdm(list(batched(todo, args.batch_size)), desc=name):
            preds = answer([q["question"] for q in batch])
            append_jsonl(out_path, [{"qid": q["qid"], "prediction": p, **meta, "retriever": "none",
                                     "k": 0, "pids": []} for q, p in zip(batch, preds)])
        print(f"[generate] done -> {out_path}")
        return

    # ---------------- RAG ----------------------------------------------------
    from ragqa.generation.rag_reader import RagReader

    corpus = load_corpus(paths.corpus)
    run = load_run(paths.retrieval_run(args.retriever))
    usable, skipped = [], 0
    for q in todo:
        hits = run.get(q["qid"], [])[: args.k]
        if len(hits) < args.k or any(h["pid"] not in corpus for h in hits):
            skipped += 1  # e.g. oracle found no answer-containing passage
            continue
        usable.append((q, hits))
    if skipped:
        print(f"[generate] skipping {skipped} questions with < {args.k} usable passages")

    reader = RagReader(args.model, fp16=not args.no_fp16, num_beams=args.num_beams,
                       max_answer_length=args.max_answer_length)
    for batch in tqdm(list(batched(usable, args.batch_size)), desc=name):
        qs = [q["question"] for q, _ in batch]
        docs = [[corpus[h["pid"]] for h in hits] for _, hits in batch]
        rscores = [[h["score"] for h in hits] for _, hits in batch]
        preds = reader.answer(qs, docs, doc_scores=args.doc_scores, retriever_scores=rscores)
        append_jsonl(out_path, [
            {"qid": q["qid"], "prediction": p, **meta, "retriever": args.retriever, "k": args.k,
             "pids": [h["pid"] for h in hits]}
            for (q, hits), p in zip(batch, preds)
        ])
    print(f"[generate] done -> {out_path}")


if __name__ == "__main__":
    main()

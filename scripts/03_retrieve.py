"""Step 3 (role A): run a retriever over the sub-corpus and write a retrieval run.

    python scripts/03_retrieve.py --root $ROOT --method bm25
    python scripts/03_retrieve.py --root $ROOT --method dpr            # encodes corpus once (resumable)
    python scripts/03_retrieve.py --root $ROOT --method hybrid --fusion rrf      # stretch goal
    python scripts/03_retrieve.py --root $ROOT --method oracle         # after bm25 + dpr exist

Output: $ROOT/runs/retrieval/<name>.jsonl, one line per question:
    {"qid", "method", "hits": [{"pid", "score", "rank"}, ...]}

The "oracle" run is NOT a real retriever: for each question it picks the best-ranked passage
that contains a gold answer (searching the given runs). Generating from it gives an upper bound
for the reader and separates retrieval errors from generation errors.
"""

import argparse

import _common  # noqa: F401
from ragqa.io_utils import load_corpus, load_questions, load_run, write_jsonl
from ragqa.paths import Paths
from ragqa.retrieval import to_run_rows
from ragqa.text import has_answer


def run_bm25(paths: Paths, questions, corpus, depth: int, rebuild: bool):
    from ragqa.retrieval.bm25 import BM25Index

    if (paths.bm25_index / "pids.json").exists() and not rebuild:
        index = BM25Index.load(paths.bm25_index)
        if len(index.pids) != len(corpus):
            print("[bm25] saved index does not match corpus size -> rebuilding")
            rebuild = True
    else:
        rebuild = True
    if rebuild:
        rows = list(corpus.values())
        index = BM25Index().build([r["pid"] for r in rows], [r["title"] for r in rows],
                                  [r["text"] for r in rows])
        index.save(paths.bm25_index)
    return index.search([q["question"] for q in questions], depth)


def run_dpr(paths: Paths, questions, depth: int, batch_size: int, shard_size: int,
            fp16: bool, encode_only: bool):
    from ragqa.retrieval.dense import DenseIndex, DPRQueryEncoder, encode_corpus, load_embeddings

    encode_corpus(paths.corpus, paths.dpr_index, shard_size=shard_size,
                  batch_size=batch_size, fp16=fp16)
    if encode_only:
        return None
    pids, emb = load_embeddings(paths.dpr_index)
    index = DenseIndex(pids, emb)
    q_emb = DPRQueryEncoder(fp16=fp16).encode([q["question"] for q in questions])
    return index.search(q_emb, depth)


def run_hybrid(paths: Paths, questions, sparse_name: str, dense_name: str, method: str,
               alpha: float, depth: int):
    from ragqa.retrieval.hybrid import fuse

    sparse, dense = load_run(paths.retrieval_run(sparse_name)), load_run(paths.retrieval_run(dense_name))
    return [fuse(sparse.get(q["qid"], []), dense.get(q["qid"], []), method=method,
                 depth=depth, alpha=alpha) for q in questions]


def run_oracle(paths: Paths, questions, corpus, source_runs: list[str]):
    runs = [load_run(paths.retrieval_run(n)) for n in source_runs]
    out, covered = [], 0
    for q in questions:
        best = None
        # Interleave the runs rank by rank so no retriever is favoured.
        lists = [r.get(q["qid"], []) for r in runs]
        for rank in range(max((len(l) for l in lists), default=0)):
            for hits in lists:
                if rank < len(hits):
                    p = corpus.get(hits[rank]["pid"])
                    if p and has_answer(p["text"], q["answers"]):
                        best = hits[rank]["pid"]
                        break
            if best:
                break
        out.append([(best, 1.0)] if best else [])
        covered += best is not None
    print(f"[oracle] answer-containing passage found for {covered}/{len(questions)} questions")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--method", required=True, choices=["bm25", "dpr", "hybrid", "oracle"])
    ap.add_argument("--name", default=None, help="run name (default: method, or hybrid_<fusion>)")
    ap.add_argument("--depth", type=int, default=100, help="hits kept per question")
    # dpr
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--shard_size", type=int, default=50_000)
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--encode_only", action="store_true", help="only encode the corpus")
    # bm25
    ap.add_argument("--rebuild", action="store_true", help="rebuild the BM25 index")
    # hybrid / oracle
    ap.add_argument("--fusion", default="rrf", choices=["rrf", "linear"])
    ap.add_argument("--alpha", type=float, default=0.5, help="dense weight for linear fusion")
    ap.add_argument("--sparse_run", default="bm25")
    ap.add_argument("--dense_run", default="dpr")
    ap.add_argument("--source_runs", nargs="+", default=["bm25", "dpr"],
                    help="runs searched by the oracle")
    args = ap.parse_args()

    paths = Paths(args.root).ensure()
    questions = load_questions(paths.questions)
    corpus = load_corpus(paths.corpus) if args.method in ("bm25", "oracle") else None

    if args.method == "bm25":
        hits = run_bm25(paths, questions, corpus, args.depth, args.rebuild)
        name = args.name or "bm25"
    elif args.method == "dpr":
        hits = run_dpr(paths, questions, args.depth, args.batch_size, args.shard_size,
                       not args.no_fp16, args.encode_only)
        if hits is None:
            print("[dpr] corpus encoded; skipping retrieval (--encode_only)")
            return
        name = args.name or "dpr"
    elif args.method == "hybrid":
        hits = run_hybrid(paths, questions, args.sparse_run, args.dense_run, args.fusion,
                          args.alpha, args.depth)
        name = args.name or f"hybrid_{args.fusion}"
    else:
        hits = run_oracle(paths, questions, corpus, args.source_runs)
        name = args.name or "oracle"

    rows = to_run_rows([q["qid"] for q in questions], hits, name)
    write_jsonl(paths.retrieval_run(name), rows)
    print(f"[retrieve] wrote {len(rows)} rows -> {paths.retrieval_run(name)}")


if __name__ == "__main__":
    main()

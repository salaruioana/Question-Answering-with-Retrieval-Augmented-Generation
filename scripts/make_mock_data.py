"""Synthetic data in the exact contract formats, so role C (evaluation, plots) can build and
test everything BEFORE roles A and B deliver real files.

    python scripts/make_mock_data.py --root /tmp/mock
    python scripts/05_evaluate.py   --root /tmp/mock
    python scripts/06_plots.py      --root /tmp/mock

The numbers are fake: never put them in the report.
"""

import argparse
import random

import _common  # noqa: F401
from ragqa.io_utils import write_jsonl
from ragqa.paths import Paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n_questions", type=int, default=200)
    ap.add_argument("--n_distractors", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    paths = Paths(args.root).ensure()

    questions, passages, gold = [], [], {}
    for i in range(args.n_questions):
        qid = f"mock-{i:05d}"
        questions.append({"qid": qid, "question": f"what is the capital of region {i}",
                          "answers": [f"city {i}", f"capital city {i}"]})
        pid = f"g{i}"
        gold[qid] = pid
        passages.append({"pid": pid, "title": f"Region {i}",
                         "text": f"Region {i} is an area. Its capital is city {i}, founded long ago."})
    for j in range(args.n_distractors):
        passages.append({"pid": f"d{j}", "title": f"Topic {j % 97}",
                         "text": f"Filler passage {j} about topic {j % 97} with no relevant facts."})
    write_jsonl(paths.questions, questions)
    write_jsonl(paths.corpus, passages)
    distractors = [p["pid"] for p in passages if p["pid"].startswith("d")]

    def make_run(name, p_found, depth=100):
        rows = []
        for q in questions:
            hits = rng.sample(distractors, depth)
            if rng.random() < p_found:  # gold appears at a rank skewed towards the top
                hits[min(int(rng.expovariate(0.25)), depth - 1)] = gold[q["qid"]]
            rows.append({"qid": q["qid"], "method": name,
                         "hits": [{"pid": p, "score": float(depth - r), "rank": r + 1}
                                  for r, p in enumerate(hits)]})
        write_jsonl(paths.retrieval_run(name), rows)
        return {r["qid"]: [h["pid"] for h in r["hits"]] for r in rows}

    runs = {"bm25": make_run("bm25", 0.70), "dpr": make_run("dpr", 0.85)}
    write_jsonl(paths.retrieval_run("oracle"), [
        {"qid": q["qid"], "method": "oracle",
         "hits": [{"pid": gold[q["qid"]], "score": 1.0, "rank": 1}]} for q in questions])

    def predict(q, correct):
        return q["answers"][0] if correct else f"town {rng.randint(0, 10**6)}"

    def write_preds(name, model, retriever, k, pids_fn, p_correct_fn):
        rows = []
        for q in questions:
            pids = pids_fn(q)
            ctx = gold[q["qid"]] in pids
            rows.append({"qid": q["qid"], "prediction": predict(q, rng.random() < p_correct_fn(ctx)),
                         "model": model, "retriever": retriever, "k": k, "doc_scores": "dense",
                         "pids": pids})
        write_jsonl(paths.prediction_run(name), rows)

    for model, base in (("rag-sequence", 0.75), ("rag-token", 0.70)):
        for retriever, run in runs.items():
            for k in (1, 5, 10):
                write_preds(f"{model}__{retriever}__k{k}", model, retriever, k,
                            lambda q, run=run, k=k: run[q["qid"]][:k],
                            lambda ctx, base=base, k=k: (base - 0.01 * k) if ctx else 0.08)
        write_preds(f"{model}__oracle__k1", model, "oracle", 1,
                    lambda q: [gold[q["qid"]]], lambda ctx, base=base: base + 0.05)
    for model, p in (("t5-closed-book", 0.30), ("rag-no-context", 0.15)):
        write_preds(f"{model}__none__k0", model, "none", 0, lambda q: [], lambda ctx, p=p: p)
    print(f"[mock] wrote synthetic questions, corpus, runs and predictions under {args.root}")


if __name__ == "__main__":
    main()

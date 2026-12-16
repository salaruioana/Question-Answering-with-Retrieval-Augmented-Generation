"""Step 5 (role C): evaluate everything that exists in runs/.

    python scripts/05_evaluate.py --root $ROOT

Reads every prediction file and every retrieval run, writes:
    results/metrics.csv              one row per prediction run: EM, F1 (+95% bootstrap CIs),
                                     ctx_recall = share of questions whose k passages contain an answer
    results/retrieval_recall.csv     Recall@k per retriever, k in {1,5,10,20,50,100}
    results/significance.csv         paired bootstrap p-values between retrievers (same model, k)
    results/error_breakdown.csv      retrieval vs generation failures per RAG run
    results/failure_examples.jsonl   qualitative examples per error category (for the report)
    results/per_question/<run>.jsonl per-question EM/F1/category (for custom analyses)
"""

import argparse
import math
import random
from collections import Counter, defaultdict

import _common  # noqa: F401
import pandas as pd

from ragqa.analysis import CATEGORIES, categorize
from ragqa.io_utils import load_corpus, load_predictions, load_questions, load_run, write_jsonl
from ragqa.metrics import (bootstrap_ci, exact_match_score, f1_score, paired_bootstrap_pvalue,
                           recall_at_k)
from ragqa.paths import Paths
from ragqa.text import has_answer

KS = (1, 5, 10, 20, 50, 100)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--examples_per_category", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = Paths(args.root).ensure()
    questions = {q["qid"]: q for q in load_questions(paths.questions)}
    corpus = load_corpus(paths.corpus)

    cache: dict[tuple[str, str], bool] = {}

    def contains(qid: str, pid: str) -> bool:
        key = (qid, pid)
        if key not in cache:
            p = corpus.get(pid)
            cache[key] = bool(p) and has_answer(p["text"], questions[qid]["answers"])
        return cache[key]

    # ---------------- retrieval recall -------------------------------------------------
    recall_rows = []
    for f in sorted(paths.retrieval_dir.glob("*.jsonl")):
        if f.stem == "oracle":
            continue
        run = load_run(f)
        flags = [[contains(qid, h["pid"]) for h in run.get(qid, [])] for qid in questions]
        depth = max((len(x) for x in flags), default=0)
        for k in KS:
            if k <= depth:
                recall_rows.append({"retriever": f.stem, "k": k,
                                    "recall": recall_at_k(flags, k), "n": len(flags)})
    pd.DataFrame(recall_rows).to_csv(paths.results_dir / "retrieval_recall.csv", index=False)

    # ---------------- predictions -------------------------------------------------------
    metric_rows, error_rows, examples = [], [], []
    per_run_scores: dict[str, dict[str, float]] = {}
    rng = random.Random(args.seed)
    per_q_dir = paths.results_dir / "per_question"
    for f in sorted(paths.predictions_dir.glob("*.jsonl")):
        preds = [p for p in load_predictions(f) if p["qid"] in questions]
        if not preds:
            continue
        per_q = []
        for p in preds:
            q = questions[p["qid"]]
            em = exact_match_score(p["prediction"], q["answers"])
            f1 = f1_score(p["prediction"], q["answers"])
            in_ctx = any(contains(p["qid"], pid) for pid in p["pids"]) if p["pids"] else None
            per_q.append({"qid": p["qid"], "em": em, "f1": f1, "answer_in_context": in_ctx,
                          "category": categorize(em, in_ctx) if in_ctx is not None else None,
                          "prediction": p["prediction"]})
        write_jsonl(per_q_dir / f"{f.stem}.jsonl", per_q)
        per_run_scores[f.stem] = {r["qid"]: r["em"] for r in per_q}

        ems, f1s = [r["em"] for r in per_q], [r["f1"] for r in per_q]
        em_lo, em_hi = bootstrap_ci(ems, args.n_boot, seed=args.seed)
        f1_lo, f1_hi = bootstrap_ci(f1s, args.n_boot, seed=args.seed)
        ctx = [r["answer_in_context"] for r in per_q if r["answer_in_context"] is not None]
        first = preds[0]
        metric_rows.append({
            "run": f.stem, "model": first["model"], "retriever": first["retriever"],
            "k": first["k"], "doc_scores": first["doc_scores"], "n": len(per_q),
            "EM": sum(ems) / len(ems), "EM_lo": em_lo, "EM_hi": em_hi,
            "F1": sum(f1s) / len(f1s), "F1_lo": f1_lo, "F1_hi": f1_hi,
            "ctx_recall": sum(ctx) / len(ctx) if ctx else math.nan,
        })

        if ctx:  # error analysis only for runs that had passages
            counts = Counter(r["category"] for r in per_q)
            error_rows.append({"run": f.stem, **{c: counts.get(c, 0) for c in CATEGORIES}})
            by_cat = defaultdict(list)
            for r in per_q:
                by_cat[r["category"]].append(r)
            pid_map = {p["qid"]: p["pids"] for p in preds}
            for cat, rows in by_cat.items():
                for r in rng.sample(rows, min(args.examples_per_category, len(rows))):
                    q = questions[r["qid"]]
                    examples.append({
                        "run": f.stem, "category": cat, "qid": r["qid"],
                        "question": q["question"], "gold": q["answers"],
                        "prediction": r["prediction"],
                        "passages": [{"pid": pid, "title": corpus[pid]["title"],
                                      "has_answer": contains(r["qid"], pid),
                                      "snippet": corpus[pid]["text"][:300]}
                                     for pid in pid_map[r["qid"]] if pid in corpus],
                    })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(paths.results_dir / "metrics.csv", index=False)
    pd.DataFrame(error_rows).to_csv(paths.results_dir / "error_breakdown.csv", index=False)
    write_jsonl(paths.results_dir / "failure_examples.jsonl", examples)

    # ---------------- significance: retrievers compared at equal (model, k, doc_scores) --------
    sig_rows = []
    if not metrics.empty:
        rag = metrics[metrics["k"] > 0]
        for (model, k, ds), grp in rag.groupby(["model", "k", "doc_scores"]):
            runs = grp.sort_values("EM", ascending=False)["run"].tolist()
            for i, a in enumerate(runs):
                for b in runs[i + 1:]:
                    common = sorted(set(per_run_scores[a]) & set(per_run_scores[b]))
                    if not common:
                        continue
                    pa = [per_run_scores[a][q] for q in common]
                    pb = [per_run_scores[b][q] for q in common]
                    sig_rows.append({"model": model, "k": k, "doc_scores": ds,
                                     "better": a, "worse": b, "n": len(common),
                                     "EM_diff": (sum(pa) - sum(pb)) / len(common),
                                     "p_value": paired_bootstrap_pvalue(pa, pb, args.n_boot)})
    pd.DataFrame(sig_rows).to_csv(paths.results_dir / "significance.csv", index=False)

    # ---------------- console summary ----------------------------------------------------
    pd.set_option("display.width", 160)
    if recall_rows:
        print("\nRetrieval Recall@k")
        print(pd.DataFrame(recall_rows).pivot(index="retriever", columns="k", values="recall")
              .round(3).to_string())
    if not metrics.empty:
        print("\nAnswer quality (EM/F1 in %, 95% CI)")
        show = metrics.copy()
        for c in ("EM", "EM_lo", "EM_hi", "F1", "F1_lo", "F1_hi", "ctx_recall"):
            show[c] = (show[c] * 100).round(1)
        print(show.sort_values(["model", "retriever", "k"])[
            ["run", "n", "EM", "EM_lo", "EM_hi", "F1", "ctx_recall"]].to_string(index=False))
    print(f"\n[evaluate] results written to {paths.results_dir}")


if __name__ == "__main__":
    main()

"""Step 6 (role C): figures for the report and slides (reads results/*.csv from step 5).

    python scripts/06_plots.py --root $ROOT

    figures/em_vs_k.png           EM vs k per retriever, one panel per RAG variant,
                                  with closed-book and oracle reference lines
    figures/recall_at_k.png       retrieval Recall@k curves
    figures/recall_vs_em.png      does better retrieval -> better answers? (one point per retriever@k)
    figures/error_breakdown.png   retrieval vs generation failures per RAG run
"""

import argparse
import re

import _common  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ragqa.analysis import CATEGORIES  # noqa: E402
from ragqa.paths import Paths  # noqa: E402

# One fixed colour per retriever so every figure is consistent.
PALETTE = ["#2a6fdb", "#e0782b", "#2e9e5b", "#8e5bd6", "#c4384f", "#6b7280", "#0f9fb0"]
CATEGORY_COLORS = {"correct_with_evidence": "#2e9e5b", "correct_without_evidence": "#9fd8b4",
                   "retrieval_failure": "#e0782b", "generation_failure": "#c4384f"}


def color_map(names):
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(sorted(names))}


def plot_em_vs_k(metrics: pd.DataFrame, out):
    rag = metrics[(metrics["k"] > 0) & (metrics["doc_scores"] == "dense")
                  & (metrics["retriever"] != "oracle")]
    if rag.empty:
        return
    models = sorted(rag["model"].unique())
    colors = color_map(rag["retriever"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4), sharey=True,
                             squeeze=False)
    closed = metrics[metrics["k"] == 0]
    oracle = metrics[metrics["retriever"] == "oracle"]
    for ax, model in zip(axes[0], models):
        sub = rag[rag["model"] == model]
        for ret, g in sub.groupby("retriever"):
            g = g.sort_values("k")
            ax.errorbar(g["k"], g["EM"] * 100,
                        yerr=[(g["EM"] - g["EM_lo"]) * 100, (g["EM_hi"] - g["EM"]) * 100],
                        marker="o", capsize=3, color=colors[ret], label=ret)
        for _, r in closed.iterrows():
            ax.axhline(r["EM"] * 100, ls="--", lw=1, color="#6b7280")
            ax.annotate(f"closed-book: {r['model']}", (ax.get_xlim()[0], r["EM"] * 100),
                        fontsize=7, color="#6b7280", va="bottom")
        for _, r in oracle[oracle["model"] == model].iterrows():
            ax.axhline(r["EM"] * 100, ls=":", lw=1.2, color="#111827")
            ax.annotate("oracle passage (k=1)", (ax.get_xlim()[0], r["EM"] * 100),
                        fontsize=7, color="#111827", va="bottom")
        ax.set_title(model)
        ax.set_xlabel("k (retrieved passages)")
        ax.set_xticks(sorted(sub["k"].unique()))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Exact Match (%)")
    axes[0][-1].legend(title="retriever", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "em_vs_k.png", dpi=200)
    plt.close(fig)


def plot_recall(recall: pd.DataFrame, out):
    if recall.empty:
        return
    colors = color_map(recall["retriever"].unique())
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for ret, g in recall.groupby("retriever"):
        g = g.sort_values("k")
        ax.plot(g["k"], g["recall"] * 100, marker="o", color=colors[ret], label=ret)
    ax.set_xscale("log")
    ax.set_xticks(sorted(recall["k"].unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (%)  -  answer in top-k")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "recall_at_k.png", dpi=200)
    plt.close(fig)


def plot_recall_vs_em(metrics: pd.DataFrame, out):
    rag = metrics[(metrics["k"] > 0) & (metrics["doc_scores"] == "dense")
                  & (metrics["retriever"] != "oracle")].dropna(subset=["ctx_recall"])
    if rag.empty:
        return
    colors = color_map(rag["retriever"].unique())
    markers = {m: s for m, s in zip(sorted(rag["model"].unique()), "os^D")}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for _, r in rag.iterrows():
        ax.scatter(r["ctx_recall"] * 100, r["EM"] * 100, color=colors[r["retriever"]],
                   marker=markers[r["model"]], s=40)
        ax.annotate(f"{r['retriever']}@{r['k']}", (r["ctx_recall"] * 100, r["EM"] * 100),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    for m, s in markers.items():
        ax.scatter([], [], marker=s, color="#6b7280", label=m)
    ax.set_xlabel("Recall@k of the passages given to the reader (%)")
    ax.set_ylabel("Exact Match (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "recall_vs_em.png", dpi=200)
    plt.close(fig)


def plot_errors(errors: pd.DataFrame, out):
    if errors.empty:
        return
    # Natural sort so "k5" comes before "k10".
    errors = errors.assign(_key=errors["run"].map(
        lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]))
    errors = errors.sort_values("_key").drop(columns="_key").set_index("run")
    share = errors[list(CATEGORIES)].div(errors[list(CATEGORIES)].sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(share) + 1.5))
    left = pd.Series(0.0, index=share.index)
    for c in CATEGORIES:
        ax.barh(share.index, share[c], left=left, color=CATEGORY_COLORS[c],
                label=c.replace("_", " "))
        left += share[c]
    ax.set_xlabel("% of questions")
    ax.legend(fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "error_breakdown.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _read(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    paths = Paths(args.root).ensure()

    metrics = _read(paths.results_dir / "metrics.csv")
    if not metrics.empty:
        plot_em_vs_k(metrics, paths.figures_dir)
        plot_recall_vs_em(metrics, paths.figures_dir)
    plot_recall(_read(paths.results_dir / "retrieval_recall.csv"), paths.figures_dir)
    plot_errors(_read(paths.results_dir / "error_breakdown.csv"), paths.figures_dir)
    print(f"[plots] figures written to {paths.figures_dir}")


if __name__ == "__main__":
    main()

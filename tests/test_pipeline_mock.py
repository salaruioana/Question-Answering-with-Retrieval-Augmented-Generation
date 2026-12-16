"""End-to-end check of the evaluation + plotting stage on synthetic data (no GPU, no downloads)."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True)


def test_mock_pipeline(tmp_path):
    run("make_mock_data.py", "--root", str(tmp_path), "--n_questions", "60",
        "--n_distractors", "300")
    run("03_retrieve.py", "--root", str(tmp_path), "--method", "hybrid")
    run("05_evaluate.py", "--root", str(tmp_path), "--n_boot", "200")
    run("06_plots.py", "--root", str(tmp_path))

    res = tmp_path / "results"
    metrics = pd.read_csv(res / "metrics.csv")
    assert {"EM", "F1", "EM_lo", "EM_hi", "ctx_recall"} <= set(metrics.columns)
    assert len(metrics) == 2 * 2 * 3 + 2 + 2  # models x retrievers x k + oracle runs + closed-book
    recall = pd.read_csv(res / "retrieval_recall.csv")
    assert set(recall["retriever"]) >= {"bm25", "dpr", "hybrid_rrf"}
    assert (res / "error_breakdown.csv").exists()
    assert (res / "significance.csv").exists()
    for fig in ("em_vs_k.png", "recall_at_k.png", "recall_vs_em.png", "error_breakdown.png"):
        assert (res / "figures" / fig).stat().st_size > 0

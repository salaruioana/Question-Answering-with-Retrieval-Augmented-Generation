"""02_build_corpus.py + 03_retrieve.py (bm25, oracle) on small fake DPR/Wikipedia files."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragqa.io_utils import load_run, read_jsonl, write_jsonl  # noqa: E402


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True)


def test_build_corpus_and_retrieve(tmp_path):
    write_jsonl(tmp_path / "questions.jsonl", [
        {"qid": "q1", "question": "who wrote hamlet", "answers": ["William Shakespeare"]},
        {"qid": "q2", "question": "capital of france", "answers": ["Paris"]},
    ])
    dpr_items = [
        {"question": "Who wrote Hamlet?", "answers": ["William Shakespeare"], "ctxs": [
            {"id": f"wiki:{i}", "title": f"T{i}", "score": 80 - i, "has_answer": i == 0,
             "text": "Hamlet is a tragedy by William Shakespeare." if i == 0 else f"filler {i}"}
            for i in range(12)]},
        {"question": "some other question", "answers": ["x"], "ctxs": [
            {"id": f"{100 + i}", "title": "O", "score": 1, "has_answer": False, "text": f"other {i}"}
            for i in range(12)]},
        {"question": "capital of france", "answers": ["Paris"], "ctxs": [
            {"id": f"{200 + i}", "title": "France", "score": 50, "has_answer": False,
             "text": "Paris is the capital of France." if i == 3 else f"french filler {i}"}
            for i in range(12)]},
    ]
    with gzip.open(tmp_path / "nq-test.json.gz", "wt", encoding="utf-8") as f:
        json.dump(dpr_items, f)
    with gzip.open(tmp_path / "psgs.tsv.gz", "wt", encoding="utf-8") as f:
        f.write("id\ttext\ttitle\n")
        for i in range(1000, 1030):
            f.write(f'{i}\t"random ""quoted"" passage {i}"\tRand {i}\n')

    run("02_build_corpus.py", "--root", str(tmp_path), "--dpr_results",
        str(tmp_path / "nq-test.json.gz"), "--pool_depth", "10", "--psgs",
        str(tmp_path / "psgs.tsv.gz"), "--n_random", "5", "--other_question_distractors", "1")

    corpus = {p["pid"]: p for p in read_jsonl(tmp_path / "corpus" / "passages.jsonl")}
    stats = json.loads((tmp_path / "corpus" / "stats.json").read_text())
    assert stats["by_source"] == {"dpr_pool": 20, "other_question_pool": 10, "random_wikipedia": 5}
    assert "0" in corpus and "wiki:0" not in corpus          # pid normalised
    assert any('random "quoted" passage' in p["text"] for p in corpus.values())  # TSV quoting
    assert len(load_run(tmp_path / "runs" / "retrieval" / "dpr_fullwiki.jsonl")["q1"]) == 10

    run("03_retrieve.py", "--root", str(tmp_path), "--method", "bm25", "--depth", "10")
    bm25 = load_run(tmp_path / "runs" / "retrieval" / "bm25.jsonl")
    assert bm25["q1"][0]["pid"] == "0"

    run("03_retrieve.py", "--root", str(tmp_path), "--method", "oracle",
        "--source_runs", "bm25", "dpr_fullwiki")
    oracle = load_run(tmp_path / "runs" / "retrieval" / "oracle.jsonl")
    assert oracle["q1"][0]["pid"] == "0" and oracle["q2"][0]["pid"] == "203"

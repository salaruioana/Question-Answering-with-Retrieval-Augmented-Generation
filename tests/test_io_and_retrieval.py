import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from ragqa.data import normalize_pid, question_key, reservoir_sample, sample_questions  # noqa: E402
from ragqa.io_utils import (load_run, read_jsonl, validate_prediction,  # noqa: E402
                            validate_run_row, write_jsonl)
from ragqa.retrieval import to_run_rows  # noqa: E402
from ragqa.retrieval.hybrid import fuse  # noqa: E402


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "s": "ü"}, {"a": 2}]
    write_jsonl(tmp_path / "x.jsonl", rows)
    assert read_jsonl(tmp_path / "x.jsonl") == rows


def test_run_contract(tmp_path):
    rows = to_run_rows(["q1"], [[("p1", 2.0), ("p2", 1.0)]], "bm25")
    validate_run_row(rows[0])
    write_jsonl(tmp_path / "r.jsonl", rows)
    assert [h["pid"] for h in load_run(tmp_path / "r.jsonl")["q1"]] == ["p1", "p2"]
    bad = {"qid": "q", "method": "m", "hits": [{"pid": "a", "score": 1, "rank": 2},
                                              {"pid": "b", "score": 1, "rank": 1}]}
    with pytest.raises(ValueError):
        validate_run_row(bad)


def test_prediction_contract():
    validate_prediction({"qid": "q", "prediction": "x", "model": "rag-sequence",
                         "retriever": "dpr", "k": 5, "doc_scores": "dense", "pids": ["1"]})
    with pytest.raises(ValueError):
        validate_prediction({"qid": "q", "prediction": "x"})


def test_data_helpers():
    assert normalize_pid("wiki:42") == "42" and normalize_pid(42) == "42"
    assert question_key("Who Wrote  Hamlet?") == "who wrote hamlet"
    rows = [{"qid": str(i)} for i in range(100)]
    s1, s2 = sample_questions(rows, 10, 1), sample_questions(rows, 10, 1)
    assert s1 == s2 and len(s1) == 10
    sample = reservoir_sample(((str(i), i) for i in range(1000)), 50, exclude={"0", "1"})
    assert len(sample) == 50 and all(x[0] not in {"0", "1"} for x in sample)


def test_hybrid_rrf_and_linear():
    sparse = [{"pid": "a", "score": 10, "rank": 1}, {"pid": "b", "score": 5, "rank": 2}]
    dense = [{"pid": "b", "score": 80, "rank": 1}, {"pid": "c", "score": 70, "rank": 2}]
    rrf = fuse(sparse, dense, "rrf")
    assert rrf[0][0] == "b"  # in both runs
    lin = fuse(sparse, dense, "linear", alpha=1.0)
    assert lin[0][0] == "b"


def test_bm25_ranks_relevant_passage_first():
    pytest.importorskip("bm25s")
    from ragqa.retrieval.bm25 import BM25Index

    pids = ["1", "2", "3"]
    titles = ["Eiffel Tower", "Hamlet", "Photosynthesis"]
    texts = ["The Eiffel Tower is a tower in Paris built in 1889.",
             "Hamlet is a tragedy written by William Shakespeare.",
             "Plants convert sunlight into chemical energy."]
    idx = BM25Index().build(pids, titles, texts)
    hits = idx.search(["who wrote hamlet", "when was the eiffel tower built"], k=2)
    assert hits[0][0][0] == "2"
    assert hits[1][0][0] == "1"

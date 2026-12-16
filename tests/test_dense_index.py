"""Sharded/resumable corpus encoding + FAISS search, with a fake encoder (no downloads)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("faiss")

from ragqa.io_utils import write_jsonl  # noqa: E402
from ragqa.retrieval import dense  # noqa: E402


class FakeEncoder:
    calls = 0

    def __init__(self, **_):
        pass

    def encode(self, titles, texts, batch_size=64):
        FakeEncoder.calls += 1
        # passage i -> one-hot-ish vector so search results are predictable
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for j, t in enumerate(texts):
            out[j, int(t.split()[-1]) % 8] = 1.0
        return out


def test_sharded_encoding_resumes_and_searches(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "DPRPassageEncoder", FakeEncoder)
    corpus = tmp_path / "passages.jsonl"
    write_jsonl(corpus, [{"pid": f"p{i}", "title": "t", "text": f"passage {i}"} for i in range(25)])
    out = tmp_path / "dpr"

    dense.encode_corpus(corpus, out, shard_size=10)
    assert FakeEncoder.calls == 3 and len(list(out.glob("emb_*.npy"))) == 3

    (out / "emb_0001.npy").unlink()          # simulate a Colab disconnect
    FakeEncoder.calls = 0
    dense.encode_corpus(corpus, out, shard_size=10)
    assert FakeEncoder.calls == 1            # only the missing shard is redone

    pids, emb = dense.load_embeddings(out)
    assert len(pids) == 25 and emb.shape == (25, 8)
    index = dense.DenseIndex(pids, emb)
    q = np.zeros((1, 8), dtype=np.float32)
    q[0, 3] = 1.0
    hits = index.search(q, 3)[0]
    assert {pid for pid, _ in hits} <= {"p3", "p11", "p19"}

    # A different corpus in the same folder must be refused, not silently mixed.
    write_jsonl(corpus, [{"pid": "x", "title": "t", "text": "passage 1"}])
    with pytest.raises(RuntimeError):
        dense.encode_corpus(corpus, out, shard_size=10)

"""Checks that our RagReader drives HF RAG's generate() correctly with precomputed passages
(context_input_ids + doc_scores, no RagRetriever), for both RAG variants and k != config.n_docs.

Uses a TINY randomly initialised RAG built from configs, so it needs no downloads.
The answers are gibberish; we only check shapes and that the API calls work.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class _FakeTok:
    """Mimics the parts of RagTokenizer that RagReader uses."""

    def __init__(self):
        self.calls = []

    def _encode(self, texts, **kw):
        self.calls.append(texts)
        n = len(texts)
        ids = torch.randint(3, 99, (n, 12))
        return transformers.BatchEncoding({"input_ids": ids,
                                           "attention_mask": torch.ones_like(ids)})

    generator = question_encoder = _encode

    def batch_decode(self, out, skip_special_tokens=True):
        return [" answer "] * out.shape[0]


def _tiny_reader(variant):
    from transformers import (BartConfig, DPRConfig, RagConfig, RagSequenceForGeneration,
                              RagTokenForGeneration)

    from ragqa.generation.rag_reader import RagReader

    q = DPRConfig(vocab_size=100, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                  intermediate_size=32)
    g = BartConfig(vocab_size=100, d_model=16, encoder_layers=1, decoder_layers=1,
                   encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                   decoder_ffn_dim=32, max_position_embeddings=64, pad_token_id=1,
                   bos_token_id=0, eos_token_id=2, decoder_start_token_id=2)
    cfg = RagConfig.from_question_encoder_generator_configs(q, g, n_docs=5,
                                                            title_sep=" / ", doc_sep=" // ")
    cls = RagSequenceForGeneration if variant == "rag-sequence" else RagTokenForGeneration
    reader = RagReader.__new__(RagReader)  # skip __init__ (it would download checkpoints)
    reader.variant = variant
    reader.device = torch.device("cpu")
    reader.model = cls(cfg).eval()
    reader.cfg = reader.model.config
    reader.dtype = torch.float32
    reader.tokenizer = _FakeTok()
    reader.num_beams = 2
    reader.max_answer_length = 6
    reader._ctx_cache = {}
    # Replace the DPR passage encoder (download) by random 16-d vectors.
    reader._encode_docs = lambda docs: torch.randn(len(docs), 16)
    return reader


DOCS = [{"pid": str(i), "title": f'"T{i}"', "text": f"text {i}"} for i in range(10)]


@pytest.mark.parametrize("variant", ["rag-sequence", "rag-token"])
@pytest.mark.parametrize("mode", ["dense", "uniform", "retriever"])
@pytest.mark.parametrize("k", [1, 3, 10])
def test_answer_shapes(variant, mode, k):
    reader = _tiny_reader(variant)
    questions = ["who wrote hamlet", "when was the eiffel tower built"]
    docs = [DOCS[:k], DOCS[k - 1::-1][:k]]
    answers = reader.answer(questions, docs, doc_scores=mode,
                            retriever_scores=[[1.0] * k, [2.0] * k])
    assert answers == ["answer", "answer"]
    # The context strings follow RAG's format and strip title quotes.
    ctx = reader.tokenizer.calls[0]
    assert len(ctx) == 2 * k
    assert ctx[0] == "T0 / text 0 // who wrote hamlet"


def test_no_context_baseline():
    reader = _tiny_reader("rag-sequence")
    assert reader.answer_without_context(["q1", "q2", "q3"]) == ["answer"] * 3


def test_mismatched_k_rejected():
    reader = _tiny_reader("rag-sequence")
    with pytest.raises(ValueError):
        reader.answer(["a", "b"], [DOCS[:2], DOCS[:3]])

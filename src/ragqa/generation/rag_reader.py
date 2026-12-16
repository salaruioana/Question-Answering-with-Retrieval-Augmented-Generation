"""Hugging Face RAG used as a *reader* over passages that WE retrieved.

How RAG works (Lewis et al., 2020)
----------------------------------
RAG = question encoder (DPR) + generator (BART-large). For a question x and k retrieved
passages z_1..z_k:

* each passage gets a retrieval score  s_i = q(x) . d(z_i)  (dot product of DPR embeddings),
  turned into a distribution p(z_i | x) = softmax(s)_i;
* the generator reads "title / passage // question" for EACH passage separately;
* the answer probability marginalises over passages:
    RAG-Sequence:  p(y|x) = sum_i p(z_i|x) * p(y | x, z_i)                (one passage per answer)
    RAG-Token:     p(y_t|x, y_<t) = sum_i p(z_i|x) * p(y_t | x, z_i, y_<t) (can switch per token)

Why we bypass HF's RagRetriever
-------------------------------
``RagRetriever`` only supports one dense FAISS index. We want to plug in ANY retriever (BM25,
DPR, hybrid, oracle) from the shared run files. ``generate()`` accepts precomputed
``context_input_ids`` and ``doc_scores``, so we build those ourselves.

``doc_scores`` modes (an ablation in itself):
* "dense"     (default) re-score the k given passages with RAG's own question encoder and the
              DPR passage encoder, exactly as RAG does internally. The retriever only decides
              WHICH passages are read; the weighting is identical across retrievers -> fair.
* "uniform"   all passages weighted equally.
* "retriever" use the retriever's raw scores (only meaningful for DPR; BM25 scores live on a
              different scale).

We use the NQ-fine-tuned checkpoints facebook/rag-sequence-nq and facebook/rag-token-nq
without further training (see docs/PLAN.md for the optional fine-tuning stretch goal).
"""

from __future__ import annotations

import torch

MODEL_IDS = {
    "rag-sequence": "facebook/rag-sequence-nq",
    "rag-token": "facebook/rag-token-nq",
}
CTX_ENCODER = "facebook/dpr-ctx_encoder-single-nq-base"


def _strip_quotes(title: str) -> str:
    # Same as RagRetriever.postprocess_docs: titles in psgs_w100 are sometimes quoted.
    if title.startswith('"'):
        title = title[1:]
    if title.endswith('"'):
        title = title[:-1]
    return title


class RagReader:
    def __init__(self, variant: str = "rag-sequence", device: str | None = None,
                 fp16: bool = True, num_beams: int = 4, max_answer_length: int = 32,
                 ctx_encoder: str = CTX_ENCODER):
        from transformers import RagSequenceForGeneration, RagTokenForGeneration, RagTokenizer

        if variant not in MODEL_IDS:
            raise ValueError(f"variant must be one of {list(MODEL_IDS)}")
        self.variant = variant
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        name = MODEL_IDS[variant]
        cls = RagSequenceForGeneration if variant == "rag-sequence" else RagTokenForGeneration

        self.tokenizer = RagTokenizer.from_pretrained(name)
        # No retriever attached: we always pass context_input_ids + doc_scores ourselves.
        self.model = cls.from_pretrained(name).to(self.device).eval()
        self.dtype = torch.float32
        if fp16 and self.device.type == "cuda":
            self.model = self.model.half()
            self.dtype = torch.float16
        self.cfg = self.model.config
        self.num_beams = num_beams
        self.max_answer_length = max_answer_length

        self._ctx_name = ctx_encoder
        self._ctx_tok = None
        self._ctx_enc = None
        self._ctx_cache: dict[str, torch.Tensor] = {}  # pid -> embedding (cpu, float32)

    # ------------------------------------------------------------------ inputs
    def _context_strings(self, question: str, docs: list[dict]) -> list[str]:
        """Exactly RAG's input format: '<title> / <text> // <question>'."""
        return [
            (_strip_quotes(d["title"]) + self.cfg.title_sep + d["text"] + self.cfg.doc_sep
             + question).replace("  ", " ")
            for d in docs
        ]

    def _encode_docs(self, docs: list[dict]) -> torch.Tensor:
        """DPR passage embeddings for the given docs, cached by pid (cheap: k <= 10 per question)."""
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast

        if self._ctx_enc is None:
            self._ctx_tok = DPRContextEncoderTokenizerFast.from_pretrained(self._ctx_name)
            self._ctx_enc = DPRContextEncoder.from_pretrained(self._ctx_name).to(self.device).eval()
            if self.dtype == torch.float16:
                self._ctx_enc = self._ctx_enc.half()
        missing = [d for d in docs if d["pid"] not in self._ctx_cache]
        if missing:
            enc = self._ctx_tok([d["title"] for d in missing], [d["text"] for d in missing],
                                truncation=True, max_length=256, padding=True,
                                return_tensors="pt").to(self.device)
            emb = self._ctx_enc(**enc).pooler_output.float().cpu()
            for d, e in zip(missing, emb):
                self._ctx_cache[d["pid"]] = e
        return torch.stack([self._ctx_cache[d["pid"]] for d in docs])

    def _doc_scores(self, questions: list[str], docs_per_q: list[list[dict]], mode: str,
                    retriever_scores: list[list[float]] | None) -> torch.Tensor:
        b, k = len(questions), len(docs_per_q[0])
        if mode == "uniform":
            return torch.zeros(b, k)
        if mode == "retriever":
            if retriever_scores is None:
                raise ValueError("doc_scores='retriever' needs retriever_scores")
            return torch.tensor(retriever_scores, dtype=torch.float32)
        if mode != "dense":
            raise ValueError(f"unknown doc_scores mode {mode!r}")
        q = self.tokenizer.question_encoder(questions, padding=True, truncation=True,
                                            max_length=64, return_tensors="pt").to(self.device)
        q_emb = self.model.rag.question_encoder(q["input_ids"],
                                                attention_mask=q["attention_mask"])[0]
        q_emb = q_emb.float().cpu()                                           # (b, 768)
        d_emb = torch.stack([self._encode_docs(docs) for docs in docs_per_q])  # (b, k, 768)
        return torch.bmm(q_emb.unsqueeze(1), d_emb.transpose(1, 2)).squeeze(1)  # (b, k)

    # ---------------------------------------------------------------- generate
    @torch.no_grad()
    def answer(self, questions: list[str], docs_per_q: list[list[dict]],
               doc_scores: str = "dense",
               retriever_scores: list[list[float]] | None = None) -> list[str]:
        """Answer a batch of questions, each with the SAME number k of passages.

        docs_per_q[i] = list of {"pid", "title", "text"} for question i (rank order).
        """
        k = len(docs_per_q[0])
        if any(len(d) != k for d in docs_per_q):
            raise ValueError("every question in a batch needs the same number of passages")

        contexts = [s for q, docs in zip(questions, docs_per_q)
                    for s in self._context_strings(q, docs)]
        enc = self.tokenizer.generator(contexts, max_length=self.cfg.max_combined_length,
                                       truncation=True, padding="longest", return_tensors="pt")
        scores = self._doc_scores(questions, docs_per_q, doc_scores, retriever_scores)

        # RagSequence's forward() (called inside generate for re-scoring) reads n_docs from the
        # config, so it must match k.
        self.model.config.n_docs = k
        out = self.model.generate(
            context_input_ids=enc["input_ids"].to(self.device),
            context_attention_mask=enc["attention_mask"].to(self.device),
            doc_scores=scores.to(self.device, dtype=self.dtype),
            n_docs=k,
            num_beams=self.num_beams,
            max_length=self.max_answer_length,
        )
        return [a.strip() for a in self.tokenizer.batch_decode(out, skip_special_tokens=True)]

    @torch.no_grad()
    def answer_without_context(self, questions: list[str]) -> list[str]:
        """Baseline: the SAME BART generator, but given only the question (no passages).

        Isolates the contribution of retrieval for exactly this generator. Note that the
        generator was trained with passages, so it is somewhat out of distribution here; the
        T5 closed-book model below is the stronger, fairer closed-book baseline.
        """
        enc = self.tokenizer.generator(questions, padding=True, truncation=True,
                                       max_length=64, return_tensors="pt").to(self.device)
        out = self.model.generator.generate(**enc, num_beams=self.num_beams,
                                            max_length=self.max_answer_length)
        return [a.strip() for a in self.tokenizer.batch_decode(out, skip_special_tokens=True)]

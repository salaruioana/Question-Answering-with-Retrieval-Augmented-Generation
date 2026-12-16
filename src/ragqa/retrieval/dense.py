"""Dense retrieval with DPR (Karpukhin et al., 2020) + exact FAISS inner-product search.

DPR uses two BERT encoders: one maps a question to a 768-d vector, the other maps a passage
(title + text) to a 768-d vector. Relevance = dot product. Passages are encoded once, offline;
at query time only the question is encoded and FAISS finds the nearest passage vectors.

We use the NQ-trained checkpoints, which are also the ones RAG was initialised from:
    facebook/dpr-question_encoder-single-nq-base
    facebook/dpr-ctx_encoder-single-nq-base

Corpus encoding is the expensive step (~1 h per 200k passages on a Colab T4). It is written in
shards so that a Colab disconnect only loses the current shard: re-running resumes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..io_utils import iter_jsonl
from . import Hits

CTX_MODEL = "facebook/dpr-ctx_encoder-single-nq-base"
Q_MODEL = "facebook/dpr-question_encoder-single-nq-base"


def _device(device: str | None):
    import torch

    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class DPRPassageEncoder:
    def __init__(self, model_name: str = CTX_MODEL, device: str | None = None,
                 fp16: bool = True, max_length: int = 256):
        import torch
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast

        self.device = _device(device)
        self.tok = DPRContextEncoderTokenizerFast.from_pretrained(model_name)
        self.model = DPRContextEncoder.from_pretrained(model_name).to(self.device).eval()
        if fp16 and self.device.type == "cuda":
            self.model = self.model.half()
        self.max_length = max_length
        self._torch = torch

    def encode(self, titles: list[str], texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        with self._torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(titles[i:i + batch_size], texts[i:i + batch_size],
                               truncation=True, max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                out.append(self.model(**enc).pooler_output.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)


class DPRQueryEncoder:
    def __init__(self, model_name: str = Q_MODEL, device: str | None = None,
                 fp16: bool = True, max_length: int = 64):
        import torch
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizerFast

        self.device = _device(device)
        self.tok = DPRQuestionEncoderTokenizerFast.from_pretrained(model_name)
        self.model = DPRQuestionEncoder.from_pretrained(model_name).to(self.device).eval()
        if fp16 and self.device.type == "cuda":
            self.model = self.model.half()
        self.max_length = max_length
        self._torch = torch

    def encode(self, questions: list[str], batch_size: int = 128) -> np.ndarray:
        out = []
        with self._torch.no_grad():
            for i in range(0, len(questions), batch_size):
                enc = self.tok(questions[i:i + batch_size], truncation=True,
                               max_length=self.max_length, padding=True,
                               return_tensors="pt").to(self.device)
                out.append(self.model(**enc).pooler_output.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), dtype=np.float32)


# ---------------------------------------------------------------------------
# Sharded, resumable corpus encoding
# ---------------------------------------------------------------------------

def _corpus_fingerprint(pids: list[str]) -> str:
    h = hashlib.sha1()
    for p in pids:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()


def encode_corpus(corpus_path: str | Path, out_dir: str | Path, shard_size: int = 50_000,
                  batch_size: int = 128, fp16: bool = True, model_name: str = CTX_MODEL) -> None:
    """Encode every passage of the corpus into ``out_dir/emb_XXXX.npy`` (float16) shards."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(iter_jsonl(corpus_path))
    pids = [r["pid"] for r in rows]
    meta_path = out_dir / "meta.json"
    fp = _corpus_fingerprint(pids)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["fingerprint"] != fp:
            raise RuntimeError(f"{out_dir} holds embeddings of a DIFFERENT corpus. "
                               "Delete the folder (or use a new --root) and re-run.")
    else:
        meta_path.write_text(json.dumps({"fingerprint": fp, "n": len(pids), "model": model_name,
                                         "shard_size": shard_size}))
        (out_dir / "pids.json").write_text(json.dumps(pids))

    n_shards = (len(rows) + shard_size - 1) // shard_size
    todo = [s for s in range(n_shards) if not (out_dir / f"emb_{s:04d}.npy").exists()]
    if not todo:
        print(f"[dpr] all {n_shards} shards already encoded")
        return
    enc = DPRPassageEncoder(model_name=model_name, fp16=fp16)
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731
    for s in tqdm(todo, desc="encoding shards"):
        chunk = rows[s * shard_size:(s + 1) * shard_size]
        emb = enc.encode([r["title"] for r in chunk], [r["text"] for r in chunk], batch_size)
        tmp = out_dir / f"emb_{s:04d}.tmp.npy"
        np.save(tmp, emb.astype(np.float16))
        tmp.rename(out_dir / f"emb_{s:04d}.npy")


def load_embeddings(out_dir: str | Path) -> tuple[list[str], np.ndarray]:
    out_dir = Path(out_dir)
    pids = json.loads((out_dir / "pids.json").read_text())
    shards = sorted(p for p in out_dir.glob("emb_*.npy") if ".tmp" not in p.name)
    emb = np.concatenate([np.load(p).astype(np.float32) for p in shards])
    if emb.shape[0] != len(pids):
        raise RuntimeError(f"{len(pids)} pids but {emb.shape[0]} embeddings: encoding incomplete")
    return pids, emb


class DenseIndex:
    """Exact maximum-inner-product search (IndexFlatIP). Exact search is affordable for a few
    hundred thousand passages and avoids approximation error in the comparison."""

    def __init__(self, pids: list[str], embeddings: np.ndarray):
        import faiss

        self.pids = pids
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    def search(self, query_emb: np.ndarray, k: int) -> list[Hits]:
        scores, idx = self.index.search(np.ascontiguousarray(query_emb, dtype=np.float32),
                                        min(k, len(self.pids)))
        return [[(self.pids[i], float(s)) for i, s in zip(ri, rs) if i >= 0]
                for ri, rs in zip(idx, scores)]

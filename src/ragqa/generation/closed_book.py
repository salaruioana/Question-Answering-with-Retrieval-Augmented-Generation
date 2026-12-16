"""Closed-book baseline: a seq2seq model answers from its parameters only (no retrieval).

google/t5-large-ssm-nq (Roberts et al., 2020, "How Much Knowledge Can You Pack Into the
Parameters of a Language Model?") is T5-large with salient-span-masking pre-training,
fine-tuned on NQ for closed-book QA. It is the natural "no retrieval" baseline: comparable
size to RAG's BART-large generator, trained on the same task, but without passages.
"""

from __future__ import annotations

import torch

T5_CLOSED_BOOK = "google/t5-large-ssm-nq"


class T5ClosedBook:
    def __init__(self, model_name: str = T5_CLOSED_BOOK, device: str | None = None,
                 num_beams: int = 4, max_answer_length: int = 32):
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device).eval()
        # T5 is numerically unstable in fp16; use bf16 only where the GPU supports it.
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.model = self.model.to(torch.bfloat16)
        self.num_beams = num_beams
        self.max_answer_length = max_answer_length

    @torch.no_grad()
    def answer(self, questions: list[str]) -> list[str]:
        enc = self.tok(questions, padding=True, truncation=True, max_length=64,
                       return_tensors="pt").to(self.device)
        out = self.model.generate(**enc, num_beams=self.num_beams,
                                  max_length=self.max_answer_length)
        return [a.strip() for a in self.tok.batch_decode(out, skip_special_tokens=True)]

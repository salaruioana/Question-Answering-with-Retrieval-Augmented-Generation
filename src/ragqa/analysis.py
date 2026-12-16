"""Error analysis: separate retrieval failures from generation failures.

For a retrieval-augmented prediction we know (a) whether the answer is correct (EM) and
(b) whether any of the k passages given to the generator contained a gold answer. That gives
four categories, which directly answer the project's "failure analysis" question:

    correct_with_evidence      correct, and the evidence was in the context
    correct_without_evidence   correct although no passage contained the answer
                               (parametric knowledge or a lucky paraphrase)
    retrieval_failure          wrong, and no passage contained the answer
    generation_failure         wrong although the answer WAS in the context (hallucination,
                               wrong span, distraction by other passages)
"""

from __future__ import annotations

CATEGORIES = (
    "correct_with_evidence",
    "correct_without_evidence",
    "retrieval_failure",
    "generation_failure",
)


def categorize(em: float, answer_in_context: bool) -> str:
    if em >= 1.0:
        return "correct_with_evidence" if answer_in_context else "correct_without_evidence"
    return "generation_failure" if answer_in_context else "retrieval_failure"

"""Retrievers. All of them return, per query, a ranked list of (pid, score) tuples, which the
scripts turn into the retrieval-run format of docs/DATA_CONTRACTS.md."""

Hits = list[tuple[str, float]]


def to_run_rows(qids: list[str], hits_per_query: list[Hits], method: str) -> list[dict]:
    """Convert retriever output to the shared run format."""
    return [
        {
            "qid": qid,
            "method": method,
            "hits": [{"pid": pid, "score": float(score), "rank": r + 1}
                     for r, (pid, score) in enumerate(hits)],
        }
        for qid, hits in zip(qids, hits_per_query)
    ]

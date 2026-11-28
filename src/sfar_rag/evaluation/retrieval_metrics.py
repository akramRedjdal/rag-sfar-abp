"""Retrieval metrics on the enriched benchmark, comparable across parsings / chunkings.

An annotated evidence passage is covered when each of its exact fragments has >= 60 % of its words
in the union of the retrieved texts (no page filter, so every corpus is judged alike). Per question:
hit (>= 1 evidence covered), recall (share of required evidence covered), sufficiency (every required
evidence of the annotated set covered). Reported at a fixed k AND at a fixed text budget, because
chunk sizes differ between corpora.

Caveat: corpora that REWRITE the source (e.g. the act cards of the tree approach) are under-estimated by this
word-overlap rule; compare them end to end (judge), not on these numbers.
"""
from __future__ import annotations

import numpy as np

from sfar_rag.evaluation import benchmark as E
from sfar_rag.generation import rag as P


def coverage(row: dict, texts: list[str], threshold: float = 0.6) -> tuple[bool, float, bool] | None:
    sets = row.get("evidence_sets") or []
    if not sets:
        return None
    pool = set()
    for t in texts:
        pool |= E._toks(t)
    evs = {e["evidence_id"]: e for e in row["evidence_current"]}

    def covered(e):
        frags = [f["text"] for f in e.get("exact_fragments") or []] or [e.get("exact_quote", "")]
        return all((not E._toks(f)) or len(E._toks(f) & pool) / len(E._toks(f)) >= threshold for f in frags)

    req = [eid for s in sets for eid in s["required_evidence_ids"] if eid in evs]
    cov = {eid for eid in req if covered(evs[eid])}
    suff = any(all(eid in cov for eid in s["required_evidence_ids"] if eid in evs) for s in sets)
    return bool(cov), len(cov) / len(set(req)), suff


def evaluate(rows: list[dict], retriever, k: int = 6, budget: int = 9000) -> dict:
    """`retriever` has .search(query, k) -> docs (what reaches the LLM) and, optionally,
    .exp.ranking(method, q) / .exp.docs for the budget variant."""
    rk, rb = [], []
    for row in rows:
        q = P.question_text(row["q"])
        top_k = [d.text for d in retriever.search(q, k=k)]
        a = coverage(row, top_k)
        if not a:
            continue
        rk.append(a + (sum(len(t) for t in top_k),))
        exp = getattr(retriever, "exp", None)
        if exp is not None:
            top_b, used = [], 0
            for i in exp.ranking(retriever.method, q):
                t = exp.docs[i].text
                if used + len(t) > budget and top_b:
                    break
                top_b.append(t)
                used += len(t)
            rb.append(coverage(row, top_b))
    m = lambda res, j: float(np.mean([r[j] for r in res])) if res else None
    return {"n": len(rk), "hit@k": m(rk, 0), "recall@k": m(rk, 1), "sufficiency@k": m(rk, 2),
            "contexte@k_car": m(rk, 3), "recall@budget": m(rb, 1), "sufficiency@budget": m(rb, 2)}

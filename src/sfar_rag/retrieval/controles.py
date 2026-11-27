"""Conditions de contrôle : methode aucune (LLM seul) / oracle (passages de référence du benchmark)."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace

class _Exp:
    def __init__(self, docs): self.docs = docs

class SansContexte:
    method = "aucune"
    def __init__(self): self.exp = _Exp([])
    def search(self, query, k=8): return []

class Oracle:
    method = "oracle"
    def __init__(self, bench_path: Path):
        from sfar_rag.evaluation import benchmark as E
        from sfar_rag.generation.rag import question_text
        self.by_question, docs = {}, {}
        for r in E.load_enriched(bench_path):
            ev = {e["evidence_id"]: e for e in r.get("evidence_current") or []}
            sets = [s for s in r.get("evidence_sets") or [] if s.get("required_evidence_ids")]
            ids = sets[0]["required_evidence_ids"] if sets else list(ev)
            chunks = []
            for eid in ids:
                e = ev.get(eid)
                if not e: continue
                text = "\n".join(f["text"] for f in e.get("exact_fragments") or []) or e.get("exact_quote") or ""
                if not text.strip(): continue
                sp = e.get("section_path"); section = " › ".join(sp) if isinstance(sp, list) else str(sp or "")
                d = SimpleNamespace(chunk_id=eid, doc_id=f"oracle__{eid}", text=text, doc_title=f"RFE — {section or 'référence'}",
                                    filename=f"#p{e.get('pdf_page', 0)}-{e.get('pdf_page', 0)}")
                docs[eid] = d; chunks.append(d)
            self.by_question[question_text(r["q"])] = chunks
        self.exp = _Exp(list(docs.values()))
    def search(self, query, k=8): return self.by_question.get(query, [])

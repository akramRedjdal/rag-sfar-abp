"""Parsing x chunking x retrieval experiments on the SAME PDF (guide_integral.pdf, V3.1),
evaluated on the enriched benchmark.

Corpora (parsing + chunking):
  ocr_chandra_v30 | structure   Chandra OCR Markdown (only the V3.0 conversion exists: proxy,
                                differs from V3.1 on pp. 120-122) -> project chunker
  pymupdf | structure           ours: native text + rebuilt tables, manifest blocks,
                                sections + one card per table row (+ linked allergy boxes)
  pymupdf | mots                same text, fixed windows of N words
  pdftotext | mots              plain text export (the basis of Samuel's tree), fixed windows
  pdftotext | actes             Samuel's decision tree (datathon-sfar-rag): one card per act
                                (molecules, doses, allergy, notes) + the R1.x recommendations

Retrievers: bm25 (project BM25+), dense (sentence-transformers, e5 prefixes), hybrid
(reciprocal rank fusion), rerank (cross-encoder on the hybrid top-30).

Every corpus item is a `Doc`; `Experiment.search()` returns objects with the attributes the
generation code expects (text, chunk_id, doc_id, doc_title, filename, linked_callout_ids).
"""
from __future__ import annotations

import hashlib
import html as htmllib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rag_sfar.retrieval.bm25 import BM25Index

PROJECT = Path(__file__).resolve().parents[3]
DATA = PROJECT / "data" / "rfe-3.1"
PDF = DATA / "source_integrale" / "guide_integral.pdf"


@dataclass
class Doc:
    chunk_id: str
    text: str
    index_text: str
    doc_title: str = ""
    filename: str = "guide_integral.pdf"
    doc_id: str = ""
    linked_callout_ids: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- corpora

def _words(text: str, n: int = 250, overlap: int = 50) -> list[str]:
    w = text.split()
    out, i = [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + n]))
        if i + n >= len(w):
            break
        i += n - overlap
    return out


def _html_tables_to_text(md: str) -> str:
    """Flatten HTML tables to readable lines (cells separated by ' | ')."""
    def table(m):
        rows = re.findall(r"<tr>(.*?)</tr>", m.group(0), re.S)
        lines = []
        for r in rows:
            cells = [htmllib.unescape(re.sub(r"<br>", " / ", c)) for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
            lines.append(" | ".join(re.sub(r"\s+", " ", c).strip() for c in cells))
        return "\n".join(lines)
    return re.sub(r"<table>.*?</table>", table, md, flags=re.S)


def corpus_pymupdf_structure() -> list[Doc]:
    out = []
    for line in (DATA / "index_bm25" / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        out.append(Doc(c["chunk_id"], c["text"], c["indexed_text"], c["doc_title"].split(" — ", 1)[-1],
                       c["filename"], c["doc_id"], c.get("linked_callout_ids") or []))
    return out   # references kept in the pool (callout targets) but excluded from ranking below


def corpus_pymupdf_mots(n: int = 250) -> list[Doc]:
    out = []
    for f in sorted((DATA / "pages_md").glob("page_*.md")):
        p = int(f.stem.split("_")[1])
        txt = _html_tables_to_text(re.sub(r"<!-- page \d+ -->", "", f.read_text(encoding="utf-8")))
        for k, w in enumerate(_words(txt, n)):
            out.append(Doc(f"pymu_p{p}_{k}", w, w, f"page {p}", f"guide_integral.pdf#p{p}-{p}", "pymupdf"))
    return out


def _pdftotext_pages() -> dict[int, str]:
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True).stdout).group(1))
    return {p: subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(PDF), "-"],
                              capture_output=True, text=True).stdout for p in range(1, n + 1)}


def corpus_pdftotext_mots(n: int = 250) -> list[Doc]:
    out = []
    for p, txt in _pdftotext_pages().items():
        for k, w in enumerate(_words(txt, n)):
            out.append(Doc(f"ptt_p{p}_{k}", w, w, f"page {p}", f"guide_integral.pdf#p{p}-{p}", "pdftotext"))
    return out


def corpus_chandra_structure(chandra_md: Path) -> list[Doc]:
    from rag_sfar.ingestion.chunker import chunk_document
    from rag_sfar.ingestion.loader import LoadedDocument, clean_chandra_markdown
    from rag_sfar.schemas import DocumentMetadata
    text = clean_chandra_markdown(chandra_md.read_text(encoding="utf-8"))
    meta = DocumentMetadata(doc_id="chandra_v30", title="RFE ABP V3.0 (Chandra)", filename="v30.pdf",
                            md_path="-", effective_year=2026, domains=["Infectiologie"])
    chunks = chunk_document(LoadedDocument(metadata=meta, text=text), strategy="table_aware_sota")
    return [Doc(c.chunk_id, c.text, c.indexed_text, c.section_path.split(" > ")[-1][:80], "v30.pdf#p1-121",
                "chandra_v30", list(c.linked_callout_ids))
            for c in chunks if not c.is_reference_section]


def corpus_arbre_actes(arbre_json: Path, export_txt: Path) -> list[Doc]:
    """Samuel's tree: one card per act (same fields his decision step shows) + R1.x blocks."""
    arbre = json.loads(arbre_json.read_text(encoding="utf-8"))
    out = []
    for partie in arbre["parties"]:
        for tab in partie.get("tableaux", []):
            allergie_tab = (tab.get("allergie") or {}).get("texte", "")
            for sec in tab.get("sections", []):
                for a in sec.get("actes", []):
                    roles = ", ".join(f"{m['nom']} ({m['role'].replace('_', ' ')})" for m in a.get("molecules", []))
                    al = a.get("allergie") or {}
                    lines = [f"{partie['titre']} › {tab['titre']} › {sec['titre']} › {a['libelle']}",
                             f"population : {a.get('population') or partie.get('population')}",
                             f"réponse : {a.get('reponse_canonique') or '?'}"]
                    if roles:
                        lines.append(f"molécules : {roles}")
                    if a.get("dose") or a.get("reinjection"):
                        lines.append(f"dose : {(a.get('dose') or '').replace(chr(10), ' / ')} ; réinjection : {(a.get('reinjection') or '').replace(chr(10), ' ')}")
                    if al.get("reponse_canonique") and al.get("origine") != "sans objet":
                        cond = "".join(f" ; si {c['si']} : {c['reponse_canonique']}" for c in al.get("conditions", []))
                        lines.append(f"si allergie aux bêtalactamines : {al['reponse_canonique']}{cond} ({al.get('texte', '')[:200]})")
                    elif allergie_tab:
                        lines.append(f"encadré allergie du tableau : {allergie_tab[:300]}")
                    for nt in a.get("notes", []):
                        lines.append(f"note : {nt}")
                    for k in a.get("renvois", []):
                        note = (a.get("renvois_notes") or {}).get(k) or (tab.get("notes") or {}).get(k)
                        if note:
                            lines.append(f"renvoi {k} : {note['texte'][:400]}")
                    for c in partie.get("consignes") or []:
                        lines.append(f"consigne : {(c.get('texte') if isinstance(c, dict) else str(c))[:300]}")
                    txt = "\n".join(lines)
                    out.append(Doc(a["id"], txt, txt, f"{partie['id']} {tab['titre'][:60]}", "guide_integral.pdf", "arbre"))
    # R1.x general recommendations, as Samuel's IndexChamp1 extracts them
    texte = export_txt.read_text(encoding="utf-8", errors="replace")
    d, f = re.search(r"^CHAMP 1\.", texte, re.M), re.search(r"^CHAMP 2\.", texte, re.M)
    texte = texte[d.start() if d else 0: f.start() if f else None]
    for m in re.finditer(r"(R1\.[\d.]+)\s*[–-]\s*(.+?)(?=\n\s*(?:GRADE|Avis d)|\nR1\.)", texte, re.S):
        txt = f"{m.group(1)} – {re.sub(r'\s+', ' ', m.group(2)).strip()}"
        out.append(Doc(f"r1_{m.group(1)}", txt, txt, f"Champ 1 {m.group(1)}", "guide_integral.pdf", "arbre"))
    return out


def _docling_pages() -> dict[int, str]:
    out = {}
    for f in sorted((DATA / "ocr_docling").glob("page_*.md")):
        out[int(f.stem.split("_")[1])] = re.sub(r"<!-- page \d+ -->", "", f.read_text(encoding="utf-8")).strip()
    return out


def corpus_docling_structure() -> list[Doc]:
    """OCR Docling Markdown (pipe tables), split by headings with the project chunker."""
    from rag_sfar.ingestion.chunker import chunk_document
    from rag_sfar.ingestion.loader import LoadedDocument
    from rag_sfar.schemas import DocumentMetadata
    pages = _docling_pages()
    text = "\n\n".join(pages[p] for p in sorted(pages))
    meta = DocumentMetadata(doc_id="docling_v31", title="RFE ABP V3.1 (OCR Docling)", filename="guide_integral.pdf",
                            md_path="-", effective_year=2026, domains=["Infectiologie"])
    chunks = chunk_document(LoadedDocument(metadata=meta, text=text), strategy="hierarchical_markdown")
    return [Doc(c.chunk_id, c.text, c.indexed_text, c.section_path.split(" > ")[-1][:80], "guide_integral.pdf",
                "docling_v31") for c in chunks if not c.is_reference_section]


def corpus_docling_mots(n: int = 250) -> list[Doc]:
    out = []
    for p, txt in _docling_pages().items():
        for k, w in enumerate(_words(txt, n)):
            out.append(Doc(f"docl_p{p}_{k}", w, w, f"page {p}", f"guide_integral.pdf#p{p}-{p}", "docling"))
    return out


class ApiEmbedder:
    """OpenAI-compatible embeddings API (e.g. mistral-embed) with the .encode() interface
    of sentence-transformers used by Experiment."""

    def __init__(self, client, model: str, batch: int = 64):
        self.client, self.model, self.batch = client, model, batch

    def encode(self, texts, batch_size=None, normalize_embeddings=True, show_progress_bar=False):
        out = []
        for i in range(0, len(texts), self.batch):
            chunk = [t[:12000] for t in texts[i:i + self.batch]]
            out += [d.embedding for d in self.client.embeddings.create(model=self.model, input=chunk).data]
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True) if normalize_embeddings else v


# ----------------------------------------------------------------------------- retrieval

class Experiment:
    """One corpus + its BM25 and dense indexes; search(method, query, k)."""

    def __init__(self, name: str, docs: list[Doc], dense_model=None, reranker=None,
                 rankable=None, cache_dir: Path | None = None, dense_name: str = ""):
        self.name, self.docs = name, docs
        self.by_id = {d.chunk_id: d for d in docs}
        self.rank_ids = [i for i, d in enumerate(docs) if rankable is None or rankable(d)]
        self.bm25 = BM25Index().build([docs[i].index_text for i in self.rank_ids])
        self.dense_model, self.reranker, self.dense_name = dense_model, reranker, dense_name
        self.emb = None
        if dense_model is not None:
            key = hashlib.sha1((dense_name + "".join(docs[i].index_text for i in self.rank_ids)).encode()).hexdigest()[:16]
            path = (cache_dir / f"emb_{key}.npy") if cache_dir else None
            if path and path.exists():
                self.emb = np.load(path)
            else:
                pre = "passage: " if "e5" in dense_name.lower() else ""   # e5 expects query:/passage: prefixes
                self.emb = dense_model.encode([f"{pre}{docs[i].index_text}" for i in self.rank_ids],
                                              batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, self.emb)
        self._qcache: dict[str, np.ndarray] = {}
        self._rcache: dict[tuple, list[int]] = {}

    def _qv(self, q: str) -> np.ndarray:
        if q not in self._qcache:
            pre = "query: " if "e5" in self.dense_name.lower() else ""
            self._qcache[q] = self.dense_model.encode([f"{pre}{q}"], normalize_embeddings=True)[0]
        return self._qcache[q]

    def ranking(self, method: str, q: str, n: int = 50) -> list[int]:
        """Indices into self.docs, best first (cached per method and query)."""
        key = (method, q, n)
        if key not in self._rcache:
            self._rcache[key] = self._ranking(method, q, n)
        return self._rcache[key]

    def _ranking(self, method: str, q: str, n: int = 50) -> list[int]:
        bm = [self.rank_ids[i] for i, _ in self.bm25.search(q, top_k=n)]
        if method == "bm25":
            return bm
        de = [self.rank_ids[i] for i in np.argsort(-(self.emb @ self._qv(q)))[:n]]
        if method == "dense":
            return de
        score: dict[int, float] = {}
        for ranking in (bm, de):
            for r, i in enumerate(ranking):
                score[i] = score.get(i, 0.0) + 1.0 / (60 + r + 1)
        hy = sorted(score, key=score.get, reverse=True)[:n]
        if method == "hybrid":
            return hy
        if method == "rerank":
            cand = hy[:30]
            s = self.reranker.predict([(q, self.docs[i].text[:1500]) for i in cand], batch_size=32, show_progress_bar=False)
            return [cand[j] for j in np.argsort(-np.asarray(s))]
        raise ValueError(method)

    def search(self, query: str, k: int = 6, method: str = "bm25", with_callouts: bool = True) -> list[Doc]:
        hits = [self.docs[i] for i in self.ranking(method, query)[:k]]
        out, seen = list(hits), {d.chunk_id for d in hits}
        if with_callouts:
            for d in hits:
                for cid in d.linked_callout_ids:
                    if cid not in seen and cid in self.by_id:
                        out.append(self.by_id[cid])
                        seen.add(cid)
        return out


class BoundRetriever:
    """Adapter with the `.search(query, k)` signature used by sfar_rag.generation.rag.run_pipeline."""

    def __init__(self, exp: Experiment, method: str, with_callouts: bool = True):
        self.exp, self.method, self.with_callouts = exp, method, with_callouts

    def search(self, query: str, k: int = 6):
        return self.exp.search(query, k=k, method=self.method, with_callouts=self.with_callouts)


class TimothimC8:
    """timothim's full "C8 frontier" retriever (rag_sfar.retrieval.pipeline.SfarRagRetriever, exact
    C8 config of evaluation/ablation.py) run on OUR V3.1 corpus (the 47 manifest blocks, same
    table_aware_sota chunker): BM25+ + char n-grams + dense (e5-small), DBSF+RRF fusion, query
    router + medical lexicon, soft metadata boost, cross-encoder rerank, CRAG multi-hop, neighbour
    and section-callout expansion, U-shape ordering. Same interface as Experiment."""

    def __init__(self, blocks, dense_name="intfloat/multilingual-e5-small",
                 reranker_name="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", final_top_k: int = 8,
                 facettes: str | Path | None = None, config: str = "C8", options: dict | None = None):
        from rag_sfar.evaluation.ablation import build_standard_ablation_configs
        from rag_sfar.ingestion.chunker import chunk_corpus
        from rag_sfar.retrieval.embedder import build_embedder
        from rag_sfar.retrieval.pipeline import SfarRagRetriever
        from rag_sfar.retrieval.reranker import build_reranker
        from rag_sfar.retrieval.subword import CharNgramIndex
        from rag_sfar.retrieval.vector_store import LocalVectorStore

        from sfar_rag.retrieval.facettes import DEFAULT, apply_facets
        self.facettes = apply_facets(Path(facettes) if facettes else DEFAULT)   # CRAG facets from the editable file

        chunks = chunk_corpus(blocks, strategy="table_aware_sota")
        texts = [c.indexed_text for c in chunks]
        embedder = build_embedder("sentence_transformer", dense_name, device="cpu")
        active = [i for i, c in enumerate(chunks) if not c.is_reference_section]
        vecs = embedder.embed_documents([texts[i] for i in active], batch_size=32)
        emb = np.zeros((len(chunks), vecs.shape[1]), dtype=np.float32)
        emb[active] = vecs
        store = LocalVectorStore(chunks=chunks, documents=[d.metadata for d in blocks], embeddings=emb,
                                 bm25=BM25Index().build(texts), manifest={"strategy": "table_aware_sota"},
                                 subword=CharNgramIndex().build(texts))
        self.retriever = SfarRagRetriever(store, embedder, build_reranker("cross_encoder", reranker_name, device="cpu"))
        self.cfg = next(c for c in build_standard_ablation_configs() if c.name.split("_")[0] == config)
        self.cfg.final_top_k = final_top_k
        for key, val in (options or {}).items():
            assert hasattr(self.cfg, key), key
            setattr(self.cfg, key, val)
        self.docs = [Doc(c.chunk_id, c.text, c.indexed_text, c.doc_title.split(" — ", 1)[-1], c.filename,
                         c.doc_id, list(c.linked_callout_ids)) for c in chunks]
        self.by_id = {d.chunk_id: d for d in self.docs}
        self._pos = {d.chunk_id: i for i, d in enumerate(self.docs)}
        self.rank_ids = [i for i, c in enumerate(chunks) if not c.is_reference_section]
        self._cache: dict[str, list[int]] = {}

    def ranking(self, method: str, q: str, n: int = 50) -> list[int]:
        if q not in self._cache:
            hits, _, _ = self.retriever.retrieve(q, config=self.cfg)
            self._cache[q] = [self._pos[h.chunk.chunk_id] for h in hits if h.chunk.chunk_id in self._pos]
        return self._cache[q][:n]

    def search(self, query: str, k: int = 8, method: str = "c8", with_callouts: bool = False) -> list[Doc]:
        # C8 already expands neighbours and section callouts itself: return its whole context
        return [self.docs[i] for i in self.ranking(method, query)]

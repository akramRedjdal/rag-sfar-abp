"""Export generation-grid runs (and the sfar-arbre runs of the tree approach) to the common evaluator format
(AlpaRagSfar/benchmark_evaluator): <run>/evaluator/<prompt>/{predictions.jsonl, run_manifest.json}.

Run with the evaluator's environment:
    ~/.venvs/sfar-eval/bin/python scripts/export_grid_for_evaluator.py --dataset <questions_enriched_draft.jsonl> \
        --grid data/rfe-3.1/experiences/generation
    ~/.venvs/sfar-eval/bin/python scripts/export_grid_for_evaluator.py --dataset ... \
        --samuel ~/datathon_ext/runs_samuel/complet --samuel-model mistral-small-latest
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sfar_evaluator.dataset import load_dataset
from sfar_evaluator.runs import new_run

PDF_SHA = "642ad1f1c2ae3a050d1165eb41caab9e0f418deb2770538afb2dc0005ced9e03"
MODES = {"P01": "zero_shot", "P02": "few_shot", "P03": "cot", "PEVAL": "evaluator answer_v1"}


def final_answer(raw: str) -> str:
    m = list(re.finditer(r"R[ÉE]PONSE(?:\s+FINALE)?\s*\**\s*:\s*\**", raw or "", re.I))
    return (raw[m[-1].end():] if m else raw or "").strip()


def write(out: Path, dataset, ids, system, preds, filters):
    out.mkdir(parents=True, exist_ok=True)
    manifest = new_run(dataset, ids, "V3.1", system, filters)
    (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for qid in ids:
            f.write(json.dumps(preds[qid], ensure_ascii=False) + "\n")
    print(f"{len(ids):4d} prédictions -> {out}")


def ctx_item(rank, cid, text, filename):
    item = {"rank": rank, "document_id": "SFAR_ABP_V3.1", "document_version": "V3.1", "chunk_id": cid,
            "text": text, "source_sha256": PDF_SHA}
    m = re.search(r"#p(\d+)-(\d+)", filename or "")
    if m and m.group(1) == m.group(2):
        item["pdf_page"] = int(m.group(1))
    return item


def export_grid(dataset, grid: Path):
    for run in sorted(p for p in grid.iterdir() if (p / "config.json").exists()):
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        corpus = {}
        for line in (run / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            corpus[c["chunk_id"]] = c
        for f in sorted(run.glob("P*.jsonl")):
            prompt = f.stem
            answers = {}
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if (r.get("raw") or "").strip():
                        answers[r["id"]] = r
            ids = [q for q in dataset.cases if q in answers]
            preds = {}
            for qid in ids:
                r = answers[qid]
                ctx = [ctx_item(i, cid, corpus[cid]["text"], corpus[cid].get("filename"))
                       for i, cid in enumerate(r.get("chunk_ids") or [], 1) if cid in corpus and corpus[cid]["text"].strip()]
                p = {"question_id": qid, "status": "success", "answer": final_answer(r["raw"]),
                     "latency_ms": round(1000 * (r.get("seconds") or 0), 1), "retrieved_contexts": ctx}
                if r.get("prompt_tokens") is not None:
                    p["usage"] = {"prompt_tokens": int(r["prompt_tokens"]), "completion_tokens": int(r["completion_tokens"] or 0)}
                if r.get("model_version"):
                    p["effective_model"] = r["model_version"]
                preds[qid] = p
            system = {"name": f"{run.name} / {prompt}", "method": "rag", "version": "grid-1",
                      "provider": cfg.get("provider"), "model": cfg.get("model"),
                      "parameters": {"temperature": 0, "k": cfg.get("k")}, "prompt_sha256": None,
                      "context_budget_bytes": None, "seed": None,
                      "configuration": {**cfg, "prompt": MODES.get(prompt, prompt)}}
            write(run / "evaluator" / prompt, dataset, ids, system, preds, {"origin": "grid", "excluded": "exemples few-shot"})


def export_samuel(dataset, run: Path, model: str, corpus: Path | None):
    cards = {}
    if corpus and corpus.exists():   # act cards (same text as the grid's "arbre" corpus)
        for line in corpus.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            cards[c["chunk_id"]] = c["text"]
    answers = {}
    for line in (run / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("erreur") and (r.get("texte") or "").strip():
                answers[f"ABP-LEG-{r['id']}"] = r
    ids = [q for q in dataset.cases if q in answers]
    preds = {}
    for qid in ids:
        r = answers[qid]
        tr = r.get("trace") or {}
        # candidates = one list per formalised query; flatten in rank order, dedupe by act id
        flat, seen = [], set()
        groups = tr.get("candidats") or []
        for g in (groups if groups and isinstance(groups[0], list) else [groups]):
            for c in g:
                if isinstance(c, dict) and c.get("id") not in seen:
                    seen.add(c.get("id"))
                    flat.append(c)
        ctx = [{"rank": i, "document_id": "SFAR_ABP_V3.1", "document_version": "V3.1", "chunk_id": str(c["id"]),
                "text": cards.get(c["id"], c.get("libelle", "")) or c["id"], "source_sha256": PDF_SHA}
               for i, c in enumerate(flat, 1)]
        preds[qid] = {"question_id": qid, "status": "success", "answer": r["texte"],
                      "latency_ms": round(1000 * (r.get("duree_s") or 0), 1), "retrieved_contexts": ctx}
    system = {"name": "sfar-arbre (approche arbre) : formalisation LLM + arbre d'actes + décision LLM", "method": "rag",
              "version": "sfar-arbre", "provider": "mistral", "model": model, "parameters": {"temperature": 0},
              "prompt_sha256": None, "context_budget_bytes": None, "seed": None,
              "configuration": {"parsing": "export texte (pdftotext) -> arbre d'actes", "chunking": "acte",
                                "retrieval": "LLM formalisation + BM25 + trigrammes", "generation": "décision LLM sur candidats"}}
    write(run / "evaluator" / "sfar-arbre", dataset, ids, system, preds, {"origin": "sfar-arbre"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--grid", type=Path)
    ap.add_argument("--samuel", type=Path)
    ap.add_argument("--samuel-model", default="mistral-small-latest")
    ap.add_argument("--samuel-corpus", type=Path, default=None, help="corpus.jsonl des fiches d'actes")
    a = ap.parse_args()
    dataset = load_dataset(a.dataset, tolerate_evidence_errors=True)
    if a.grid:
        export_grid(dataset, a.grid)
    if a.samuel:
        export_samuel(dataset, a.samuel, a.samuel_model, a.samuel_corpus)


if __name__ == "__main__":
    main()

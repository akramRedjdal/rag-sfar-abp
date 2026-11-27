"""Export answers to the common evaluator format (AlpaRagSfar/benchmark_evaluator):
predictions.jsonl + run_manifest.json. Requires `sfar_evaluator` (external/README.md)."""
from __future__ import annotations

import json
import re
from pathlib import Path

PDF_SHA = "642ad1f1c2ae3a050d1165eb41caab9e0f418deb2770538afb2dc0005ced9e03"


def final_answer(raw: str) -> str:
    m = list(re.finditer(r"R[ÉE]PONSE(?:\s+FINALE)?\s*\**\s*:\s*\**", raw or "", re.I))
    return (raw[m[-1].end():] if m else raw or "").strip()


def _ctx(rank: int, cid: str, text: str, filename: str | None) -> dict:
    item = {"rank": rank, "document_id": "SFAR_ABP_V3.1", "document_version": "V3.1", "chunk_id": cid,
            "text": text, "source_sha256": PDF_SHA}
    m = re.search(r"#p(\d+)-(\d+)", filename or "")
    if m and m.group(1) == m.group(2):
        item["pdf_page"] = int(m.group(1))
    return item


def _write(out: Path, dataset_path: Path, ids_answers: dict, system: dict, filters: dict) -> Path:
    from sfar_evaluator.dataset import load_dataset
    from sfar_evaluator.runs import new_run
    dataset = load_dataset(dataset_path, tolerate_evidence_errors=True)
    ids = [q for q in dataset.cases if q in ids_answers]
    out.mkdir(parents=True, exist_ok=True)
    edition = dataset.cases[ids[0]].edition if ids else "V3.1"
    manifest = new_run(dataset, ids, edition, system, filters)
    (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for qid in ids:
            f.write(json.dumps(ids_answers[qid], ensure_ascii=False) + "\n")
    return out


def export_run(run_dir: Path, dataset_path: Path, config: dict) -> Path:
    """results/<nom>/reponses.jsonl (+ corpus.jsonl) -> results/<nom>/evaluateur/."""
    corpus = {}
    if (run_dir / "corpus.jsonl").exists():
        for line in (run_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            corpus[c["chunk_id"]] = c
    preds = {}
    for line in (run_dir / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not (r.get("raw") or "").strip():
            continue
        ctx = []
        for cid in r.get("chunk_ids") or []:
            parts = [corpus[x] for x in cid.split("+") if x in corpus and corpus[x]["text"].strip()]
            if parts:
                ctx.append(_ctx(len(ctx) + 1, cid, "\n".join(x["text"] for x in parts), parts[0].get("filename")))
        p = {"question_id": r["id"], "status": "success", "answer": final_answer(r["raw"]),
             "latency_ms": round(1000 * (r.get("seconds") or 0), 1), "retrieved_contexts": ctx}
        if r.get("prompt_tokens") is not None:
            p["usage"] = {"prompt_tokens": int(r["prompt_tokens"]), "completion_tokens": int(r["completion_tokens"] or 0)}
        if r.get("model_version"):
            p["effective_model"] = r["model_version"]
        preds[r["id"]] = p
    gen = config.get("generation", {})
    system = {"name": config["nom"], "method": "rag", "version": "sfar-rag-0.1", "provider": gen.get("fournisseur"),
              "model": gen.get("modele"), "parameters": {"temperature": gen.get("temperature", 0),
                                                         "k": config.get("recherche", {}).get("k")},
              "prompt_sha256": None, "context_budget_bytes": None, "seed": None, "configuration": config}
    return _write(run_dir / "evaluateur", dataset_path, preds, system, {"origin": "sfar-rag", "config": config["nom"]})


def export_sfar_arbre(run_dir: Path, bench_dir: Path, dataset_path: Path, config: dict, cards: dict[str, str]) -> Path:
    """Samuel's sfar-arbre output (reponses.jsonl) -> results/<nom>/evaluateur/."""
    preds = {}
    for line in (bench_dir / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("erreur") or not (r.get("texte") or "").strip():
            continue
        tr = r.get("trace") or {}
        flat, seen = [], set()
        groups = tr.get("candidats") or []
        for g in (groups if groups and isinstance(groups[0], list) else [groups]):
            for c in g:
                if isinstance(c, dict) and c.get("id") not in seen:
                    seen.add(c.get("id"))
                    flat.append(c)
        ctx = [{"rank": i, "document_id": "SFAR_ABP_V3.1", "document_version": "V3.1", "chunk_id": str(c["id"]),
                "text": cards.get(c["id"], c.get("libelle", "")) or str(c["id"]), "source_sha256": PDF_SHA}
               for i, c in enumerate(flat, 1)]
        preds[f"ABP-LEG-{r['id']}"] = {"question_id": f"ABP-LEG-{r['id']}", "status": "success", "answer": r["texte"],
                                       "latency_ms": round(1000 * (r.get("duree_s") or 0), 1), "retrieved_contexts": ctx}
    gen = config.get("generation", {})
    system = {"name": config["nom"], "method": "rag", "version": "sfar-arbre", "provider": gen.get("fournisseur"),
              "model": gen.get("modele"), "parameters": {"temperature": 0}, "prompt_sha256": None,
              "context_budget_bytes": None, "seed": None, "configuration": config}
    return _write(run_dir / "evaluateur", dataset_path, preds, system, {"origin": "sfar-arbre", "config": config["nom"]})

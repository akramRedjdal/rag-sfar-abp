"""Self-contained HTML page for physicians: compare chosen systems question by question.

For each benchmark question: question, validated reference (mandatory claims, forbidden claims,
information to ask), annotated evidence, and for each system its answer, the common judge's
verdict (strict success, critical error, justifications) and the passages it sent to the LLM
(those containing an expected evidence are flagged). Filters + a physician opinion per question,
saved in the browser and exportable as CSV.

Usage:
    python scripts/revue_medecins.py --juge <texte du dossier jugement_*> [--systemes run1 run2 ...] [--top 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sfar_rag.evaluation import benchmark as E  # noqa: E402
from sfar_rag.evaluation.retrieval_metrics import coverage  # noqa: E402

RES = ROOT / "results"


def strict(dec: dict) -> bool | None:
    c, k, b, x = (dec.get(n) or {} for n in ("correctness", "completeness", "behavior", "critical_error"))
    if not dec or any(d.get("state") == "undetermined" for d in (c, k, b, x)):
        return None
    return (c.get("state") == "not_applicable" or c.get("score") == 2) and k.get("score") == 2 \
        and b.get("score") == 1 and x.get("present") is False


def load_system(run: Path, juge: str | None):
    jdirs = [d for d in run.glob("jugement_*") if (d / "evaluations.jsonl").exists() and (not juge or juge in d.name)]
    if not jdirs:
        return None
    dec = {}
    for l in (jdirs[0] / "evaluations.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        if e.get("decision"):
            dec[e["question_id"]] = e["decision"]
    preds = {}
    for l in (run / "evaluateur" / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(l)
        preds[p["question_id"]] = p
    raw = {}
    if (run / "reponses.jsonl").exists():
        for l in (run / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                raw[r["id"]] = r.get("raw") or ""
    vals = [strict(d) for d in dec.values()]
    vals = [v for v in vals if v is not None]
    return {"dec": dec, "preds": preds, "raw": raw, "reussite": sum(vals) / len(vals) if vals else None,
            "juge": jdirs[0].name.removeprefix("jugement_")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--juge", default=None)
    ap.add_argument("--systemes", nargs="*", default=None)
    ap.add_argument("--top", type=int, default=0, help="garder les N meilleurs (réussite stricte) + approche arbre")
    ap.add_argument("--out", type=Path, default=RES / "_revue" / "revue_medecins.html")
    a = ap.parse_args()

    runs = [RES / s for s in a.systemes] if a.systemes else sorted(p for p in RES.iterdir() if p.is_dir() and not p.name.startswith("_"))
    systems = {r.name: s for r in runs if (s := load_system(r, a.juge))}
    if a.top:
        best = sorted((n for n in systems if n != "samuel_sfar_arbre"), key=lambda n: -(systems[n]["reussite"] or 0))[: a.top]
        systems = {n: systems[n] for n in best + (["samuel_sfar_arbre"] if "samuel_sfar_arbre" in systems else [])}
    if not systems:
        raise SystemExit("aucun système jugé")
    rows = {r["question_id"]: r for r in E.load_enriched(ROOT / "data/benchmark/questions_enriched_draft.jsonl")}
    sids = {n: f"S{i}" for i, n in enumerate(systems, 1)}

    items = []
    for qid, row in rows.items():
        if not any(qid in s["preds"] for s in systems.values()):
            continue
        evs = row["evidence_current"]
        union, pipes = set(), {}
        for name, s in systems.items():
            p = s["preds"].get(qid)
            if not p:
                continue
            d = s["dec"].get(qid, {})
            ctx = []
            for c in p.get("retrieved_contexts") or []:
                ids = [e["evidence_id"] for e in evs if (coverage({"evidence_sets": [{"required_evidence_ids": [e["evidence_id"]]}],
                                                                   "evidence_current": [e]}, [c["text"]]) or (0, 0, False))[2]]
                union |= set(ids)
                ctx.append({"texte": c["text"], "preuve": bool(ids)})
            cov = coverage(row, [c["texte"] for c in ctx])
            just = " · ".join(f"{lab} : {(d.get(k) or {}).get('justification', '')}" for k, lab in
                              [("correctness", "Exactitude"), ("completeness", "Complétude"), ("behavior", "Comportement"),
                               ("critical_error", "Sécurité")] if (d.get(k) or {}).get("justification"))
            notes = {lab: (d.get(k) or {}).get("score") for k, lab in [("correctness", "exactitude"), ("completeness", "complétude"), ("behavior", "comportement")]}
            pipes[sids[name]] = {"reponse": p.get("answer") or "", "brut": s["raw"].get(qid, "") if s["raw"].get(qid, "").strip() != (p.get("answer") or "").strip() else "",
                                 "juste": strict(d), "critique": (d.get("critical_error") or {}).get("present"),
                                 "justification": just, "faits": {k: v for k, v in notes.items() if v is not None},
                                 "contextes": ctx, "suffisant": cov[2] if cov else None}
        ref = row["reference_answer"]
        items.append({
            "id": qid, "leg": row["legacy_id"], "titre": row["legacy"].get("title", ""),
            "question": row["proposed"]["question"], "choix": row["proposed"]["choices"] or {},
            "qcm_attendu": row["proposed"]["mcq_correct_option"], "categorie": row["classification"]["primary_category"],
            "population": row["classification"]["adult_or_pediatric"], "risque": row["classification"]["clinical_risk"],
            "comportement": row["proposed"]["expected_behavior"], "ref_courte": ref["short_answer"], "ref_detail": ref["narrative_fr"],
            "faits": [{"id": c["claim_id"], "texte": c["text_fr"]} for c in ref["mandatory_claims"]],
            "interdites": [c["text_fr"] for c in ref.get("forbidden_claims") or []],
            "manquantes": ref.get("required_missing_information") or [],
            "preuves": [{"id": e["evidence_id"], "page": e["pdf_page"], "section": " › ".join(e.get("section_path") or []),
                         "texte": e.get("exact_quote") or "",
                         "lecture": (e.get("table_coordinates") or {}).get("cell_reading_fr", "") if isinstance(e.get("table_coordinates"), dict) else ""} for e in evs],
            "suffisant": any(v.get("suffisant") for v in pipes.values()), "retrouves": [{"preuves": sorted(union)}], "pipelines": pipes})
    items.sort(key=lambda x: int(x["leg"][1:]))
    data = {"items": items, "chunks": {},
            "systemes": [{"id": sids[n], "label": n.replace("__", " · "), "reussite": s["reussite"]} for n, s in systems.items()],
            "meta": {"juge": next(iter(systems.values()))["juge"]}}
    tpl = (ROOT / "scripts" / "revue_template.html").read_text(encoding="utf-8")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(f"{len(systems)} systèmes, {len(items)} questions -> {a.out}")


if __name__ == "__main__":
    main()

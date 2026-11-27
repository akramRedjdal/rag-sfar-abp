"""Rend observations_abp_enriched.jsonl (30 cas cliniques réels, réf. V2.0) lisible par l'évaluateur commun :
exact_fragments vides -> un fragment = exact_quote ; doc_id 'SFAR_ABP_V2.0_2024' -> 'SFAR_ABP_V2.0' (manifest)."""
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        for k in ("evidence_current", "evidence_2024", "evidence_v30"):
            for e in r.get(k) or []:
                if e.get("doc_id", "").startswith("SFAR_ABP_V2.0"):
                    e["doc_id"] = "SFAR_ABP_V2.0"
                claims = [c["claim_id"] for c in (r.get("reference_answer") or {}).get("mandatory_claims", [])
                          if e.get("evidence_id") in (c.get("evidence_ids") or [])]
                e.setdefault("evidence_role", "regimen")
                e.setdefault("verification_status", "quote_pdftotext_v2.0")   # citation pdftotext, non revérifiée sur rendu
                e.setdefault("verification_method", e.get("locator_basis") or "pdftotext -layout")
                e.setdefault("claim_ids_supported", claims)
                q = e.get("exact_quote") or ""
                if not e.get("exact_fragments") and q:
                    e["exact_fragments"] = [{"line_start": 1, "line_end": 1, "offset_start": 0, "offset_end": len(q), "text": q}]
        r["evidence_sets"] = [{"set_id": s.get("set_id"), "operator": "AND",
                               "required_evidence_ids": s.get("required_evidence_ids") or s.get("evidence_ids") or []}
                              for s in r.get("evidence_sets") or [] if s.get("required", True)]
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
print("->", dst)

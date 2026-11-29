"""Génère results/RESULTATS.md à partir des jugements et des scores (ne pas éditer le .md à la main)."""
import collections, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; JUGE = "jugement_mistral_mistral-medium-latest"
OBS = ROOT / "data/benchmark/externe/observations_abp.jsonl"
CAMPAGNES = [("03_benchmark_valide_qwen", "Benchmark validé (200 questions, 193 évaluées) · Qwen 3.8-27b"),
             ("04_validation_externe", "Validation externe · 30 cas simulés et 62 questions à champs · Qwen 3.8-27b"),
             ("02_benchmark_171_qwen", "Benchmark historique (171 questions) · Qwen 3.8-27b")]
def juge(run):
    f = run / JUGE / "evaluations.jsonl"
    if not f.exists(): return None
    decisions = {}
    for path in (f, run / "complement_mistral" / JUGE / "evaluations.jsonl"):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    decisions[row["question_id"]] = row.get("decision")
    d = list(decisions.values())
    v = [decision for decision in d if decision]
    if not v: return {"n": len(d), "valides": 0}
    ok = sum(x["correctness"]["score"] == 2 and x["completeness"]["score"] == 2 and x["behavior"]["score"] == 1 and not x["critical_error"]["present"] for x in v)
    return {"n": len(d), "valides": len(v), "stricte": ok / len(v), "crit": sum(bool(x["critical_error"]["present"]) for x in v) / len(v)}
def conduite(run):
    rep, sc = run / "reponses.jsonl", ROOT / "scripts/eval_observations.py"
    if not (rep.exists() and sc.exists() and OBS.exists()): return None
    out = subprocess.run([sys.executable, str(sc), str(OBS), str(rep)], capture_output=True, text=True).stdout
    return collections.Counter(l.split()[1] for l in out.splitlines() if len(l.split()) > 1 and l.split()[1] in ("correct", "incorrect", "retrieval_failure")) or None
def champs(run):
    f = run / "score_champs.json"
    if not f.exists(): return None
    d = json.loads(f.read_text(encoding="utf-8")); return {"ok": sum(r["ok"] for r in d.values()), "n": len(d), "danger": sum(r["danger"] for r in d.values())}
LIBELLES = [  # (motif dans le nom du run, configuration lisible) : le premier trouvé gagne
    ("obs30_immediat", "Essai interrompu (vide)"),
    ("obs30__timothim_c8_acte", "30 cas · RAG C8 + acte du guide (chat)"),
    ("tous_abp__timothim_c8_acte", "62 questions · RAG C8 + acte du guide (chat)"),
    ("timothim_c8_acte", "RAG C8 + acte du guide (chat)"),
    ("obs30__aucune", "30 cas · LLM seul (sans RAG)"),
    ("obs30__oracle", "30 cas · Oracle (passages de référence)"),
    ("obs30__timothim_c8", "30 cas · RAG C8 (retenu)"),
    ("tous_abp__aucune", "62 questions · LLM seul (sans RAG)"),
    ("oracle_section", "62 questions · Oracle approché (C8 guidé par la rubrique)"),
    ("aucune", "LLM seul (sans RAG)"),
    ("oracle", "Oracle (passages de référence)"),
    ("c10_crag", "C10 + CRAG (contexte coupé à 12 000 car.)"),
    ("c10__production_thinking", "C10, protocole production + raisonnement"),
    ("c10__production", "C10, protocole production (sans raisonnement)"),
    ("tous_abp__c10", "C10 · 62 questions à champs"),
    ("tous_abp", "RAG C8 · 62 questions à champs"),
    ("c10__P02", "C10 + P02 (contexte 30 000 car.)"),
    ("mdrag", "MD-RAG (run externe)"),
    ("samuel_sfar_arbre", "Approche arbre"),
    ("timothim_c8", "RAG C8 + lexique cliniciens (retenu)"),
]
def libelle(nom):
    return next((lab for motif, lab in LIBELLES if motif in nom), nom)

pct = lambda x: f"{x:.0%}".replace("%", " %") if x is not None else "—"
L = ["# Résultats", "", "Généré par `python3 scripts/resume_resultats.py` ; ne pas éditer à la main.",
     "Juge : mistral-medium. Réussite stricte = exact + complet + comportement adapté + aucune erreur critique.", ""]
for dossier, titre in CAMPAGNES:
    base = RES / dossier
    if not base.exists(): continue
    L += [f"## {titre}", "", f"Dossier : `results/{dossier}/`", "", "| Configuration | Run | Réponses | Jugés | Réussite stricte | Erreurs critiques | Sans LLM |", "|---|---|---|---|---|---|---|"]
    for run in sorted(p for p in base.iterdir() if p.is_dir() and not any(m in p.name for m in ("_reecriture", "_rattachement"))):
        nrep = sum(1 for _ in open(run / "reponses.jsonl", encoding="utf-8")) if (run / "reponses.jsonl").exists() else 0
        j, sans = juge(run), "—"
        c = conduite(run) if "obs30" in run.name else None
        if c: sans = f"{c['correct']} correctes · {c['incorrect']} fausses · {c['retrieval_failure']} abstentions"
        ch = champs(run)
        if ch: sans = f"{ch['ok']}/{ch['n']} justes · {ch['danger']} dangereuses"
        L.append(f"| {libelle(run.name)} | `{run.name}` | {nrep} | {f'{j[chr(118)+chr(97)+chr(108)+chr(105)+chr(100)+chr(101)+chr(115)]}/{j[chr(110)]}' if j else '—'} | {pct(j.get('stricte')) if j else '—'} | {pct(j.get('crit')) if j else '—'} | {sans} |")
    L.append("")
rap = RES / "rapports"
if rap.exists():
    L += ["## Rapports HTML", ""] + [f"- `results/rapports/{p.parent.name}/report.html`" for p in sorted(rap.glob("*/report.html"))] + [""]
L += ["## Campagne du 26/11 (mistral-small, benchmark historique)", "", "`results/01_campagne_26-11_mistral/` : synthèse d'origine `RESULTATS.md`, matrices `_matrice/`.", ""]
(RES / "RESULTATS.md").write_text("\n".join(L), encoding="utf-8"); print("->", RES / "RESULTATS.md")

# ---- page HTML (results/RESULTATS.html), générée à partir de RESULTATS.md
import html as _H, re as _re
def _inline(t):
    t = _H.escape(t)
    t = _re.sub(r"`results/(rapports/[^`]+/report\.html)`", r'<a href="\1">\1</a>', t)
    return _re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
_out, _tab = [], False
for _l in (RES / "RESULTATS.md").read_text(encoding="utf-8").splitlines():
    if _l.startswith("|"):
        _c = [x.strip() for x in _l.strip("|").split("|")]
        if set("".join(_c)) <= set("-"): continue
        _out.append(("<table><tr>" + "".join(f"<th>{_inline(x)}</th>" for x in _c)) if not _tab else ("<tr>" + "".join(f"<td>{_inline(x)}</td>" for x in _c)))
        _out[-1] += "</tr>"; _tab = True; continue
    if _tab: _out.append("</table>"); _tab = False
    if _l.startswith("# "): _out.append(f"<h1>{_inline(_l[2:])}</h1>")
    elif _l.startswith("## "): _out.append(f"<h2>{_inline(_l[3:])}</h2>")
    elif _l.startswith("- "): _out.append(f"<li>{_inline(_l[2:])}</li>")
    elif _l.strip(): _out.append(f"<p>{_inline(_l)}</p>")
if _tab: _out.append("</table>")
_css = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 16px;color:#1E2633;background:#fff}"
        "h1{color:#242F60;border-bottom:4px solid #EA4E36;padding-bottom:6px}h2{color:#242F60;margin-top:32px}"
        "table{border-collapse:collapse;width:100%;font-size:14px}th{background:#242F60;color:#fff;text-align:left}"
        "th,td{padding:6px 10px;border-bottom:1px solid #D9DEE8}tr:hover td{background:#E2F4F4}"
        "code{background:#F3F5F9;padding:1px 4px;border-radius:4px}a{color:#1D7C7C}")
(RES / "RESULTATS.html").write_text('<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Résultats RAG SFAR</title>'
    f"<style>{_css}</style></head><body>" + "\n".join(_out) + "</body></html>", encoding="utf-8")
print("->", RES / "RESULTATS.html")

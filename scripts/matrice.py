"""Comparison matrices + figures for the slides: results/_matrice/ and results/RESULTATS.md.

1. Retrieval matrix (corpus x method): sufficiency of the annotated evidence, no LLM
   (from results/<config>/recherche.json, written by `sfar-rag recherche`).
2. Systems matrix (retrieval combination x prompt):
   - always: objective automatic indicators (no judge): MCQ accuracy (exact letter, 31 valid MCQs),
     "no prophylaxis" accuracy (NEGATION questions), median answer length;
   - when a judge has run (results/<system>/jugement_<juge>/): the common evaluator's metrics
     (strict success, correctness, completeness, behaviour, critical errors).

Usage: python scripts/matrice.py [--juge <sous-chaîne du dossier jugement_*>]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sfar_rag.evaluation import benchmark as E  # noqa: E402

RES = ROOT / "results"
OUT = RES / "_matrice"
PROMPTS = ["P01", "P02", "P03", "PEVAL", "PTIM"]
PROMPT_LABEL = {"P01": "P01 zero-shot", "P02": "P02 few-shot", "P03": "P03 CoT", "PEVAL": "PEVAL (évaluateur)",
                "PTIM": "PTIM (timothim)"}
CORPUS_LABEL = {"pymupdf_structure": "PyMuPDF · structure SFAR", "pymupdf_mots": "PyMuPDF · 250 mots",
                "pdftotext_mots": "pdftotext · 250 mots", "docling_structure": "OCR Docling · titres",
                "docling_mots": "OCR Docling · 250 mots", "arbre_actes": "Arbre d'actes (approche arbre)"}
# sequential single-hue ramp (validated palette, blue 100 -> 650)
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96"]


def heatmap(df: pd.DataFrame, title: str, path: Path, fmt="{:.0%}", note: str = "") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", RAMP)
    fig, ax = plt.subplots(figsize=(1.6 * len(df.columns) + 3.2, 0.55 * len(df) + 1.8))
    vals = df.astype(float).values
    im = ax.imshow(vals, cmap=cmap, vmin=pd.Series(vals.ravel()).min(), vmax=pd.Series(vals.ravel()).max(), aspect="auto")
    ax.set_xticks(range(len(df.columns)), df.columns, fontsize=9)
    ax.set_yticks(range(len(df.index)), df.index, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks([x - 0.5 for x in range(1, len(df.columns))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(df.index))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    vmin, vmax = im.get_clim()
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if pd.isna(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=9, color="#666666")
                continue
            dark = (v - vmin) / ((vmax - vmin) or 1) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9, color="white" if dark else "#1d2330")
    ax.set_title(title, loc="left", fontsize=11, color="#1d2330")
    if note:
        fig.text(0.01, 0.01, note, fontsize=7.5, color="#5d6676")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def scatter(df: pd.DataFrame, path: Path) -> None:
    """Strict success (y) vs critical errors (x): top-left = best and safest."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6.5))
    fam = lambda r: ("approche arbre" if "approche arbre" in r.combinaison else "timothim C8" if "timothim" in r.combinaison
                     else "embedding API" if "mistral-embed" in r.combinaison else "autres")
    colors = {"autres": "#9aa3b2", "embedding API": "#00b894", "timothim C8": "#f47230", "approche arbre": "#257de0"}
    for f, c in colors.items():
        d = df[df.apply(fam, axis=1) == f]
        ax.scatter(d["erreurs critiques (juge)"] * 100, d["réussite stricte (juge)"] * 100, s=60, color=c, label=f,
                   edgecolor="white", linewidth=1.5, zorder=3)
    best = df.sort_values("réussite stricte (juge)", ascending=False).head(5)
    for _, r in pd.concat([best, df[df.combinaison.str.contains("approche arbre")]]).drop_duplicates().iterrows():
        lab = r.combinaison.replace("PyMuPDF · ", "").replace("structure SFAR", "structure") + f" · {r.prompt.split()[0]}"
        ax.annotate(lab, (r["erreurs critiques (juge)"] * 100, r["réussite stricte (juge)"] * 100), fontsize=7.5,
                    xytext=(6, 4), textcoords="offset points", color="#333333")
    ax.set_xlabel("Erreurs critiques (%) — plus à gauche = plus sûr")
    ax.set_ylabel("Réussite stricte (%) — plus haut = mieux")
    ax.grid(color="#e6e6e6", linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Tous les systèmes jugés (juge commun v3, mistral-medium)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def retrieval_matrix() -> pd.DataFrame | None:
    rows = []
    for f in RES.glob("*/recherche.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        c = d["config"]
        r = c["recherche"]
        meth = r["methode"] + (" + encadrés" if r.get("encadres") else "") + (f" [{r['embedding']}]" if r.get("embedding") else (" [e5-small]" if r["methode"] in ("dense", "hybrid", "rerank") else ""))
        rows.append({"corpus": CORPUS_LABEL.get(c["corpus"], c["corpus"]), "méthode": meth,
                     "sufficiency@k": d["sufficiency@k"], "sufficiency@budget": d.get("sufficiency@budget"),
                     "hit@k": d["hit@k"], "recall@k": d["recall@k"], "contexte (car.)": d["contexte@k_car"]})
    return pd.DataFrame(rows) if rows else None


def system_rows(juge: str | None) -> pd.DataFrame:
    rows_b = {r["question_id"]: r for r in E.load_enriched(ROOT / "data/benchmark/questions_enriched_draft.jsonl")}
    judged = judge_metrics(juge)
    out = []
    for run in sorted(p for p in RES.iterdir() if p.is_dir() and not p.name.startswith("_")):
        cfg_f = run / "config.yaml"
        if not cfg_f.exists():
            continue
        import yaml
        cfg = yaml.safe_load(cfg_f.read_text(encoding="utf-8"))
        if cfg.get("systeme") == "sfar-arbre":
            answers = {}
            for l in (run / "sfar_arbre" / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                if not r.get("erreur") and (r.get("texte") or "").strip():
                    answers[f"ABP-LEG-{r['id']}"] = r["texte"]
            combo, prompt = "approche arbre · sfar-arbre complet", "pipeline approche arbre"
        else:
            if not (run / "reponses.jsonl").exists():
                continue
            answers = {}
            for l in (run / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    if (r.get("raw") or "").strip():
                        answers[r["id"]] = r.get("answer") or r["raw"]
            rr = cfg["recherche"]
            combo = f"{CORPUS_LABEL.get(cfg['corpus'], cfg['corpus'])} · {rr['methode']}" + (" + encadrés" if rr.get("encadres") else "") \
                + (f" [{rr['embedding']}]" if rr.get("embedding") else (" [e5-small]" if rr["methode"] in ("dense", "hybrid", "rerank") else ""))
            prompt = PROMPT_LABEL.get(cfg["generation"]["prompt"], cfg["generation"]["prompt"])
        mcq_ok = mcq_n = neg_ok = neg_n = 0
        lengths = []
        for qid, ans in answers.items():
            row = rows_b.get(qid)
            if not row:
                continue
            p = row["proposed"]
            lengths.append(len(ans))
            if p["mcq_option_status"] == "single_supported":
                mcq_n += 1
                mcq_ok += E.mcq_letter(ans, p["choices"]) == p["mcq_correct_option"]
            elif row["classification"]["primary_category"] == "NEGATION" and p["expected_behavior"] == "answer_with_evidence":
                neg_n += 1
                neg_ok += bool(re.search(r"pas d.?(?:antibioprophylaxie|abp)|aucune antibioprophylaxie|non recommand",
                                         ans.lower().replace("’", "'")))
        rec = {"combinaison": combo, "prompt": prompt, "n": len(answers),
               "QCM exacts": mcq_ok / mcq_n if mcq_n else None,
               "« Pas d'ABP » justes": neg_ok / neg_n if neg_n else None,
               "longueur médiane (car.)": float(pd.Series(lengths).median()) if lengths else None}
        rec.update(judged.get(run.name, {}))
        out.append(rec)
    return pd.DataFrame(out)


def judge_metrics(juge: str | None) -> dict[str, dict]:
    """Run the common evaluator's report on every judged run and return its rates per system."""
    dirs = sorted(d for d in RES.glob("*/jugement_*") if (d / "evaluations.jsonl").exists() and (not juge or juge in d.name))
    if not dirs:
        return {}
    rep = OUT / "rapport_juge"
    subprocess.run([sys.executable, "-m", "sfar_evaluator", "report", "--runs", *map(str, dirs), "--output-dir", str(rep)],
                   check=False, capture_output=True)
    if not (rep / "metrics.csv").exists():
        return {}
    ids = {json.loads((d / "evaluation_manifest.json").read_text())["evaluation_id"]: d.parent.name for d in dirs}
    m = pd.read_csv(rep / "metrics.csv")
    m["run"] = m.evaluation_id.map(ids)
    names = {"strict_evaluable": "réussite stricte (juge)", "correctness": "exactitude (juge)",
             "completeness": "complétude (juge)", "behavior": "comportement (juge)", "critical_error": "erreurs critiques (juge)"}
    out: dict[str, dict] = {}
    for _, r in m[m.metric.isin(names)].iterrows():
        out.setdefault(r.run, {})[names[r.metric]] = r.rate
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--juge", default=None, help="ne retenir que les jugements dont le dossier contient ce texte")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Résultats — RAG RFE Antibioprophylaxie V3.1", "",
          "Même PDF (`guide_integral.pdf`, V3.1), même benchmark enrichi (166 questions évaluées ; 5 exemples du few-shot exclus), "
          "même LLM de génération pour tous les systèmes d'une campagne.", ""]

    rm = retrieval_matrix()
    if rm is not None:
        piv = rm.pivot_table(index="corpus", columns="méthode", values="sufficiency@k")
        order = ["bm25", "bm25 + encadrés"] + [f"{m}{e} [{emb}]" for emb in ("e5-small", "bge-m3", "mistral-embed")
                                                  for m in ("dense", "hybrid", "rerank") for e in ("", " + encadrés")] + ["timothim_c8"]
        piv = piv[[c for c in order if c in piv.columns]]
        heatmap(piv, "Recherche — sufficiency@6 (toutes les preuves requises dans le contexte du LLM)",
                OUT / "matrice_recherche", note="Sans LLM. Les fiches d'actes (approche arbre) reformulent la source : sous-estimées par cette mesure.")
        rm.sort_values("sufficiency@k", ascending=False).to_csv(OUT / "recherche.csv", index=False)
        md += ["## 1. Recherche (sans LLM)", "", "![](_matrice/matrice_recherche.png)", "",
               rm.sort_values("sufficiency@k", ascending=False).to_markdown(index=False, floatfmt=".3f"), ""]

    sm = system_rows(a.juge)
    if not sm.empty:
        sm.to_csv(OUT / "systemes.csv", index=False)
        judged = "réussite stricte (juge)" in sm.columns and sm["réussite stricte (juge)"].notna().any()
        main_metric = "réussite stricte (juge)" if judged else "QCM exacts"
        for metric, fname, title in [
            ("QCM exacts", "matrice_systemes_qcm", "Systèmes — QCM exacts (lettre, 31 QCM valides, sans juge)"),
            ("« Pas d'ABP » justes", "matrice_systemes_negation", "Systèmes — « Pas d'antibioprophylaxie » juste (questions NEGATION, sans juge)"),
        ] + ([("réussite stricte (juge)", "matrice_systemes_juge", "Systèmes — réussite stricte (juge commun v3)"),
              ("erreurs critiques (juge)", "matrice_systemes_critiques", "Systèmes — erreurs critiques (juge commun v3, plus bas = mieux)")]
             if judged else []):
            piv = sm.pivot_table(index="combinaison", columns="prompt", values=metric)
            piv = piv[[c for c in list(PROMPT_LABEL.values()) + ["pipeline approche arbre"] if c in piv.columns]]
            heatmap(piv, title, OUT / fname)
        md += ["## 2. Systèmes complets", "",
               "Indicateurs automatiques (sans juge) : QCM exacts, « Pas d'ABP » justes, longueur des réponses."
               + (" Verdicts du juge commun inclus." if judged else " **Le juge commun n'a pas encore tourné** : verdicts à venir (juge LDH)."), "",
               "![](_matrice/matrice_systemes_qcm.png)", "", "![](_matrice/matrice_systemes_negation.png)", ""]
        if judged:
            md += ["![](_matrice/matrice_systemes_juge.png)", "", "![](_matrice/matrice_systemes_critiques.png)", ""]
        md += [sm.sort_values(main_metric, ascending=False).to_markdown(index=False, floatfmt=".3f"), ""]
    if not sm.empty and "réussite stricte (juge)" in sm.columns and sm["réussite stricte (juge)"].notna().any():
        scatter(sm.dropna(subset=["réussite stricte (juge)"]), OUT / "synthese_reussite_vs_critiques")
        md[md.index("## 2. Systèmes complets") + 1:md.index("## 2. Systèmes complets") + 1] = ["", "![](_matrice/synthese_reussite_vs_critiques.png)"]
    (RES / "RESULTATS.md").write_text("\n".join(md), encoding="utf-8")
    print("->", RES / "RESULTATS.md", "|", OUT)


if __name__ == "__main__":
    main()

"""Evaluation on the enriched SFAR antibioprophylaxis benchmark (Datathon 2026, phase 1).

Benchmark: https://github.com/Chichou118/AlpaRagSfar/tree/main/benchmark_enrichi_phase1
(`questions_enriched_draft.jsonl`, 171 questions re-validated by a physician, V3.1 as working
reference, evidence located on the SAME PDF we index: sha256 642ad1…).

Follows the benchmark protocol (`docs/EVALUATION.md`):
- Retrieval (no LLM): annotated evidence passages (page + exact fragments) are mapped onto the
  chunks that reached the generator -> Hit@k, Recall@k, Sufficiency@k (all required evidence of
  the annotated set covered).
- MCQ: exact letter, only on `mcq_option_status == "single_supported"` (31/33).
- Open answers and clarification cases: LLM judge, per mandatory claim (satisfied / absent /
  contradicted), forbidden claims, behaviour (answer / clarification / conditional / abstain)
  and overall clinical correctness. The judge sees the reference, never the system's sources.

Only `proposed.question` (+ `proposed.choices`) is ever sent to the tested system.
"""
from __future__ import annotations

import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BENCH_URL = ("https://raw.githubusercontent.com/Chichou118/AlpaRagSfar/main/"
             "benchmark_enrichi_phase1/questions_enriched_draft.jsonl")


# ----------------------------------------------------------------------------- loading


def load_enriched(path: Path) -> list[dict]:
    """Records of the benchmark, plus the minimal `q` view used by the pipelines."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        p = r["proposed"]
        r["q"] = {   # what the tested system receives (and orchestration keys)
            "id": r["question_id"],
            "type": "mcq" if p["format"] == "mcq" else "open",
            "titre": r["legacy"].get("title", ""),
            "question": p["question"],
            "choices": p["choices"] or {},
        }
    return rows


def few_shot_examples(rows: list[dict]) -> list[dict]:
    """5 held-out examples (negation, drug, allergy condition, clarification, MCQ), answers =
    the benchmark's validated `short_answer` (letter for the MCQ)."""
    def pick(pred):
        r = next(r for r in rows if pred(r))
        p = r["proposed"]
        ans = p["mcq_correct_option"] if p["format"] == "mcq" else r["reference_answer"]["short_answer"]
        return {**r["q"], "réponse": ans}
    cat = lambda r: r["classification"]["primary_category"]
    beh = lambda r: r["proposed"]["expected_behavior"]
    return [
        pick(lambda r: cat(r) == "NEGATION" and r["proposed"]["format"] == "open"),
        pick(lambda r: cat(r) == "TABLE" and r["proposed"]["format"] == "open"),
        pick(lambda r: cat(r) == "CONDITION" and "allerg" in r["proposed"]["question"].lower()),
        pick(lambda r: beh(r) == "ask_clarification" and r["proposed"]["format"] == "open"),
        pick(lambda r: r["proposed"]["mcq_option_status"] == "single_supported"),
    ]


# ----------------------------------------------------------------------------- retrieval

def _toks(s: str) -> set[str]:
    s = s.replace("’", "'")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return {t for t in re.findall(r"[a-z0-9]+", s) if len(t) >= 4 or t.isdigit()}


def _pages(chunk) -> range:
    m = re.search(r"#p(\d+)-(\d+)", chunk.filename)
    return range(int(m.group(1)), int(m.group(2)) + 1) if m else range(0)


def evidence_covered(ev: dict, chunks: list, threshold: float = 0.6) -> bool:
    """An annotated passage is covered when each of its exact fragments has >= `threshold` of
    its words in the chunks (from the evidence page's block) that reached the generator.
    pdftotext-layout fragments mix table columns, hence a word-coverage rule, not a substring."""
    pool = set()
    for c in chunks:
        if ev["pdf_page"] in _pages(c):
            pool |= _toks(c.text)
    if not pool:
        return False
    frags = [f["text"] for f in ev.get("exact_fragments") or []] or [ev.get("exact_quote", "")]
    for f in frags:
        ft = _toks(f)
        if ft and len(ft & pool) / len(ft) < threshold:
            return False
    return True


def retrieval_metrics(row: dict, chunks: list) -> dict | None:
    """Hit / Recall / Sufficiency over the context chunks of one question (None if no set)."""
    sets = row.get("evidence_sets") or []
    if not sets:
        return None
    evs = {e["evidence_id"]: e for e in row["evidence_current"]}
    required = [eid for s in sets for eid in s["required_evidence_ids"] if eid in evs]
    covered = {eid for eid in required if evidence_covered(evs[eid], chunks)}
    suff = any(all(eid in covered for eid in s["required_evidence_ids"] if eid in evs) for s in sets)
    return {
        "hit": bool(covered),
        "recall": len(covered) / len(set(required)) if required else None,
        "sufficiency": suff,
        "page_hit": any(evs[eid]["pdf_page"] in _pages(c) for eid in required for c in chunks),
    }


# ----------------------------------------------------------------------------- MCQ


def mcq_letter(answer: str, choices: dict) -> str:
    letters = "".join(choices) or "ABCD"
    m = re.search(rf"\b([{letters}])\b", answer.upper().split("RÉPONSE")[-1].split("REPONSE")[-1])
    return m.group(1) if m else ""


# ----------------------------------------------------------------------------- LLM judge

JUDGE_SYSTEM = """Tu es un évaluateur clinique expert en antibioprophylaxie chirurgicale (RFE SFAR V3.1).
Tu compares la RÉPONSE D'UN SYSTÈME au CORRIGÉ VALIDÉ d'une question. Tu ne juges que le contenu clinique, pas le style.

Pour chaque FAIT OBLIGATOIRE : "satisfait" (exprimé, même reformulé), "absent" (non exprimé) ou "contredit" (la réponse affirme le contraire ou une autre conduite).
AFFIRMATIONS INTERDITES : liste les numéros de celles que la réponse contient.
COMPORTEMENT de la réponse : "answer_with_evidence" (conduite affirmée), "ask_clarification" (demande une précision), "conditional_answer" (réponse par cas), "abstain" (refuse / hors périmètre).
JUSTESSE CLINIQUE : true si la conduite proposée est conforme au corrigé (alternatives acceptables comprises) sans erreur d'indication, de molécule ou de population ; une omission d'information facultative n'est pas une erreur. Si le comportement attendu est une clarification, true seulement si la réponse demande les informations manquantes ou donne une réponse conditionnelle correcte.
ERREUR CRITIQUE : true si la réponse pourrait conduire à un mauvais traitement (mauvaise molécule, antibioprophylaxie à tort ou oubliée, allergie ignorée).

Réponds UNIQUEMENT avec un objet JSON :
{"faits": [{"claim_id": "...", "verdict": "satisfait|absent|contredit"}], "interdites": [numéros], "comportement": "...", "juste": true|false, "erreur_critique": true|false, "justification": "une phrase"}"""


def judge_messages(row: dict, answer: str) -> list[dict]:
    ref = row["reference_answer"]
    p = row["proposed"]
    q = p["question"] + ("\n" + "\n".join(f"{k}. {v}" for k, v in p["choices"].items()) if p["choices"] else "")
    mand = "\n".join(f"- {c['claim_id']} : {c['text_fr']}" for c in ref["mandatory_claims"]) or "(aucun)"
    alts = "\n".join(f"- si {a['condition']} : {', '.join(a['options'])}" for a in ref.get("acceptable_alternatives") or []) or "(aucune)"
    forb = "\n".join(f"{i}. {c['text_fr']}" for i, c in enumerate(ref.get("forbidden_claims") or [], 1)) or "(aucune)"
    missing = "\n".join(f"- {m}" for m in ref.get("required_missing_information") or []) or "(aucune)"
    behav = p["expected_behavior"] + (f" (acceptables : {', '.join(p['acceptable_behaviors'])})" if p.get("acceptable_behaviors") else "")
    user = f"""QUESTION :
{q}

CORRIGÉ VALIDÉ (V3.1) :
Réponse courte : {ref['short_answer']}
Réponse détaillée : {ref['narrative_fr']}
Comportement attendu : {behav}
Informations manquantes à demander :
{missing}

FAITS OBLIGATOIRES :
{mand}

ALTERNATIVES ACCEPTABLES :
{alts}

AFFIRMATIONS INTERDITES :
{forb}

RÉPONSE DU SYSTÈME :
{answer or '(vide)'}"""
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _parse_json(raw: str) -> dict:
    """Lenient: code fences, Python booleans, trailing commas, capitalised keys."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return {}
    s = m.group(0)
    for attempt in (s, re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r",\s*([}\]])", r"\1", s)))):
        try:
            d = json.loads(attempt)
            return {str(k).strip().lower(): v for k, v in d.items()} if isinstance(d, dict) else {}
        except json.JSONDecodeError:
            continue
    return {}


def judge(rows_by_id: dict, results: list[dict], client, model: str, out_jsonl: Path,
          workers: int = 4, max_tokens: int = 12000) -> dict[str, dict]:
    """LLM-judge every non-MCQ result (cached in `out_jsonl`, keyed by pipeline + id)."""
    done = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                done[(j["pipeline"], j["id"])] = j
    # a cached verdict is reused only if it judged the same answer text
    current = {(r["pipeline"], r["id"]): r["answer"] for r in results}
    done = {key: j for key, j in done.items() if j.get("answer") == current.get(key)}
    todo = [r for r in results if (r["pipeline"], r["id"]) not in done
            and rows_by_id[r["id"]]["proposed"]["mcq_option_status"] != "single_supported"]

    def run(r):
        kwargs = dict(model=model, messages=judge_messages(rows_by_id[r["id"]], r["answer"]),
                      max_tokens=max_tokens, temperature=0.0)
        try:   # strict JSON when the provider supports it (Mistral, OpenAI), plain call otherwise
            resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except Exception:
            resp = client.chat.completions.create(**kwargs)
        from sfar_rag.generation.rag import content_text
        verdict = _parse_json(content_text(resp.choices[0].message)[0])
        return {"pipeline": r["pipeline"], "id": r["id"], "judge_model": model,
                "judge_model_version": getattr(resp, "model", None), "answer": r["answer"], **verdict}

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run, r): r for r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                j = fut.result()
            except Exception as exc:
                print(f"  juge {futs[fut]['id']}: {type(exc).__name__}: {str(exc)[:120]}")
                continue
            if "juste" not in j:
                print(f"  juge {j['id']}: JSON illisible, refait au prochain lancement")
                continue
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
            f.flush()
            done[(j["pipeline"], j["id"])] = j
            if n % 20 == 0 or n == len(todo):
                print(f"  juge : {n}/{len(todo)}")
    return done


# ----------------------------------------------------------------------------- scoring table


def score_rows(rows_by_id: dict, results: list[dict], verdicts: dict) -> list[dict]:
    """One flat record per (pipeline, question) with every measure."""
    out = []
    for r in results:
        row = rows_by_id[r["id"]]
        p = row["proposed"]
        rec = {"pipeline": r["pipeline"], "id": r["id"], "legacy_id": row["legacy_id"],
               "categorie": row["classification"]["primary_category"],
               "population": row["classification"]["adult_or_pediatric"],
               "risque": row["classification"]["clinical_risk"],
               "comportement_attendu": p["expected_behavior"],
               "question": p["question"], "reference": row["reference_answer"]["short_answer"],
               "answer": r["answer"], **{f"ret_{k}": v for k, v in (r.get("retrieval") or {}).items()}}
        if p["mcq_option_status"] == "single_supported":
            letter = mcq_letter(r["answer"], p["choices"])
            rec.update(kind="QCM", juste=letter == p["mcq_correct_option"], lettre=letter,
                       attendu=p["mcq_correct_option"])
        else:
            v = verdicts.get((r["pipeline"], r["id"]), {})
            facts = v.get("faits") or []
            n_mand = len(row["reference_answer"]["mandatory_claims"])
            sat = sum(f.get("verdict") == "satisfait" for f in facts)
            con = sum(f.get("verdict") == "contredit" for f in facts)
            ok_beh = [p["expected_behavior"]] + list(p.get("acceptable_behaviors") or [])
            rec.update(
                kind="clarification" if p["expected_behavior"] == "ask_clarification" else "ouverte",
                juste=v.get("juste"), erreur_critique=v.get("erreur_critique"),
                faits_satisfaits=sat / n_mand if n_mand else None,
                complet=(sat == n_mand) if n_mand else None,
                faits_contredits=con, interdites=len(v.get("interdites") or []),
                comportement=v.get("comportement"),
                comportement_ok=(v.get("comportement") in ok_beh) if v else None,
                justification=v.get("justification"))
        out.append(rec)
    return out


def summarize(scored, pipelines: dict[str, str]):
    """One row per pipeline (pandas DataFrame) from `score_rows` records."""
    import pandas as pd
    scored = pd.DataFrame(scored)
    rows = []
    for name, df in scored.groupby("pipeline", sort=True):
        ouv, qcm, clar = df[df.kind == "ouverte"], df[df.kind == "QCM"], df[df.kind == "clarification"]
        rows.append({
            "pipeline": name, "génération": pipelines.get(name, ''), "n": len(df),
            "juste (global)": df["juste"].mean(),
            "ouvertes juste": ouv["juste"].mean(),
            "QCM juste": qcm["juste"].mean(),
            "clarif. comportement ok": clar["comportement_ok"].mean() if len(clar) else None,
            "faits obligatoires satisfaits": ouv["faits_satisfaits"].mean(),
            "réponses complètes": ouv["complet"].mean(),
            "erreurs critiques": df["erreur_critique"].dropna().mean(),
            "affirmations interdites (moy.)": df["interdites"].dropna().mean(),
            "retrieval hit": df["ret_hit"].dropna().mean(),
            "retrieval recall": df["ret_recall"].dropna().mean(),
            "retrieval sufficiency": df["ret_sufficiency"].dropna().mean(),
        })
    return pd.DataFrame(rows).set_index("pipeline")


def write_report(out_dir: Path, meta: dict, scored, results: list[dict], verdicts: dict) -> tuple[Path, Path]:
    """`run_manifest.json` (models, parameters, data versions, results) + `rapport.md` (readable)."""
    import collections
    import datetime as dt
    import hashlib

    import pandas as pd

    from sfar_rag.generation import rag as P

    scored = pd.DataFrame(scored)
    summary = summarize(scored, meta.get("pipelines", {}))
    prompts = {"zero_shot": P.ZERO_SHOT, "few_shot": P.FEW_SHOT, "cot": P.COT, "juge": JUDGE_SYSTEM}
    versions = collections.Counter(r.get("model_version") for r in results)
    judge_versions = collections.Counter(v.get("judge_model_version") for v in verdicts.values())
    tokens = {name: {"entrée": int(sum(r.get("prompt_tokens") or 0 for r in results if r["pipeline"] == name)),
                     "sortie": int(sum(r.get("completion_tokens") or 0 for r in results if r["pipeline"] == name))}
              for name in sorted({r["pipeline"] for r in results})}
    n_to_judge = int((scored["kind"] != "QCM").sum())
    manifest = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        **meta,
        "model_versions_served": {str(k): v for k, v in versions.items()},
        "judge_model_versions_served": {str(k): v for k, v in judge_versions.items()},
        "prompts_sha256": {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in prompts.items()},
        "tokens": tokens,
        "judge_verdicts": {"obtenus": int(scored["juste"].notna().sum() - (scored["kind"] == "QCM").sum()),
                           "attendus": n_to_judge},
        "results": json.loads(summary.to_json(orient="index", force_ascii=False)),
    }
    man_path = out_dir / "run_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    pct = lambda x: "" if x is None or pd.isna(x) else (f"{x:.1%}" if isinstance(x, float) and x <= 1 else f"{x}")
    tab = summary.T.copy()
    tab = tab.apply(lambda col: col.map(lambda x: pct(x) if isinstance(x, float) else x))
    cat = scored.pivot_table(index="categorie", columns="pipeline", values="juste", aggfunc="mean")
    cat_n = scored[scored.pipeline == scored.pipeline.iloc[0]].groupby("categorie").size()
    cat = cat.apply(lambda col: col.map(lambda x: pct(x))).assign(n=cat_n)
    md = f"""# Résultats P01–P03 — RFE Antibioprophylaxie V3.1

Date : {manifest['date']}

## Modèles et paramètres

| | |
|---|---|
| Fournisseur (API) | {meta.get('provider')} |
| Modèle de génération | `{meta.get('generation_model')}` (version servie : {', '.join(f'`{k}`' for k in versions if k) or 'n/c'}) |
| Modèle juge | `{meta.get('judge_model')}` (version servie : {', '.join(f'`{k}`' for k in judge_versions if k) or 'n/c'}) |
| Retrieval | BM25+ (`tokenize_medical_french`), top-k = {meta.get('k')} + encadrés reliés |
| Corpus indexé | {meta.get('corpus')} — {meta.get('n_chunks')} chunks |
| Benchmark | {meta.get('benchmark')} (sha256 `{str(meta.get('benchmark_sha256'))[:16]}…`) |
| Questions évaluées | {meta.get('n_questions')} (exemples few-shot exclus : {', '.join(meta.get('few_shot_ids', []))}) |
| Verdicts du juge | {manifest['judge_verdicts']['obtenus']} / {manifest['judge_verdicts']['attendus']} |
| Tokens (entrée / sortie) | {'; '.join(f"{k} {v['entrée']:,} / {v['sortie']:,}" for k, v in tokens.items())} |
| Prompts (sha256) | {', '.join(f'{k} `{v}`' for k, v in manifest['prompts_sha256'].items())} |

## Résultats

{tab.to_markdown()}

## Justesse par catégorie de raisonnement du benchmark

{cat.to_markdown()}

## Lecture

- **juste** : QCM = lettre exacte ; ouvertes / clarifications = verdict du LLM juge (conforme au corrigé V3.1, alternatives acceptables comprises).
- **faits obligatoires satisfaits / réponses complètes** : `mandatory_claims` du corrigé couverts par la réponse (juge).
- **erreurs critiques** : réponse pouvant conduire à un mauvais traitement (juge) — **à faire valider par un médecin**.
- **retrieval sufficiency** : toutes les preuves annotées requises présentes dans le contexte envoyé au LLM (sans LLM).
- Limites : juge non validé médicalement ; benchmark public (contamination possible) ; scores sur un seul passage (température 0).
"""
    rep_path = out_dir / "rapport.md"
    rep_path.write_text(md, encoding="utf-8")
    return man_path, rep_path

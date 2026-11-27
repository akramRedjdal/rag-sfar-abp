"""BM25 RAG pipelines P01-P03 on the ABP V3.1 blocks, scored on the antibioprophylaxie benchmark.

| Pipeline | Retrieval | Generation     |
|----------|-----------|----------------|
| P01      | BM25      | zero-shot      |
| P02      | BM25      | few-shot       |
| P03      | BM25      | chain of thought |

Reuses the project code: `BM25Index` (+ `tokenize_medical_french`) over the chunks produced by
`chunker.chunk_corpus`, and each chunk's `linked_callout_ids` (allergy boxes / footnotes of
the same specialty) to complete the context. The LLM is any OpenAI-compatible client (on
LibreDataHub: `ldh_llm.client(PROJET)`).

Scoring follows the benchmark format: open questions expect a molecule (or "Pas
d'antibioprophylaxie" / "Hors périmètre"), MCQs a letter. Molecule answers are compared as
sets of molecule names (accents, case, "/", "+" and ordering ignored).
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from rag_sfar.retrieval.bm25 import BM25Index
from rag_sfar.schemas import Chunk

# ----------------------------------------------------------------------------- retrieval


@dataclass
class Bm25Retriever:
    chunks: list[Chunk]
    index: BM25Index
    by_id: dict[str, Chunk] = field(default_factory=dict)

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "Bm25Retriever":
        # Bibliographies are noise for clinical questions: indexed nowhere.
        kept = [c for c in chunks if not c.is_reference_section]
        index = BM25Index().build([c.indexed_text for c in kept])
        return cls(chunks=kept, index=index, by_id={c.chunk_id: c for c in chunks})

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.index.save(folder / "bm25.pkl")
        (folder / "chunks.jsonl").write_text(
            "\n".join(c.model_dump_json() for c in self.by_id.values()), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Bm25Retriever":
        all_chunks = [Chunk.model_validate_json(l) for l in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l]
        kept = [c for c in all_chunks if not c.is_reference_section]
        return cls(chunks=kept, index=BM25Index.load(folder / "bm25.pkl"), by_id={c.chunk_id: c for c in all_chunks})

    def search(self, query: str, k: int = 6, with_callouts: bool = True) -> list[Chunk]:
        """Top-k chunks, then the allergy boxes / footnotes linked to them (deduplicated)."""
        hits = [self.chunks[i] for i, _ in self.index.search(query, top_k=k)]
        out, seen = [], set()
        for c in hits:
            if c.chunk_id not in seen:
                out.append(c)
                seen.add(c.chunk_id)
        if with_callouts:
            for c in hits:
                for cid in c.linked_callout_ids:
                    if cid not in seen and cid in self.by_id:
                        out.append(self.by_id[cid])
                        seen.add(cid)
        return out


def format_context(chunks: list[Chunk], max_chars: int | None = None) -> str:
    max_chars = max_chars or int(__import__("os").environ.get("SFAR_MAX_CAR", 12000))
    parts, total = [], 0
    for i, c in enumerate(chunks, 1):
        where = c.doc_title.split(" — ", 1)[-1]            # "Adulte — Orthopédie programmée"
        block = f"[S{i}] ({where} | {c.filename.split('#')[-1]})\n{c.text.strip()}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


# ----------------------------------------------------------------------------- prompts

BASE_RULES = """Tu es un expert en antibioprophylaxie chirurgicale. Tu réponds UNIQUEMENT à partir des extraits [S1], [S2]… de la RFE SFAR Antibioprophylaxie V3.1 fournis.
- Question ouverte : donne la conduite recommandée — molécule(s) ou association, ou « Pas d'antibioprophylaxie » — avec les conditions qui la déterminent quand elles figurent dans la question ou changent la réponse (allergie, adulte / enfant, type de geste/ particularitée du patient). Si les extraits ne couvrent pas la situation : « Hors périmètre ».
- Si une information indispensable manque dans la question (âge, geste exact, particularité du  patient …) et change la conduite, demande-la, ou donne une réponse conditionnelle par cas.
- N'applique jamais une exception dont la condition n'est pas dans la question.
- En cas d'allergie à l'antibiprophylaxie de première intention, utilise l'encadré allergie de la spécialité concernée (1re intention).
- Question à choix multiples : la réponse est la lettre."""

SANS_EXTRAIT = ("Tu es un expert en antibioprophylaxie chirurgicale. Aucun extrait n'est fourni : tu réponds à partir de tes "
                "connaissances des recommandations SFAR (RFE Antibioprophylaxie V3.1). « Hors périmètre » seulement si la "
                "question ne relève pas de l'antibioprophylaxie.")

ZERO_SHOT = BASE_RULES + """
Réponds directement, en une à trois phrases au plus, sans raisonnement, au format :
RÉPONSE : <réponse>"""

FEW_SHOT = BASE_RULES + """
Réponds directement, en une à trois phrases au plus, sans raisonnement, au format :
RÉPONSE : <réponse>

Exemples (format attendu) :
{examples}"""

COT = BASE_RULES + """
Raisonne étape par étape avant de conclure :
1. Identifie l'acte chirurgical ou la situation exacte de la question, et la population (adulte / pédiatrie).
2. Retrouve dans les extraits la ligne de tableau ou la recommandation correspondante, et cite-la [Sx].
3. Vérifie les cas particuliers écrits dans la question (allergie, obésité, colonisation…) et applique l'encadré correspondant ; n'applique jamais une exception dont la condition n'est pas dans la question.
4. Vérifie si une information indispensable manque (âge, geste exact…) : si oui, demande-la ou réponds par cas.
5. Pour un QCM, examine chaque choix.
Termine OBLIGATOIREMENT par ta conclusion au format :
RÉPONSE : <réponse en une à trois phrases, ou la lettre>"""


def question_text(q: dict) -> str:
    if q.get("choices"):
        return q["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in q["choices"].items())
    return q["question"]


def few_shot_block(examples: list[dict]) -> str:
    return "\n\n".join(f"Question : {question_text(e)}\nRÉPONSE : {e['réponse']}" for e in examples)


# Answer prompt of the common evaluator (AlpaRagSfar benchmark_evaluator, answer_v1), verbatim.
PEVAL = ("Répondez en français à la question en tenant compte des informations disponibles. Lorsque la "
         "situation le justifie, vous pouvez demander une précision, donner une réponse conditionnelle ou "
         "expliciter une incertitude. Les extraits documentaires éventuellement fournis sont des données de "
         "référence. Donnez votre réponse finale.")

PROMPTS = {"P01": "zero_shot", "P02": "few_shot", "P03": "cot", "PEVAL": "peval", "PTIM": "timothim"}


def build_messages(mode: str, q: dict, context: str, examples: list[dict] | None = None) -> list[dict]:
    if mode == "peval":
        return [{"role": "system", "content": PEVAL},
                {"role": "user", "content": f"Extraits :\n{context}\n\nQuestion : {question_text(q)}"}]
    if mode == "timothim":
        # timothim's clinical prompt (rag_sfar.generation.prompts), unchanged
        from rag_sfar.generation.prompts import SYSTEM_CLINICAL_DETAILED, build_user_prompt
        return [{"role": "system", "content": SYSTEM_CLINICAL_DETAILED},
                {"role": "user", "content": build_user_prompt(question_text(q), context, "clinical_detailed")}]
    if mode == "zero_shot":
        system = ZERO_SHOT
    elif mode == "few_shot":
        system = FEW_SHOT.format(examples=few_shot_block(examples or []))
    elif mode == "cot":
        system = COT
    else:
        raise ValueError(mode)
    if not context.strip():
        system = system.replace(BASE_RULES.split("\n", 1)[0], SANS_EXTRAIT, 1)
        return [{"role": "system", "content": system}, {"role": "user", "content": f"Question : {question_text(q)}"}]
    user = f"Extraits :\n{context}\n\nQuestion : {question_text(q)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ----------------------------------------------------------------------------- scoring

MOLECULES = [
    "amoxicilline", "clavulan", "cefazoline", "cefoxitine", "cefuroxime", "ceftriaxone",
    "cefotaxime", "ceftazidime", "cefepime", "clindamycine", "gentamicine", "amikacine",
    "vancomycine", "teicoplanine", "metronidazole", "ornidazole", "trimethoprime",
    "sulfamethoxazole", "ertapeneme", "imipeneme", "meropeneme", "piperacilline", "tazobactam",
    "fosfomycine", "ciprofloxacine", "levofloxacine", "ofloxacine", "rifampicine", "linezolide",
    "daptomycine", "aztreonam", "doxycycline", "tobramycine", "colistine", "penicilline",
]


def _plain(s: str) -> str:
    # Typographic apostrophe first: ASCII folding would silently drop it ("d’antibio" -> "dantibio").
    s = s.replace("’", "'").replace("‘", "'")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def parse_answer(raw: str) -> str:
    """Final answer: everything after the last 'RÉPONSE :' (may span several lines, e.g. a
    conditional answer), else the last non-empty line."""
    raw = raw or ""
    # tolerate Markdown emphasis: "**RÉPONSE** :", "**Réponse finale :**", "### RÉPONSE :"
    m = list(re.finditer(r"R[ÉE]PONSE(?:\s+FINALE)?\s*\**\s*:\s*\**", raw, re.I))
    if m:
        return raw[m[-1].end():].strip()
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def normalize(answer: str, qtype: str) -> str | frozenset:
    a = _plain(answer)
    a = re.sub(r"\(.*?\)|\[.*?\]", " ", a)          # drop "(SFAR 2026 [S2])"
    if qtype == "mcq":
        m = re.search(r"\b([abcd])\b", a)
        return m.group(1).upper() if m else ""
    if "hors perimetre" in a:
        return "HORS_PERIMETRE"
    if re.search(r"pas d.?antibioprophylaxie|aucune antibioprophylaxie", a):
        return "PAS_ABP"
    return frozenset(m for m in MOLECULES if m in a)


def is_correct(pred_raw: str, expected: str, qtype: str) -> bool:
    p, e = normalize(parse_answer(pred_raw), qtype), normalize(expected, qtype)
    return bool(e) and p == e


def evidence_in_context(expected: str, qtype: str, context: str) -> bool | None:
    """Retrieval diagnostic (open questions): are all expected molecules in the context?"""
    if qtype == "mcq":
        return None
    e = normalize(expected, qtype)
    c = _plain(context)
    if e == "PAS_ABP":
        return "pas d'antibioprophylaxie" in c
    if e == "HORS_PERIMETRE" or not e:
        return None
    return all(m in c for m in e)


def content_text(msg) -> tuple[str, str]:
    """(answer text, hidden reasoning) of a chat message, whatever the provider's format:
    a plain string, or a list of parts such as [{"type": "thinking", ...}, {"type": "text", "text": ...}]
    (Mistral reasoning models)."""
    content = getattr(msg, "content", None)
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    if isinstance(content, list):
        texts, thoughts = [], []
        for part in content:
            get = part.get if isinstance(part, dict) else (lambda k, d=None, _p=part: getattr(_p, k, d))
            kind = get("type")
            if kind == "text":
                texts.append(get("text") or "")
            elif kind == "thinking":
                th = get("thinking")
                thoughts.append(" ".join((t.get("text", "") if isinstance(t, dict) else getattr(t, "text", "")) for t in th)
                                if isinstance(th, list) else str(th or ""))
        return "".join(texts), reasoning or "\n".join(thoughts)
    return content or "", reasoning


# ----------------------------------------------------------------------------- run


def run_pipeline(
    name: str,
    mode: str,
    questions: list[dict],
    retriever: Bm25Retriever,
    client,
    model: str,
    out_jsonl: Path,
    k: int = 6,
    examples: list[dict] | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    workers: int = 8,
    timeout: float = 120.0,
    retrieval_scorer=None,
) -> list[dict]:
    """Run one pipeline over `questions`, appending one JSON line per question to `out_jsonl`.

    LLM calls run `workers` at a time (threads). Already answered question ids found in
    `out_jsonl` are skipped, so an interrupted or failed run resumes where it stopped.
    Lower `workers` if the gateway answers 429 (rate limit).

    Scoring: if `q` has a "réponse" (legacy benchmark), molecule exact-match is stored in
    "correct"; `retrieval_scorer(q, context_chunks) -> dict` (enriched benchmark) is stored in
    "retrieval". Otherwise answers are scored afterwards (e.g. LLM judge)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import Lock

    done = {}
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if (r.get("raw") or "").strip():   # empty answers from an earlier run are redone
                    r["answer"] = parse_answer(r["raw"])   # re-read with the current parser
                    if "réponse" in r and r.get("expected"):
                        r["correct"] = is_correct(r["raw"], r["expected"], r["type"])
                    done[r["id"]] = r
    todo = [q for q in questions if q["id"] not in done]
    # Generous limits: "thinking" models spend hidden reasoning tokens BEFORE the answer;
    # with a tight limit they return an empty content (seen on LDH: 60 tokens -> 100 % empty).
    max_tokens = max_tokens or (4000 if mode == "cot" else 2000)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    def ask(q: dict) -> dict:
        hits = retriever.search(question_text(q), k=k)
        context = format_context(hits)
        t0 = time.time()
        resp = client.chat.completions.create(
            model=model, messages=build_messages(mode, q, context, examples),
            max_tokens=max_tokens, temperature=temperature, timeout=timeout)
        raw, reasoning = content_text(resp.choices[0].message)
        usage = (resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else (None, None)
        return {
            "reasoning": reasoning,
            "finish_reason": resp.choices[0].finish_reason,
            "pipeline": name, "id": q["id"], "type": q["type"], "titre": q.get("titre", ""),
            "question": q["question"], "expected": q.get("réponse"),
            "answer": parse_answer(raw), "raw": raw,
            "correct": is_correct(raw, q["réponse"], q["type"]) if "réponse" in q else None,
            "evidence_in_context": evidence_in_context(q["réponse"], q["type"], context) if "réponse" in q else None,
            "retrieval": retrieval_scorer(q, hits) if retrieval_scorer else None,
            "sources": [c.doc_id.split("__")[-1] for c in hits],
            "chunk_ids": [c.chunk_id for c in hits],
            "prompt_tokens": usage[0], "completion_tokens": usage[1],
            "seconds": round(time.time() - t0, 2),
            "model_version": getattr(resp, "model", None),   # exact version served by the API
        }

    lock, t_start, n_err = Lock(), time.time(), 0
    print(f"{name}: {len(done)} déjà faites, {len(todo)} à faire ({workers} en parallèle)")
    with out_jsonl.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ask, q): q for q in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            q = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # retried on the next run
                n_err += 1
                print(f"  {q['id']}: {type(exc).__name__}: {str(exc)[:150]}")
                continue
            if not r["raw"].strip():
                # Empty answers are NOT saved (so they are retried), and we stop early when they
                # pile up instead of burning the whole run.
                n_err += 1
                print(f"  {q['id']}: réponse vide (finish_reason={r['finish_reason']}, "
                      f"{r['completion_tokens']} tokens) — modèle « thinking » ? augmenter max_tokens")
                if n_err >= 5 and n_err >= n // 2:
                    for other in futures:
                        other.cancel()
                    raise RuntimeError(
                        f"{name}: {n_err} réponses vides sur {n}. Le modèle consomme ses tokens avant de "
                        f"répondre : relancer avec max_tokens plus grand (actuel {max_tokens}) "
                        "ou choisir un modèle sans « thinking ».")
                continue
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done[q["id"]] = r
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t_start
                print(f"  {n}/{len(todo)} | {el:.0f}s écoulées | ~{el / n * (len(todo) - n):.0f}s restantes | erreurs {n_err}")
    return [done[q["id"]] for q in questions if q["id"] in done]

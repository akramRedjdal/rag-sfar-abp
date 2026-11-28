"""sfar-rag — run any configuration of the comparison from a YAML file.

    sfar-rag donnees [--ocr]                 PDF -> tableaux, pages Markdown, blocs, index BM25 (+ OCR Docling)
    sfar-rag recherche configs/x.yaml ...    mesure de la recherche seule (gratuit, sans LLM)
    sfar-rag lancer configs/x.yaml [--n 10]  génération + export vers l'évaluateur commun
    sfar-rag juger results/x [--juge mistral:mistral-large-latest | ldh:<modele>]
    sfar-rag rapport                         tableau comparatif de tous les runs jugés
    sfar-rag facettes                        vérifier / relire les facettes CRAG (configs/crag_facettes.yaml)

A configuration (see configs/):
    nom: pymupdf_structure__bm25__P02
    corpus: pymupdf_structure        # pymupdf_structure | pymupdf_mots | pdftotext_mots | docling_structure
                                     # | docling_mots | arbre_actes
    recherche: {methode: bm25, k: 6, encadres: true}   # bm25 | dense | hybrid | rerank | timothim_c8
    generation: {prompt: P02, fournisseur: ldh, modele: <nom>}   # P01 | P02 | P03 | PEVAL | PTIM
    # or, for Samuel's whole pipeline:  systeme: sfar-arbre
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "rfe-3.1"
BENCH = Path(os.environ.get("SFAR_BENCH") or PROJECT / "data" / "benchmark" / "questions_enriched_draft.jsonl")
if not BENCH.is_absolute():
    BENCH = PROJECT / BENCH
if not BENCH.is_absolute():
    BENCH = PROJECT / BENCH
RESULTS = PROJECT / "results"
EXTERNAL = PROJECT / "external"
DENSE = "intfloat/multilingual-e5-small"
EMBEDDINGS = {"e5-small": "intfloat/multilingual-e5-small", "e5-large": "intfloat/multilingual-e5-large",
              "bge-m3": "BAAI/bge-m3", "mistral-embed": "api:mistral:mistral-embed"}


def load_embedder(name: str):
    """'e5-small' | 'bge-m3' | 'mistral-embed' | any sentence-transformers id | 'api:<fournisseur>:<modèle>'."""
    ident = EMBEDDINGS.get(name, name)
    if ident.startswith("api:"):
        from sfar_rag.generation.llm import make_client
        from sfar_rag.retrieval.engine import ApiEmbedder
        _, provider, model = ident.split(":", 2)
        return ApiEmbedder(make_client(provider), model), ident
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ident, device="cpu"), ident
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("nom", Path(path).stem)
    cfg.setdefault("recherche", {}).setdefault("k", 6)
    return cfg


# ----------------------------------------------------------------------------- retrieval


class CachedRetriever:
    """Disk cache of the retrieved chunk ids per question: the 5 prompts of one retrieval
    combination reuse the same contexts (no re-ranking / C8 recomputed)."""

    def __init__(self, inner, key: str):
        self.inner, self.exp, self.method = inner, inner.exp, inner.method
        self.path = DATA / "cache" / f"recherche__{key}.json"
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.by_id = {d.chunk_id: d for d in self.exp.docs}

    def search(self, query, k=6):
        key = f"{k}::{query}"
        if key not in self.cache:
            self.cache[key] = [d.chunk_id for d in self.inner.search(query, k=k)]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        return [self.by_id[c] for c in self.cache[key] if c in self.by_id]


def build_retriever(cfg: dict, cache: bool = True):
    r = cfg["recherche"]
    if r.get("rattachement"):   # question rattachée à un acte du guide avant la recherche (retrieval/actes.py)
        from sfar_rag.retrieval.actes import RechercheAvecActe
        base = build_retriever({**cfg, "recherche": {c: v for c, v in r.items() if c != "rattachement"}}, cache)
        journal = RESULTS / cfg["nom"] / "rattachements.jsonl"
        journal.parent.mkdir(parents=True, exist_ok=True)
        return RechercheAvecActe(base, make_client(cfg["generation"]), cfg["generation"]["modele"], journal)
    inner = _build_retriever(cfg)
    if not cache:
        return inner
    key = f"{cfg.get('corpus')}__{r.get('methode')}__k{r.get('k')}__enc{int(bool(r.get('encadres')))}__{r.get('embedding', 'e5-small')}"
    return CachedRetriever(inner, key)


def _build_retriever(cfg: dict):
    from sfar_rag.retrieval import engine as X
    r = cfg["recherche"]
    method, k = r.get("methode", "bm25"), r.get("k", 6)
    if method == "aucune":
        from sfar_rag.retrieval.controles import SansContexte
        return SansContexte()
    if method == "oracle":
        from sfar_rag.retrieval.controles import Oracle
        return Oracle(BENCH)
    if method in ("timothim_c8", "timothim_c9", "timothim_c10"):
        from sfar_rag.parsing.manifest_blocks import load_rfe_blocks
        c8 = X.TimothimC8(load_rfe_blocks(DATA / "manifest.json", DATA / "pages_md"), DENSE, RERANKER, final_top_k=k,
                          facettes=(PROJECT / r["facettes"]) if r.get("facettes") else None, config=method.split("_")[1].upper(), options=r.get("options"))

        class C8:
            exp, method = c8, "c8"

            def search(self, query, k=8):
                return c8.search(query)
        return C8()
    name = cfg["corpus"]
    builders = {
        "pymupdf_structure": X.corpus_pymupdf_structure,
        "pymupdf_mots": X.corpus_pymupdf_mots,
        "pdftotext_mots": X.corpus_pdftotext_mots,
        "docling_structure": X.corpus_docling_structure,
        "docling_mots": X.corpus_docling_mots,
        "arbre_actes": lambda: X.corpus_arbre_actes(EXTERNAL / "datathon-sfar-rag/donnees-v3.1/arbre_sfar.json",
                                                    EXTERNAL / "datathon-sfar-rag/donnees-v3.1/RFE-antibioprophylaxie-V3.1.txt"),
    }
    docs = builders[name]()
    rankable = None
    if name == "pymupdf_structure":
        refs = {json.loads(l)["chunk_id"] for l in (DATA / "index_bm25/chunks.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip() and json.loads(l).get("is_reference_section")}
        rankable = lambda d: d.chunk_id not in refs
    dense = rerank = None
    dense_name = DENSE
    if method in ("dense", "hybrid", "rerank"):
        from sentence_transformers import CrossEncoder
        dense, dense_name = load_embedder(r.get("embedding", "e5-small"))
        rerank = CrossEncoder(RERANKER, device="cpu") if method == "rerank" else None
    exp = X.Experiment(name, docs, dense, rerank, rankable, DATA / "cache", dense_name)
    return X.BoundRetriever(exp, method, with_callouts=bool(r.get("encadres", False)))


def cmd_recherche(args) -> None:
    import pandas as pd
    from sfar_rag.evaluation import benchmark as E
    from sfar_rag.evaluation.retrieval_metrics import evaluate
    rows = [r for r in E.load_enriched(BENCH) if r.get("evidence_sets")]
    out = []
    for path in args.configs:
        cfg = load_config(path)
        m = evaluate(rows, build_retriever(cfg, cache=False), k=cfg["recherche"].get("k", 16))
        (RESULTS / cfg["nom"]).mkdir(parents=True, exist_ok=True)
        (RESULTS / cfg["nom"] / "recherche.json").write_text(json.dumps({"config": cfg, **m}, ensure_ascii=False, indent=1))
        out.append({"config": cfg["nom"], **m})
        print(cfg["nom"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    print(pd.DataFrame(out).to_string(index=False))


# ----------------------------------------------------------------------------- generation


def make_client(gen: dict):
    from sfar_rag.generation.llm import make_client as mk
    return mk(gen.get("fournisseur", "ldh"), gen.get("base_url"), gen.get("cle_env"), gen.get("projet"))


def cmd_lancer(args) -> None:
    from sfar_rag.evaluation import benchmark as E
    from sfar_rag.evaluation import export
    from sfar_rag.generation import rag as P
    for path in args.configs:
        cfg = load_config(path)
        run = RESULTS / cfg["nom"]
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        if cfg.get("systeme") == "sfar-arbre":
            run_sfar_arbre(cfg, run, args.n)
            continue
        rows = E.load_enriched(BENCH)
        examples = E.few_shot_examples(E.load_enriched(PROJECT / "data" / "benchmark" / "questions_enriched_draft.jsonl"))
        ex_ids = {e["id"] for e in examples}
        questions = [r["q"] for r in rows if r["question_id"].removesuffix("-V") not in ex_ids][: args.n]
        retriever = build_retriever(cfg)
        docs = retriever.exp.docs
        with (run / "corpus.jsonl").open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"chunk_id": d.chunk_id, "text": d.text, "filename": d.filename}, ensure_ascii=False) + "\n")
        gen = cfg["generation"]
        if gen.get("protocole") == "production":
            from sfar_rag.generation.production import run_production
            run_production(questions, retriever.exp, make_client(gen), gen, run / "reponses.jsonl", P.question_text,
                           workers=gen.get("paralleles", 3))
        else:
          P.run_pipeline(gen["prompt"], P.PROMPTS[gen["prompt"]], questions, retriever, make_client(gen), gen["modele"],
                       out_jsonl=run / "reponses.jsonl", k=cfg["recherche"].get("k", 16), examples=examples,
                       workers=gen.get("paralleles", 4), temperature=gen.get("temperature", 0.0),
                       max_tokens=gen.get("max_tokens"))
        try:
            print("export ->", export.export_run(run, BENCH, cfg))
        except ImportError:
            print("sfar_evaluator absent : export vers l'évaluateur ignoré (voir external/README.md)")


def run_sfar_arbre(cfg: dict, run: Path, n: int | None) -> None:
    from sfar_rag.evaluation import export
    from sfar_rag.retrieval import engine as X
    gen = cfg.get("generation", {})
    repo = EXTERNAL / "datathon-sfar-rag"
    cmd = [sys.executable, "-m", "sfar_arbre", "bench", "--sortie", str(run / "sfar_arbre"),
           "--paralleles", str(gen.get("paralleles", 3)), "--modele", gen["modele"]]
    env = dict(os.environ)
    if gen.get("fournisseur", "ldh") == "ldh":
        cmd += ["--fournisseur", "ldh"]
    else:
        from sfar_rag.generation.llm import PROVIDERS, api_key
        url, var = PROVIDERS.get(gen["fournisseur"], (gen.get("base_url"), gen.get("cle_env")))
        cmd += ["--fournisseur", "http", "--url", gen.get("base_url") or url]
        env["SFAR_LLM_CLE"] = api_key(gen.get("cle_env") or var)
    if n:
        cmd += ["--limite", str(n)]
    for _ in range(3):   # its resume re-does only failed questions
        subprocess.run(cmd, cwd=repo, env=env, check=False)
    cards = {d.chunk_id: d.text for d in X.corpus_arbre_actes(repo / "donnees-v3.1/arbre_sfar.json",
                                                              repo / "donnees-v3.1/RFE-antibioprophylaxie-V3.1.txt")}
    print("export ->", export.export_sfar_arbre(run, run / "sfar_arbre", BENCH, cfg, cards))


# ----------------------------------------------------------------------------- judge & report


def judge_config(spec: str, out: Path) -> tuple[Path, dict]:
    """'mistral:mistral-large-latest' | 'ldh:<model>' | path to a TOML -> (toml path, env)."""
    if spec.endswith(".toml"):
        return Path(spec), dict(os.environ)
    provider, model = spec.split(":", 1)
    env = dict(os.environ)
    if provider == "ldh":
        import ldh_llm
        base_url, key = ldh_llm.credentials(ldh_llm.default_project())
        env["SFAR_JUDGE_KEY"] = key
    else:
        from sfar_rag.generation.llm import PROVIDERS, api_key
        base_url, var = PROVIDERS[provider]
        env["SFAR_JUDGE_KEY"] = api_key(var)
    toml = out / f"juge_{provider}_{model.replace('/', '_')}.toml"
    toml.write_text(f'''provider = "{provider}"
base_url = "{base_url}"
model = "{model}"
api_key_env = "SFAR_JUDGE_KEY"
timeout_s = 300
attempt_limit = 3
structured_output = "json_object"

[parameters]
temperature = 0
max_tokens = 12000
''', encoding="utf-8")
    return toml, env


def cmd_juger(args) -> None:
    for d in args.runs:
        run = Path(d)
        ev = run / "evaluateur"
        toml, env = judge_config(args.juge, run)
        out = run / f"jugement_{toml.stem.removeprefix('juge_')}"
        base = [sys.executable, "-m", "sfar_evaluator"]
        subprocess.run(base + ["evaluate", "--dataset", str(BENCH), "--predictions", str(ev / "predictions.jsonl"),
                               "--manifest", str(ev / "run_manifest.json"), "--config", str(toml),
                               "--output-dir", str(out), "--resume"], env=env, check=False)
        subprocess.run(base + ["retrieval", "--dataset", str(BENCH), "--predictions", str(ev / "predictions.jsonl"),
                               "--manifest", str(ev / "run_manifest.json"), "--evaluation", str(out),
                               "--k", "3", "6", "12", "--output-dir", str(out / "recherche")], env=env, check=False)


def cmd_rapport(args) -> None:
    runs = sorted(str(p) for p in RESULTS.glob("**/jugement_*") if (p / "evaluations.jsonl").exists())
    if args.juge:
        runs = [r for r in runs if args.juge in r]
    if not runs:
        raise SystemExit("aucun run jugé dans results/")
    out = RESULTS / "_rapport"
    subprocess.run([sys.executable, "-m", "sfar_evaluator", "report", "--runs", *runs, "--output-dir", str(out)], check=False)
    print("rapport ->", out / "report.html")


def cmd_facettes(args) -> None:
    """Validate configs/crag_facettes.yaml and show which benchmark questions trigger each facet."""
    import re
    from sfar_rag.evaluation import benchmark as E
    from sfar_rag.retrieval.facettes import load_facets
    path = Path(args.fichier) if args.fichier else PROJECT / "configs" / "crag_facettes.yaml"
    rules = load_facets(path)   # raises a readable error if the file is wrong
    rows = E.load_enriched(BENCH)
    print(f"{path} : {len(rules)} facette(s) active(s), syntaxe OK\n")
    for name, trig, subq, ev in rules:
        hits = [r for r in rows if trig.search(r["proposed"]["question"])]
        # does the annotated evidence of these questions contain the facet's proof words?
        proved = sum(1 for r in hits if any(ev.search(e.get("exact_quote") or "") for e in r["evidence_current"]))
        print(f"■ {name} — {len(hits)} question(s) du benchmark la déclenchent ; "
              f"preuve présente dans les passages de référence pour {proved}/{len(hits)}")
        print(f"   sous-requête : {subq}")
        for r in hits[: args.exemples]:
            print(f"   · {r['legacy_id']:5s} {r['proposed']['question'][:110]}")
        print()
    rec = sum(1 for r in rows if re.search(r"\bR\d+\.\d+", r["proposed"]["question"]))
    print(f"(+ facette automatique « identifiant de recommandation » R1.x : {rec} question(s))")


def cmd_donnees(args) -> None:
    import pymupdf
    from rag_sfar.ingestion.chunker import chunk_corpus
    from sfar_rag.generation import rag as P
    from sfar_rag.parsing.manifest_blocks import load_rfe_blocks
    from sfar_rag.parsing.pymupdf_text import document_to_markdown
    pdf = DATA / "source_integrale" / "guide_integral.pdf"
    pages = document_to_markdown(pymupdf.open(pdf))
    (DATA / "pages_md").mkdir(parents=True, exist_ok=True)
    for p, txt in pages.items():
        (DATA / "pages_md" / f"page_{p:03d}.md").write_text(txt, encoding="utf-8")
    (DATA / "guide_v31_full.md").write_text("\n".join(pages[p] for p in sorted(pages)), encoding="utf-8")
    blocks = load_rfe_blocks(DATA / "manifest.json", DATA / "pages_md")
    P.Bm25Retriever.build(chunk_corpus(blocks, strategy="table_aware_sota")).save(DATA / "index_bm25")
    print(f"{len(pages)} pages, {len(blocks)} blocs, index -> {DATA / 'index_bm25'}")
    if args.ocr:
        subprocess.run([sys.executable, str(PROJECT / "scripts" / "ocr_docling.py")], cwd=PROJECT, check=False)


def main() -> None:
    ap = argparse.ArgumentParser(prog="sfar-rag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("donnees"); s.add_argument("--ocr", action="store_true"); s.set_defaults(f=cmd_donnees)
    s = sub.add_parser("recherche"); s.add_argument("configs", nargs="+"); s.set_defaults(f=cmd_recherche)
    s = sub.add_parser("lancer"); s.add_argument("configs", nargs="+"); s.add_argument("--n", type=int); s.set_defaults(f=cmd_lancer)
    s = sub.add_parser("juger"); s.add_argument("runs", nargs="+")
    s.add_argument("--juge", default="mistral:mistral-large-latest"); s.set_defaults(f=cmd_juger)
    s = sub.add_parser("facettes"); s.add_argument("--fichier"); s.add_argument("--exemples", type=int, default=3)
    s.set_defaults(f=cmd_facettes)
    s = sub.add_parser("rapport"); s.add_argument("--juge", default=None); s.set_defaults(f=cmd_rapport)
    a = ap.parse_args()
    os.chdir(PROJECT)
    a.f(a)


if __name__ == "__main__":
    main()

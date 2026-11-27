"""Protocole « production » : génération par le moteur rag_sfar (profil PRODUCTION), recherche sur notre corpus."""
from __future__ import annotations
import json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

class ClientAdapter:
    def __init__(self, client, model, temperature=None, max_tokens=None):
        self.client, self.model, self.temperature, self.max_tokens = client, model, temperature, max_tokens
    def complete(self, system_prompt, user_prompt, temperature=None, max_tokens=None, **opts):
        from rag_sfar.generation.client import strip_reasoning
        from sfar_rag.generation.rag import content_text
        kw = {"model": self.model, "temperature": self.temperature if self.temperature is not None else (temperature or 0.0),
              "max_tokens": self.max_tokens or max_tokens or 1024}
        if opts.get("enable_thinking") is not None:
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": bool(opts["enable_thinking"])}}
        resp = self.client.chat.completions.create(messages=[{"role": "system", "content": system_prompt},
                                                             {"role": "user", "content": user_prompt}], **kw)
        text, _ = content_text(resp.choices[0].message); u = resp.usage
        usage = {"prompt_tokens": int(u.prompt_tokens or 0), "completion_tokens": int(u.completion_tokens or 0),
                 "total_tokens": int(u.total_tokens or 0)} if u else {}
        self.last_model = getattr(resp, "model", None)
        return strip_reasoning((text or "").strip()), usage

def run_production(questions, retriever_wrapper, client, gen, out_jsonl: Path, question_text, workers=3):
    from rag_sfar.generation.client import SfarRagEngine
    from rag_sfar.generation.profile import PRODUCTION
    llm = ClientAdapter(client, gen["modele"], gen.get("temperature"), gen.get("max_tokens"))
    engine = SfarRagEngine(retriever=retriever_wrapper.retriever, llm=llm, default_config=retriever_wrapper.cfg,
                           attach_provenance=PRODUCTION.attach_provenance, gen_config=PRODUCTION.generation_config())
    done = set()
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip() and (json.loads(l).get("raw") or "").strip(): done.add(json.loads(l)["id"])
    todo = [q for q in questions if q["id"] not in done]
    print(f"production : {len(done)} déjà faites, {len(todo)} à faire ({workers} en parallèle)", flush=True)
    lock = Lock()
    def ask(q):
        t0 = time.time(); r = engine.answer(question_text(q), mode=PRODUCTION.open_mode)
        return {"pipeline": "production", "id": q["id"], "type": q.get("type"), "question": q["question"],
                "raw": r.answer, "answer": r.answer, "mode": r.mode, "chunk_ids": [h.chunk.chunk_id for h in r.retrieved_chunks],
                "prompt_tokens": r.token_usage.get("prompt_tokens"), "completion_tokens": r.token_usage.get("completion_tokens"),
                "seconds": round(time.time() - t0, 2), "model_version": getattr(llm, "last_model", None),
                "context_chars": r.extra.get("context_chars"), "warnings": list(r.verification.warnings or [])}
    with out_jsonl.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(ask, q): q for q in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            try: row = fut.result()
            except Exception as e:
                print(f"  {futs[fut]['id']}: {type(e).__name__}: {str(e)[:150]}", flush=True); continue
            if not row["raw"].strip(): continue
            with lock: f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if n % 10 == 0 or n == len(todo): print(f"  {n}/{len(todo)}", flush=True)

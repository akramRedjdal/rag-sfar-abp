"""Judge each selected system as soon as its generation is finished (evaluateur/ exported).

    python scripts/juger_au_fil_de_leau.py --juge mistral:mistral-medium-latest --prompts P01,P02 --paralleles 6
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--juge", default="mistral:mistral-medium-latest")
ap.add_argument("--prompts", default="P01,P02")
ap.add_argument("--paralleles", type=int, default=6)
a = ap.parse_args()
tag = a.juge.replace(":", "_").replace("/", "_")
prompts = tuple(f"__{p}" for p in a.prompts.split(","))
wanted = {c.stem for c in (ROOT / "configs/systemes").glob("*.yaml") if c.stem.endswith(prompts)} | {"samuel_sfar_arbre"}


def ready(n):
    p = RES / n / "evaluateur" / "predictions.jsonl"
    return p.exists() and sum(1 for _ in p.open()) >= 150


def judged(n):
    e = RES / n / f"jugement_{tag}" / "evaluations.jsonl"
    return e.exists() and sum(1 for _ in e.open()) >= sum(1 for _ in (RES / n / "evaluateur" / "predictions.jsonl").open())


running: dict[str, subprocess.Popen] = {}
while True:
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M"), "jugé :", n, flush=True)
            del running[n]
    todo = sorted(n for n in wanted if n not in running and ready(n) and not judged(n))
    for n in todo[: max(0, a.paralleles - len(running))]:
        print(time.strftime("%H:%M"), "jugement lancé :", n, flush=True)
        running[n] = subprocess.Popen([sys.executable, "-m", "sfar_rag.cli", "juger", str(RES / n), "--juge", a.juge],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)
    left = [n for n in wanted if not (ready(n) and judged(n))]
    if not left and not running:
        print("tout est jugé", flush=True)
        break
    gen_alive = subprocess.run(["pgrep", "-f", "bin/sf[a]r-rag lancer"], capture_output=True).returncode == 0
    if not gen_alive and not running and not [n for n in left if ready(n)]:
        print("générations terminées ; non prêts :", sorted(n for n in left if not ready(n)), flush=True)
        break
    time.sleep(30)

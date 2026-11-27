"""One way to get an OpenAI-compatible chat client, on LibreDataHub or elsewhere.

    client = make_client("ldh")                       # LibreDataHub gateway (ldh_llm), billed to the project
    client = make_client("mistral")                   # https://api.mistral.ai/v1, key MISTRAL_API_KEY
    client = make_client("openai", base_url=..., key_var="MY_KEY")   # any compatible server (vLLM, LM Studio…)

API keys are read from the environment or from the project's `.env` (never from code or CLI).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
PROVIDERS = {
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


def api_key(var: str) -> str:
    if os.environ.get(var):
        return os.environ[var]
    env = PROJECT / ".env"
    if env.exists():
        vals = [l.split("=", 1)[1].strip().strip("'\"") for l in env.read_text(encoding="utf-8").splitlines()
                if l.strip().startswith(f"{var}=")]
        if vals and vals[-1]:
            return vals[-1]   # last definition wins
    raise SystemExit(f"Clé {var} introuvable (variable d'environnement ou {env})")


def make_client(provider: str = "ldh", base_url: str | None = None, key_var: str | None = None, project: str | None = None):
    """OpenAI-compatible client. provider: 'ldh' | 'mistral' | 'openai' | any name with base_url."""
    if provider == "ldh":
        import ldh_llm  # provided by LibreDataHub (not on PyPI)
        return ldh_llm.client(project or ldh_llm.default_project())
    from openai import OpenAI
    url, var = PROVIDERS.get(provider, (None, None))
    url, var = base_url or url, key_var or var
    if not url:
        raise SystemExit(f"fournisseur {provider!r} inconnu : préciser base_url")
    return OpenAI(base_url=url, api_key=api_key(var) if var else "none", max_retries=5)


def ldh_models(project: str | None = None) -> list[str]:
    import ldh_llm
    return ldh_llm.models(project or ldh_llm.default_project())

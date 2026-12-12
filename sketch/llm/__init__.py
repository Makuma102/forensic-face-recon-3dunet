import os
from pathlib import Path

from .base import CachedClient, CacheMiss, LLMClient, LLMResult, ScriptedClient


def load_env(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from an untracked ``.env`` (repo root by default) into os.environ.

    Variables already set in the environment win. The file is git-ignored; never commit keys.
    """
    path = Path(path) if path else Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_client(cfg: dict) -> LLMClient:
    """Build the client named in a config's ``llm`` section, wrapped in the disk cache."""
    provider = cfg.get("provider", "gemini")
    if cfg.get("offline"):  # replay from the cache only: no SDK, no key, no network
        inner = LLMClient()
        inner.provider, inner.model = provider, cfg["model"]
        params = {"temperature": cfg.get("temperature", 0.0), "seed": cfg.get("seed", 0)}
        if cfg.get("thinking_level"):
            params["thinking_level"] = cfg["thinking_level"]
        inner.params = lambda: params
    elif provider == "gemini":
        from .gemini import GeminiClient
        load_env()
        inner = GeminiClient(cfg["model"], temperature=cfg.get("temperature", 0.0), seed=cfg.get("seed", 0),
                             thinking_level=cfg.get("thinking_level"), rpm=cfg.get("rpm"))
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedClient(inner, cfg.get("cache_dir", "results/llm_cache"), offline=cfg.get("offline", False))


__all__ = ["CachedClient", "CacheMiss", "LLMClient", "LLMResult", "ScriptedClient", "load_env", "make_client"]

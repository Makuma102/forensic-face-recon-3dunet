from .base import CachedClient, CacheMiss, LLMClient, LLMResult, ScriptedClient


def make_client(cfg: dict) -> LLMClient:
    """Build the client named in a config's ``llm`` section, wrapped in the disk cache."""
    provider = cfg.get("provider", "gemini")
    if cfg.get("offline"):  # replay from the cache only: no SDK, no key, no network
        inner = LLMClient()
        inner.provider, inner.model = provider, cfg["model"]
        params = {"temperature": cfg.get("temperature", 0.0), "seed": cfg.get("seed", 0)}
        inner.params = lambda: params
    elif provider == "gemini":
        from .gemini import GeminiClient
        inner = GeminiClient(cfg["model"], temperature=cfg.get("temperature", 0.0), seed=cfg.get("seed", 0))
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedClient(inner, cfg.get("cache_dir", "results/llm_cache"), offline=cfg.get("offline", False))


__all__ = ["CachedClient", "CacheMiss", "LLMClient", "LLMResult", "ScriptedClient", "make_client"]

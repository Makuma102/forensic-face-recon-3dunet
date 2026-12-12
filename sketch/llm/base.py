"""Provider-independent LLM interface with an on-disk cache.

Every call is keyed by provider, model, parameters, system prompt, messages and
response schema. The cache file keeps the full request, the response and the
model version the provider reported, so any number in the paper can be traced
to the exact calls behind it and re-run offline.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class LLMResult:
    data: dict
    model_version: str = ""
    usage: dict = field(default_factory=dict)
    cached: bool = False


class LLMClient:
    """``messages`` is a list of {"role": "user" | "model", "text": str}."""

    provider = "base"
    model = ""

    def params(self) -> dict:
        return {}

    def generate_json(self, system: str, messages: list[dict], schema: dict) -> LLMResult:
        raise NotImplementedError


class CacheMiss(RuntimeError):
    pass


class CachedClient(LLMClient):
    """Wraps a client; ``offline=True`` never calls the provider (reproduce from the cache only)."""

    def __init__(self, inner: LLMClient, cache_dir: str | Path, offline: bool = False):
        self.inner, self.dir, self.offline = inner, Path(cache_dir), offline
        self.provider, self.model = inner.provider, inner.model

    def params(self) -> dict:
        return self.inner.params()

    def key(self, system: str, messages: list[dict], schema: dict) -> str:
        req = {"provider": self.provider, "model": self.model, "params": self.params(),
               "system": system, "messages": messages, "schema": schema}
        return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def generate_json(self, system: str, messages: list[dict], schema: dict) -> LLMResult:
        k = self.key(system, messages, schema)
        path = self.dir / k[:2] / f"{k}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(rec["response"], rec.get("model_version", ""), rec.get("usage", {}), cached=True)
        if self.offline:
            raise CacheMiss(f"no cached response for {k} (offline mode)")
        res = self.inner.generate_json(system, messages, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"provider": self.provider, "model": self.model, "params": self.params(),
               "system": system, "messages": messages, "schema": schema,
               "response": res.data, "model_version": res.model_version, "usage": res.usage,
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return res


class ScriptedClient(LLMClient):
    """Returns pre-written responses in order; for tests and dry runs. Records every request."""

    provider = "scripted"
    model = "scripted"

    def __init__(self, responses: list[dict]):
        self.responses, self.requests = list(responses), []

    def generate_json(self, system: str, messages: list[dict], schema: dict) -> LLMResult:
        self.requests.append({"system": system, "messages": messages})
        if not self.responses:
            raise RuntimeError("ScriptedClient ran out of responses")
        return LLMResult(self.responses.pop(0), model_version="scripted")


def to_dict(r: LLMResult) -> dict:
    return asdict(r)

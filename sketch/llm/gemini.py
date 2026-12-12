"""Gemini backend (google-genai SDK) with JSON-schema constrained output.

The API key is read from GEMINI_API_KEY (or GOOGLE_API_KEY), or from an untracked
``.env`` file at the repo root (see :func:`sketch.llm.load_env`). Use a pinned
model code and report it, together with the ``model_version`` the API returns,
in the paper. Witness statements are sent to Google: check the Gemini API
data-use terms for the tier you use before running the witness study (on the
free tier Google may use prompts to improve its products).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

from .base import LLMClient, LLMResult


class QuotaExhausted(RuntimeError):
    """The key's quota is used up for a long period (e.g. the free tier's daily limit). Re-run later:
    every finished call is cached, so a run resumes where it stopped."""


def _retry_delay(err: Exception) -> float | None:
    m = re.search(r"retry in ([\d.]+)s", str(err)) or re.search(r"'retryDelay': '(\d+)s'", str(err))
    return float(m.group(1)) if m else None


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, model: str, temperature: float = 0.0, seed: int = 0, api_key: str | None = None,
                 max_retries: int = 6, thinking_level: str | None = None, max_wait_s: float = 120.0,
                 rpm: float | None = None, timeout_s: float = 120.0):
        from google import genai  # imported here so the rest of the package works without the SDK

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("set GEMINI_API_KEY (environment or untracked .env)")
        from google.genai import types

        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        # client-side pacing so parallel workers stay under the key's requests-per-minute limit
        self._interval = 60.0 / rpm if rpm else 0.0
        self._lock, self._next = threading.Lock(), 0.0
        self.model, self.temperature, self.seed = model, temperature, seed
        self.max_retries, self.thinking_level, self.max_wait_s = max_retries, thinking_level, max_wait_s

    def params(self) -> dict:
        p = {"temperature": self.temperature, "seed": self.seed}
        if self.thinking_level:
            p["thinking_level"] = self.thinking_level
        return p

    def _config(self, system: str, schema: dict):
        from google.genai import types

        kw = dict(system_instruction=system, temperature=self.temperature, seed=self.seed,
                  response_mime_type="application/json", response_json_schema=schema)
        if self.thinking_level:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        return types.GenerateContentConfig(**kw)

    def _pace(self) -> None:
        if not self._interval:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._interval
        time.sleep(wait)

    def generate_json(self, system: str, messages: list[dict], schema: dict) -> LLMResult:
        from google.genai import errors, types

        contents = [types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in messages]
        config = self._config(system, schema)
        last = None
        for attempt in range(self.max_retries):
            self._pace()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                data = json.loads(resp.text)
                usage = resp.usage_metadata.model_dump(mode="json", exclude_none=True) if resp.usage_metadata else {}
                return LLMResult(data, model_version=resp.model_version or self.model, usage=usage)
            except json.JSONDecodeError as e:     # malformed output: ask again
                last = e
            except errors.ClientError as e:
                if e.code != 429:
                    raise                          # bad request, auth, ...: retrying will not help
                wait = _retry_delay(e)
                if wait is not None and wait > self.max_wait_s:
                    raise QuotaExhausted(f"{self.model}: quota exhausted, retry in {wait / 3600:.1f} h") from e
                last = e
                time.sleep(wait if wait is not None else 2 ** attempt * 5)
            except Exception as e:                 # network, 5xx: back off
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini call failed after {self.max_retries} attempts: {last}")

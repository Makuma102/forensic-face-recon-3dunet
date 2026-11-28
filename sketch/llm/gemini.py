"""Gemini backend (google-genai SDK) with JSON-schema constrained output.

The API key is read from GEMINI_API_KEY (or GOOGLE_API_KEY). Use a pinned,
stable model code and report it, together with the ``model_version`` the API
returns, in the paper. Witness statements are sent to Google: check the Gemini
API data-use terms for the tier you use before running the witness study.
"""
from __future__ import annotations

import json
import os
import time

from .base import LLMClient, LLMResult


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, model: str, temperature: float = 0.0, seed: int = 0, api_key: str | None = None,
                 max_retries: int = 4):
        from google import genai  # imported here so the rest of the package works without the SDK

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("set GEMINI_API_KEY")
        self.client = genai.Client(api_key=key)
        self.model, self.temperature, self.seed, self.max_retries = model, temperature, seed, max_retries

    def params(self) -> dict:
        return {"temperature": self.temperature, "seed": self.seed}

    def generate_json(self, system: str, messages: list[dict], schema: dict) -> LLMResult:
        from google.genai import types

        contents = [types.Content(role=m["role"], parts=[types.Part(text=m["text"])]) for m in messages]
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=self.temperature, seed=self.seed,
            response_mime_type="application/json", response_json_schema=schema)
        last = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                data = json.loads(resp.text)
                usage = resp.usage_metadata.model_dump(exclude_none=True) if resp.usage_metadata else {}
                return LLMResult(data, model_version=resp.model_version or self.model, usage=usage)
            except json.JSONDecodeError as e:   # malformed output: ask again
                last = e
            except Exception as e:              # network / rate limit: back off
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini call failed after {self.max_retries} attempts: {last}")

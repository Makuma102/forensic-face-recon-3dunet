"""LLM-assisted witness interview and refinement, producing a validated face specification.

The LLM proposes spec updates; :func:`sketch.spec.validate` keeps only entries
whose quote occurs in what the witness said. Every turn (prompt, raw response,
accepted and rejected entries) is logged so the interview can be audited.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import spec as S
from .llm import LLMClient
from .llm import prompts


def _turn_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "spec_update": S.llm_update_schema(),
            "next_question": {"type": ["string", "null"]},
            "done": {"type": "boolean"},
        },
        "required": ["spec_update", "next_question", "done"],
    }


def _refine_schema() -> dict:
    return {
        "type": "object",
        "properties": {"spec_update": S.llm_update_schema(), "unclear": {"type": ["string", "null"]}},
        "required": ["spec_update", "unclear"],
    }


class Interviewer:
    def __init__(self, client: LLMClient, language: str = "vi", max_questions: int = 15):
        if language not in prompts.LANG_NAME:
            raise ValueError(f"language must be one of {list(prompts.LANG_NAME)}")
        self.client, self.language, self.max_questions = client, language, max_questions
        self.transcript: list[dict] = []   # {"role": "witness" | "interviewer", "text"}
        self.spec = S.empty_spec()
        self.log: list[dict] = []
        self.done = False

    # ------------------------------------------------------------ helpers
    def witness_text(self) -> str:
        return "\n".join(t["text"] for t in self.transcript if t["role"] == "witness")

    def n_questions(self) -> int:
        return sum(t["role"] == "interviewer" for t in self.transcript)

    def _messages(self, instruction: str) -> list[dict]:
        convo = "\n".join(f"{t['role'].upper()}: {t['text']}" for t in self.transcript)
        text = (f"CONVERSATION SO FAR:\n{convo}\n\n"
                f"CURRENT FACE SPECIFICATION:\n{json.dumps(self.spec, ensure_ascii=False)}\n\n{instruction}")
        return [{"role": "user", "text": text}]

    def _apply(self, raw_update: dict, kind: str, response) -> set[str]:
        clean, problems = S.validate(raw_update or {}, self.witness_text())
        self.spec, regions = S.merge(self.spec, clean)
        self.log.append({"kind": kind, "response": response.data, "model_version": response.model_version,
                         "cached": response.cached, "accepted": clean, "rejected": problems,
                         "regions_changed": sorted(regions)})
        return regions

    # ------------------------------------------------------------ interview
    def start(self, free_account: str) -> str | None:
        """The witness's free recall, given before any question."""
        return self.answer(free_account)

    def answer(self, text: str) -> str | None:
        """Record a witness statement; return the next question, or None when the interview is over."""
        if self.done:
            raise RuntimeError("interview is finished")
        self.transcript.append({"role": "witness", "text": text})
        system = prompts.interviewer(self.language, self.max_questions)
        res = self.client.generate_json(system, self._messages("Return the next turn as JSON."), _turn_schema())
        self._apply(res.data.get("spec_update"), "interview", res)
        q = res.data.get("next_question")
        if res.data.get("done") or not q or self.n_questions() >= self.max_questions:
            self.done = True
            return None
        self.transcript.append({"role": "interviewer", "text": q})
        return q

    # ------------------------------------------------------------ refinement
    def refine(self, feedback: str) -> dict:
        """Witness feedback on a candidate ("mũi to hơn", "older"): returns regions to redraw and any question."""
        self.transcript.append({"role": "witness", "text": feedback})
        res = self.client.generate_json(prompts.refine(self.language),
                                        self._messages(f"WITNESS FEEDBACK: {feedback}\nReturn JSON."),
                                        _refine_schema())
        regions = self._apply(res.data.get("spec_update"), "refine", res)
        unclear = res.data.get("unclear")
        if unclear:
            self.transcript.append({"role": "interviewer", "text": unclear})
        return {"regions": sorted(regions), "question": unclear}

    # ------------------------------------------------------------ record
    def record(self) -> dict:
        return {"language": self.language, "provider": self.client.provider, "model": self.client.model,
                "params": self.client.params(), "transcript": self.transcript, "spec": self.spec, "log": self.log}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.record(), ensure_ascii=False, indent=1), encoding="utf-8")

"""Automatic audit of interviewer questions for leading content (English questions).

A question is flagged as *suggestive* when it names a facial feature or value the witness has not said
(e.g. "Did he have a beard?" before any mention of a beard), and as *closed* when it is a yes/no question.
This is a conservative screen, not a replacement for reading the transcripts: every flagged question is
listed with its term so it can be checked by hand.
"""
from __future__ import annotations

import re

from ..spec import FIELDS

_GENERIC = {"average", "normal", "none", "medium", "other", "under", "plus"}   # not features
_EXTRA = ("beard", "bearded", "moustache", "mustache", "goatee", "stubble", "sideburns", "glasses", "spectacles",
          "sunglasses", "scar", "tattoo", "mole", "freckles", "piercing", "earring", "earrings", "hat", "cap",
          "wrinkles", "bald", "balding", "dimple", "dimples", "makeup", "lipstick", "acne", "birthmark",
          "blonde", "brunette", "ginger", "fringe", "bangs", "ponytail", "braid", "bun", "dreadlocks")
_CLOSED = re.compile(r"^\s*(did|does|do|was|were|is|are|has|had|have|could you confirm|would you say)\b", re.I)


def _terms() -> set[str]:
    out = set(_EXTRA)
    for _, allowed in FIELDS.values():
        for v in allowed or ():
            for w in v.split("_"):
                if len(w) > 3 and w not in _GENERIC and not w.isdigit():
                    out.add(w)
    return out


TERMS = _terms()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def audit(question: str, witness_text: str) -> dict:
    said = _words(witness_text)
    said |= {w[:-1] for w in said if w.endswith("s")}
    q = _words(question)
    q |= {w[:-1] for w in q if w.endswith("s")}
    new_terms = sorted(t for t in q & TERMS if t not in said and t.rstrip("s") not in said)
    return {"question": question, "suggestive_terms": new_terms, "suggestive": bool(new_terms),
            "closed": bool(_CLOSED.match(question))}

"""Map face specifications and raw descriptions onto CelebA's binary attributes.

Two extractors produce the same output, ``{attribute: (value, weight)}``:

* :func:`from_spec`: the face specification written by the LLM (quotes already checked).
* :func:`from_keywords`: a transparent keyword baseline on the raw description, no LLM.

Only attributes with a clear counterpart in the specification are used. Attributes CelebA labels but the
specification deliberately leaves out (expression, make-up, "attractive", jewellery) are not scored.
"""
from __future__ import annotations

import re

CONF_WEIGHT = {"low": 0.5, "medium": 1.0, "high": 1.0}

# attributes both extractors can predict (the scored set)
SCORED = ("Male", "Young", "Bald", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Straight_Hair",
          "Wavy_Hair", "Receding_Hairline", "Bangs", "Eyeglasses", "Goatee", "Mustache", "No_Beard", "Big_Nose",
          "Big_Lips", "Bushy_Eyebrows", "Arched_Eyebrows", "Oval_Face", "Pale_Skin", "Chubby", "Wearing_Hat",
          "Narrow_Eyes", "Pointy_Nose")


def from_spec(spec: dict) -> dict[str, tuple[bool, float]]:
    f = {k: (e["value"], CONF_WEIGHT[e["confidence"]]) for k, e in spec.get("fields", {}).items()}
    out: dict[str, tuple[bool, float]] = {}

    def put(attr, value, w):
        out[attr] = (bool(value), w)

    if "sex" in f:
        put("Male", f["sex"][0] == "male", f["sex"][1])
    if "apparent_age" in f:
        v, w = f["apparent_age"]
        put("Young", v in ("under_20", "20s", "30s"), w)
    if "hair_length" in f:
        v, w = f["hair_length"]
        put("Bald", v == "bald", w)
    if "hair_colour" in f:
        v, w = f["hair_colour"]
        if v != "dyed":
            put("Black_Hair", v == "black", w)
            put("Blond_Hair", v == "blond", w)
            put("Brown_Hair", v in ("dark_brown", "brown", "light_brown"), w)
            put("Gray_Hair", v in ("grey", "white"), w)
    if "hair_texture" in f:
        v, w = f["hair_texture"]
        put("Straight_Hair", v == "straight", w)
        put("Wavy_Hair", v in ("wavy", "curly"), w)
    if "hairline" in f:
        v, w = f["hairline"]
        put("Receding_Hairline", v == "receding", w)
    if "hair_style" in f and re.search(r"\b(bangs|fringe)\b", f["hair_style"][0], re.I):
        put("Bangs", True, f["hair_style"][1])
    if "glasses" in f:
        v, w = f["glasses"]
        put("Eyeglasses", v != "none", w)
    if "facial_hair" in f:
        v, w = f["facial_hair"]
        put("No_Beard", v in ("none", "moustache"), w)
        put("Goatee", v == "goatee", w)
        put("Mustache", v == "moustache", w)
    if "nose_size" in f:
        v, w = f["nose_size"]
        if v != "average":
            put("Big_Nose", v == "large", w)
    if "nose_shape" in f:
        v, w = f["nose_shape"]
        if v in ("pointed", "narrow"):
            put("Pointy_Nose", True, w)
        elif v in ("flat", "broad", "bulbous"):
            put("Pointy_Nose", False, w)
    if "lip_thickness" in f:
        v, w = f["lip_thickness"]
        if v != "average":
            put("Big_Lips", v == "full", w)
    if "eyebrow_thickness" in f:
        v, w = f["eyebrow_thickness"]
        if v != "average":
            put("Bushy_Eyebrows", v == "thick", w)
    if "eyebrow_shape" in f:
        v, w = f["eyebrow_shape"]
        put("Arched_Eyebrows", v == "arched", w)
    if "eye_size" in f:
        v, w = f["eye_size"]
        if v == "small":
            put("Narrow_Eyes", True, w)
        elif v == "large":
            put("Narrow_Eyes", False, w)
    if "face_shape" in f:
        v, w = f["face_shape"]
        put("Oval_Face", v == "oval", w)
    if "skin_tone" in f:
        v, w = f["skin_tone"]
        if v != "light":
            put("Pale_Skin", v == "very_light", w)
    if "build" in f:
        v, w = f["build"]
        put("Chubby", v == "heavy", w)
    if "headwear" in f:
        v, w = f["headwear"]
        put("Wearing_Hat", not re.fullmatch(r"\s*(none|no|nothing)\s*", v, re.I), w)
    return out


# ------------------------------------------------------------------ keyword baseline (no LLM)

_NEG = r"\b(?:no|without|not|never|lacks?|free of)\b[\w\s,]{0,12}?"
_NEAR = r"(?:[\s,-]+[\w']+){0,2}[\s,-]+"   # up to two words in between
_RULES: list[tuple[str, bool, str]] = [
    # (attribute, value, pattern) ; first match per attribute wins, so negations come first
    ("Male", True, r"\b(man|male|boy|gentleman|guy|he|his|him)\b"),
    ("Male", False, r"\b(woman|female|girl|lady|she|her)\b"),
    ("Young", True, r"\b(young|teen\w*|twenties|youthful|in (his|her) (20s|30s)|thirties)\b"),
    ("Young", False, r"\b(old|older|elderly|middle[- ]aged|aged|forties|fifties|sixties|senior|mature)\b"),
    ("Bald", True, r"\bbald(ing)?\b"),
    ("Gray_Hair", True, r"\b(gr[ae]y|grey\w*|gray\w*|white|silver|salt and pepper)" + _NEAR + r"hair"),
    ("Blond_Hair", True, r"\b(blond\w*|fair[- ]haired|golden)" + _NEAR + r"hair|\bblond\w*\b"),
    ("Black_Hair", True, r"\b(black|jet black|raven)" + _NEAR + r"hair"),
    ("Brown_Hair", True, r"\b(brown|brunette|chestnut|auburn)" + _NEAR + r"hair|\bbrunette\b"),
    ("Straight_Hair", True, r"\bstraight\b[\w\s,-]{0,20}\bhair"),
    ("Wavy_Hair", True, r"\b(wavy|curly|curls|waves)\b"),
    ("Receding_Hairline", True, r"\breceding\b"),
    ("Bangs", True, r"\b(bangs|fringe)\b"),
    ("Eyeglasses", False, _NEG + r"\b(glasses|spectacles)\b"),
    ("Eyeglasses", True, r"\b(glasses|spectacles|eyeglasses)\b"),
    ("No_Beard", True, r"\b(clean[- ]?shaven|" + _NEG + r"(beard|facial hair))\b"),
    ("No_Beard", False, r"\b(beard\w*|bearded|stubble|goatee)\b"),
    ("Goatee", True, r"\bgoatee\b"),
    ("Mustache", True, r"\b(mustache|moustache)\b"),
    ("Big_Nose", True, r"\b(big|large|long|prominent|wide|broad)" + _NEAR + r"nose"),
    ("Big_Nose", False, r"\b(small|little|tiny|button)" + _NEAR + r"nose"),
    ("Pointy_Nose", True, r"\b(pointy|pointed|sharp)" + _NEAR + r"nose"),
    ("Big_Lips", True, r"\b(full|thick|big|plump|large)" + _NEAR + r"lips"),
    ("Big_Lips", False, r"\b(thin|small)" + _NEAR + r"lips"),
    ("Bushy_Eyebrows", True, r"\b(bushy|thick|heavy)" + _NEAR + r"(eye)?brows"),
    ("Bushy_Eyebrows", False, r"\b(thin|fine|light)" + _NEAR + r"(eye)?brows"),
    ("Arched_Eyebrows", True, r"\barched\b"),
    ("Narrow_Eyes", True, r"\b(narrow|small|squint\w*)" + _NEAR + r"eyes"),
    ("Narrow_Eyes", False, r"\b(big|large|wide)" + _NEAR + r"eyes"),
    ("Oval_Face", True, r"\boval\b"),
    ("Pale_Skin", True, r"\b(pale|very fair|porcelain)\b"),
    ("Chubby", True, r"\b(chubby|fat|plump|heavy[- ]set|overweight|chunky)\b"),
    ("Wearing_Hat", True, r"\b(hat|cap|beanie|hood)\b"),
]


def from_keywords(text: str) -> dict[str, tuple[bool, float]]:
    t = text.lower()
    out: dict[str, tuple[bool, float]] = {}
    for attr, value, pat in _RULES:
        if attr not in out and re.search(pat, t):
            out[attr] = (value, 1.0)
    # hair colour words are mutually exclusive: a stated colour implies the others are false
    colours = ("Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair")
    stated = [c for c in colours if out.get(c, (False,))[0]]
    if len(stated) == 1:
        for c in colours:
            out.setdefault(c, (False, 1.0))
    if out.get("Goatee", (False,))[0] or out.get("Mustache", (False,))[0]:
        out.setdefault("No_Beard", (False, 1.0))
    if out.get("Bald", (False,))[0]:
        for c in colours:
            out.pop(c, None)
    return out


# ------------------------------------------------------------------ scoring

def agreement(pred: dict[str, tuple[bool, float]], labels: dict) -> list[tuple[str, bool]]:
    """(attribute, prediction == CelebA label) for every scored attribute the extractor predicted."""
    return [(a, v == bool(labels[a])) for a, (v, _) in pred.items() if a in SCORED]


def match_score(pred: dict[str, tuple[bool, float]], labels: dict) -> float:
    """Attribute retrieval score of a gallery photo: +w per agreeing attribute, -w per disagreeing one."""
    return sum((w if v == bool(labels[a]) else -w) for a, (v, w) in pred.items() if a in SCORED)

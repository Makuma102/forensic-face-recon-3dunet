"""Face specification: the structured record the LLM interviewer writes and the image model reads.

Every field holds a value, the witness's confidence and the witness's own words
(``quote``) that support it. A field whose quote cannot be found in what the
witness actually said is dropped by :func:`validate`; this is how the pipeline
keeps the LLM from adding features the witness never mentioned.

Categorical values are English identifiers whatever language the witness used,
so the same spec can be scored against attribute labels and rendered as a prompt.
"""
from __future__ import annotations

import copy
import re
import unicodedata

CONFIDENCE = ("low", "medium", "high")

# field -> (region, allowed values or None for free text)
FIELDS: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "sex": ("whole", ("male", "female")),
    "apparent_age": ("whole", ("under_20", "20s", "30s", "40s", "50s", "60_plus")),
    "apparent_ancestry": ("whole", None),
    "build": ("whole", ("thin", "average", "heavy", "muscular")),
    "skin_tone": ("skin", ("very_light", "light", "medium", "olive", "brown", "dark")),
    "face_shape": ("whole", ("oval", "round", "square", "long", "heart", "diamond", "triangular")),
    "face_width": ("whole", ("narrow", "average", "wide")),
    "hair_length": ("hair", ("bald", "shaved", "very_short", "short", "medium", "long")),
    "hair_colour": ("hair", ("black", "dark_brown", "brown", "light_brown", "blond", "red", "grey", "white", "dyed")),
    "hair_texture": ("hair", ("straight", "wavy", "curly", "coily")),
    "hair_style": ("hair", None),
    "hairline": ("hair", ("normal", "receding", "high", "low")),
    "facial_hair": ("mouth", ("none", "stubble", "moustache", "goatee", "full_beard")),
    "eyebrow_thickness": ("brows", ("thin", "average", "thick")),
    "eyebrow_shape": ("brows", ("straight", "arched", "angled")),
    "eye_size": ("eyes", ("small", "average", "large")),
    "eye_shape": ("eyes", ("almond", "round", "hooded", "monolid", "downturned", "upturned")),
    "eye_spacing": ("eyes", ("close", "average", "wide")),
    "eye_colour": ("eyes", ("dark_brown", "brown", "hazel", "green", "blue", "grey")),
    "nose_size": ("nose", ("small", "average", "large")),
    "nose_shape": ("nose", ("straight", "hooked", "flat", "upturned", "pointed", "broad", "narrow", "bulbous")),
    "lip_thickness": ("mouth", ("thin", "average", "full")),
    "mouth_width": ("mouth", ("narrow", "average", "wide")),
    "chin": ("chin_jaw", ("receding", "average", "prominent", "pointed", "square", "cleft")),
    "jaw": ("chin_jaw", ("narrow", "average", "wide", "square")),
    "ear_size": ("ears", ("small", "average", "large")),
    "ear_protrusion": ("ears", ("flat", "average", "protruding")),
    "wrinkles": ("skin", ("none", "light", "moderate", "heavy")),
    "complexion": ("skin", None),
    "glasses": ("eyes", ("none", "glasses", "sunglasses")),
    "headwear": ("hair", None),
}
REGIONS = ("whole", "hair", "brows", "eyes", "nose", "mouth", "chin_jaw", "ears", "skin")


def empty_spec() -> dict:
    return {"fields": {}, "distinctive": []}


def region_of(field: str) -> str:
    return FIELDS[field][0]


# ---------------------------------------------------------------- JSON schema (for structured LLM output)

def _field_schema(allowed):
    value = {"type": "string"} if allowed is None else {"type": "string", "enum": list(allowed)}
    return {
        "type": "object",
        "properties": {
            "value": value,
            "confidence": {"type": "string", "enum": list(CONFIDENCE)},
            "quote": {"type": "string", "description": "the witness's own words, copied exactly"},
        },
        "required": ["value", "confidence", "quote"],
    }


def json_schema() -> dict:
    """JSON schema of a spec (or of a partial update to one): every field optional."""
    return {
        "type": "object",
        "properties": {
            "fields": {
                "type": "object",
                "properties": {name: _field_schema(allowed) for name, (_, allowed) in FIELDS.items()},
            },
            "distinctive": {
                "type": "array",
                "description": "scars, tattoos, moles, piercings, anything not covered by the fields",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "region": {"type": "string", "enum": list(REGIONS)},
                        "confidence": {"type": "string", "enum": list(CONFIDENCE)},
                        "quote": {"type": "string"},
                    },
                    "required": ["description", "region", "confidence", "quote"],
                },
            },
        },
    }


def llm_update_schema() -> dict:
    """Schema the LLM writes: ``fields`` is a list of {field, value, confidence, quote}.

    A list rather than an object keyed by field name, because constrained decoding emits object keys in
    schema order: once the model has passed a key it cannot go back, and in pilot calls it then put a value
    under the wrong field (grey hair recorded as "headwear"). Values are checked against the allowed values
    in :func:`validate`; :func:`fields_reference` lists them in the prompt.
    """
    item = {
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": list(FIELDS)},
            "value": {"type": "string"},
            "confidence": {"type": "string", "enum": list(CONFIDENCE)},
            "quote": {"type": "string", "description": "the witness's own words, copied exactly"},
        },
        "required": ["field", "value", "confidence", "quote"],
    }
    sch = json_schema()
    sch["properties"]["fields"] = {"type": "array", "items": item}
    return sch


def fields_reference() -> str:
    """One line per field with its allowed values, for the system prompt."""
    return "\n".join(f"- {name} ({region}): " + (" | ".join(allowed) if allowed else "short free text")
                     for name, (region, allowed) in FIELDS.items())


def _as_field_dict(fields) -> tuple[dict, list[str]]:
    if isinstance(fields, dict):
        return fields, []
    out, problems = {}, []
    for item in fields or []:
        if not isinstance(item, dict) or "field" not in item:
            problems.append(f"malformed field item {item!r}")
            continue
        if item["field"] in out:
            problems.append(f"{item['field']}: given twice, kept the last")
        out[item["field"]] = {k: item.get(k) for k in ("value", "confidence", "quote")}
    return out, problems


# ---------------------------------------------------------------- validation

def normalise_text(s: str) -> str:
    """Case-, whitespace- and punctuation-insensitive form used to match quotes (keeps Vietnamese diacritics)."""
    s = unicodedata.normalize("NFC", s).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def quote_found(quote: str, witness_text: str) -> bool:
    q = normalise_text(quote)
    return bool(q) and q in normalise_text(witness_text)


def validate(update: dict, witness_text: str) -> tuple[dict, list[str]]:
    """Keep only well-formed entries whose quote occurs in ``witness_text``; return (clean update, problems)."""
    clean = empty_spec()
    fields, problems = _as_field_dict(update.get("fields"))
    for name, entry in fields.items():
        if name not in FIELDS:
            problems.append(f"{name}: unknown field")
            continue
        allowed = FIELDS[name][1]
        if not isinstance(entry, dict):
            problems.append(f"{name}: not an object")
            continue
        value, conf, quote = entry.get("value"), entry.get("confidence"), entry.get("quote", "")
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name}: empty value")
        elif allowed is not None and value not in allowed:
            problems.append(f"{name}: value {value!r} not allowed")
        elif conf not in CONFIDENCE:
            problems.append(f"{name}: confidence {conf!r} not allowed")
        elif not quote_found(quote, witness_text):
            problems.append(f"{name}: quote {quote!r} not in witness statements")
        else:
            clean["fields"][name] = {"value": value.strip(), "confidence": conf, "quote": quote}
    for item in update.get("distinctive") or []:
        if not isinstance(item, dict) or not str(item.get("description", "")).strip():
            problems.append("distinctive: empty item")
        elif item.get("region") not in REGIONS or item.get("confidence") not in CONFIDENCE:
            problems.append(f"distinctive: bad region/confidence in {item!r}")
        elif not quote_found(item.get("quote", ""), witness_text):
            problems.append(f"distinctive: quote {item.get('quote')!r} not in witness statements")
        else:
            clean["distinctive"].append({k: item[k] for k in ("description", "region", "confidence", "quote")})
    return clean, problems


def merge(spec: dict, update: dict) -> tuple[dict, set[str]]:
    """Apply a validated update; later statements replace earlier ones. Returns (new spec, regions changed)."""
    out, regions = copy.deepcopy(spec), set()
    for name, entry in update.get("fields", {}).items():
        if out["fields"].get(name) != entry:
            out["fields"][name] = entry
            regions.add(region_of(name))
    for item in update.get("distinctive", []):
        if item not in out["distinctive"]:
            out["distinctive"].append(item)
            regions.add(item["region"])
    return out, regions


# ---------------------------------------------------------------- rendering to an image-model prompt

_AGE = {"under_20": "in {p} teens", "20s": "in {p} twenties", "30s": "in {p} thirties", "40s": "in {p} forties",
        "50s": "in {p} fifties", "60_plus": "over sixty"}


def _word(v: str) -> str:
    return v.replace("_", " ")


def to_prompt(spec: dict, style: str = "photo", min_confidence: str = "low") -> tuple[str, str]:
    """Deterministic (prompt, negative prompt). Fields below ``min_confidence`` are left out."""
    keep = CONFIDENCE[CONFIDENCE.index(min_confidence):]
    f = {k: e["value"] for k, e in spec["fields"].items() if e["confidence"] in keep}
    who = {"male": "man", "female": "woman"}.get(f.get("sex"), "person")
    pron = {"man": "his", "woman": "her"}.get(who, "their")
    subject = f"{who} {_AGE[f['apparent_age']].format(p=pron)}" if "apparent_age" in f else who
    if "apparent_ancestry" in f:
        subject = f"{f['apparent_ancestry']} {subject}"
    parts = []
    phrases = [
        ("build", "{} build"), ("face_shape", "{} face"), ("face_width", "{} face"), ("skin_tone", "{} skin"),
        ("hair_length", "{} hair"), ("hair_texture", "{} hair"), ("hair_colour", "{} hair"), ("hair_style", "{}"),
        ("hairline", "{} hairline"), ("eyebrow_thickness", "{} eyebrows"), ("eyebrow_shape", "{} eyebrows"),
        ("eye_size", "{} eyes"), ("eye_shape", "{} eyes"), ("eye_spacing", "{}-set eyes"), ("eye_colour", "{} eyes"),
        ("nose_size", "{} nose"), ("nose_shape", "{} nose"), ("lip_thickness", "{} lips"),
        ("mouth_width", "{} mouth"), ("chin", "{} chin"), ("jaw", "{} jaw"), ("ear_size", "{} ears"),
        ("ear_protrusion", "{} ears"), ("wrinkles", "{} wrinkles"), ("complexion", "{}"), ("headwear", "wearing {}"),
    ]
    for key, fmt in phrases:
        if key in f:
            parts.append(fmt.format(_word(f[key])))
    if f.get("facial_hair") not in (None, "none"):
        parts.append(_word(f["facial_hair"]))
    if f.get("glasses") in ("glasses", "sunglasses"):
        parts.append(f"wearing {f['glasses']}")
    parts += [d["description"] for d in spec["distinctive"] if d["confidence"] in keep]
    medium = ("frontal passport-style photograph, neutral expression, even lighting, plain background"
              if style == "photo" else "frontal forensic pencil sketch, neutral expression, plain background")
    prompt = f"{medium}, {subject}" + (", " + ", ".join(parts) if parts else "")
    negative = "smiling, tilted head, profile view, cartoon, extra people, text, watermark"
    if f.get("facial_hair") == "none":
        negative += ", beard, moustache"
    if f.get("glasses") == "none":
        negative += ", glasses"
    return prompt, negative


def uncertain_fields(spec: dict) -> list[str]:
    """Fields the witness was unsure about: varied across candidates instead of fixed."""
    return sorted(k for k, e in spec["fields"].items() if e["confidence"] == "low")

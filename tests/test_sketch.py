import json

import pytest

from sketch import spec as S
from sketch.interview import Interviewer
from sketch.llm import CachedClient, CacheMiss, LLMResult, ScriptedClient, make_client


def F(value, quote, conf="high"):
    return {"value": value, "confidence": conf, "quote": quote}


def test_validate_keeps_only_supported_entries():
    said = "Anh ta khoảng 30 tuổi, tóc ngắn màu đen. Mũi to, I think."
    upd = {"fields": {
        "apparent_age": F("30s", "khoảng 30 tuổi"),
        "hair_length": F("short", "TÓC NGẮN"),                # case-insensitive match
        "hair_colour": F("black", "màu đen"),
        "nose_size": F("large", "Mũi to, I think", "low"),
        "facial_hair": F("full_beard", "had a beard"),       # never said -> dropped
        "eye_colour": F("purple", "màu đen"),                 # value not allowed -> dropped
        "tattoo": F("yes", "tóc"),                            # unknown field -> dropped
    }, "distinctive": [{"description": "scar", "region": "skin", "confidence": "high", "quote": "vết sẹo"}]}
    clean, problems = S.validate(upd, said)
    assert set(clean["fields"]) == {"apparent_age", "hair_length", "hair_colour", "nose_size"}
    assert clean["distinctive"] == []
    assert len(problems) == 4


def test_merge_reports_changed_regions_and_prompt_is_deterministic():
    spec, regions = S.merge(S.empty_spec(), {"fields": {"sex": F("male", "a"), "nose_size": F("large", "b")},
                                             "distinctive": []})
    assert regions == {"whole", "nose"}
    spec2, regions2 = S.merge(spec, {"fields": {"nose_size": F("large", "b")}, "distinctive": []})
    assert regions2 == set()
    spec3, _ = S.merge(spec2, {"fields": {"apparent_age": F("30s", "c"), "glasses": F("none", "d"),
                                          "eye_shape": F("hooded", "e", "low")}, "distinctive": []})
    p, neg = S.to_prompt(spec3)
    assert p == S.to_prompt(spec3)[0]
    assert "man in his thirties" in p and "large nose" in p and "hooded eyes" in p
    assert "glasses" in neg
    assert "hooded" not in S.to_prompt(spec3, min_confidence="medium")[0]
    assert S.uncertain_fields(spec3) == ["eye_shape"]


def test_schema_covers_every_field():
    sch = S.json_schema()
    assert set(sch["properties"]["fields"]["properties"]) == set(S.FIELDS)
    json.dumps(sch)


def _turn(fields, q, done=False):
    return {"spec_update": {"fields": fields, "distinctive": []}, "next_question": q, "done": done}


def test_interview_flow_and_refinement():
    client = ScriptedClient([
        _turn({"sex": F("male", "một người đàn ông"), "hair_length": F("short", "tóc ngắn")},
              "Anh có thể tả đôi mắt của người đó không?"),
        _turn({"eye_size": F("small", "mắt nhỏ", "medium"), "eye_colour": F("blue", "mắt xanh")}, None, True),
        {"spec_update": {"fields": {"nose_size": F("large", "mũi to hơn")}, "distinctive": []}, "unclear": None},
    ])
    iv = Interviewer(client, language="vi")
    q = iv.start("Đó là một người đàn ông, tóc ngắn.")
    assert q.startswith("Anh có thể")
    assert iv.answer("Mắt nhỏ, tôi không chắc màu.") is None and iv.done
    assert set(iv.spec["fields"]) == {"sex", "hair_length", "eye_size"}   # "mắt xanh" never said
    assert iv.log[1]["rejected"]
    r = iv.refine("mũi to hơn")
    assert r == {"regions": ["nose"], "question": None}
    assert "Vietnamese" in client.requests[0]["system"]
    rec = iv.record()
    assert rec["provider"] == "scripted" and len(rec["log"]) == 3


def test_interview_stops_at_question_limit():
    client = ScriptedClient([_turn({}, "Q1?"), _turn({}, "Q2?"), _turn({}, "Q3?")])
    iv = Interviewer(client, language="en", max_questions=2)
    assert iv.start("A man.") == "Q1?"
    assert iv.answer("No idea.") == "Q2?"
    assert iv.answer("No idea.") is None and iv.done


class Counting(ScriptedClient):
    provider, model = "fake", "fake-1"

    def params(self):
        return {"temperature": 0.0}


def test_cache_hits_and_offline_replay(tmp_path):
    inner = Counting([{"a": 1}])
    c = CachedClient(inner, tmp_path)
    r1 = c.generate_json("sys", [{"role": "user", "text": "hi"}], {"type": "object"})
    r2 = c.generate_json("sys", [{"role": "user", "text": "hi"}], {"type": "object"})
    assert r1.data == r2.data == {"a": 1} and not r1.cached and r2.cached and len(inner.requests) == 1
    off = make_client({"provider": "fake", "model": "fake-1", "temperature": 0.0, "seed": 0,
                       "cache_dir": str(tmp_path), "offline": True})
    with pytest.raises(CacheMiss):
        off.generate_json("sys", [{"role": "user", "text": "other"}], {"type": "object"})


def test_gemini_request_shape(monkeypatch):
    pytest.importorskip("google.genai")
    from sketch.llm.gemini import GeminiClient

    seen = {}

    class Resp:
        text = '{"ok": true}'
        model_version = "gemini-test-001"
        usage_metadata = None

    class Models:
        def generate_content(self, model, contents, config):
            seen.update(model=model, contents=contents, config=config)
            return Resp()

    g = GeminiClient("gemini-test", api_key="dummy")
    g.client = type("C", (), {"models": Models()})()
    r = g.generate_json("SYS", [{"role": "user", "text": "hello"}], {"type": "object"})
    assert r == LLMResult({"ok": True}, "gemini-test-001", {})
    assert seen["model"] == "gemini-test" and seen["config"].system_instruction == "SYS"
    assert seen["config"].response_mime_type == "application/json" and seen["config"].temperature == 0.0
    assert seen["contents"][0].parts[0].text == "hello"

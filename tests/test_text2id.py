import numpy as np

from sketch import spec as S
from sketch.data.benchmark import build_benchmark
from sketch.eval import attributes as A
from sketch.eval import retrieval as R
from sketch.eval.leading import audit


def test_list_form_update_is_validated_like_the_dict_form():
    said = "A tanned old man with receding, greying hair."
    upd = {"fields": [
        {"field": "hair_colour", "value": "grey", "confidence": "high", "quote": "greying hair"},
        {"field": "hairline", "value": "receding", "confidence": "high", "quote": "receding"},
        {"field": "headwear", "value": "none", "confidence": "low", "quote": "a cap"},      # not said -> dropped
        {"field": "hair_colour", "value": "purple", "confidence": "high", "quote": "hair"},  # duplicate, bad value
    ], "distinctive": []}
    clean, problems = S.validate(upd, said)
    assert set(clean["fields"]) == {"hairline"}       # the later, invalid hair_colour replaced the valid one
    assert any("given twice" in p for p in problems)
    sch = S.llm_update_schema()
    assert sch["properties"]["fields"]["type"] == "array"
    assert "hair_colour (hair): black" in S.fields_reference()


def test_spec_to_celeba_attributes():
    F = lambda v, c="high": {"value": v, "confidence": c, "quote": "q"}  # noqa: E731
    spec = {"fields": {"sex": F("female"), "hair_colour": F("brown"), "facial_hair": F("none"),
                       "nose_size": F("average"), "glasses": F("glasses", "low")}, "distinctive": []}
    a = A.from_spec(spec)
    assert a["Male"] == (False, 1.0) and a["Brown_Hair"] == (True, 1.0) and a["Blond_Hair"] == (False, 1.0)
    assert a["No_Beard"] == (True, 1.0) and "Big_Nose" not in a and a["Eyeglasses"] == (True, 0.5)
    labels = {k: False for k in A.SCORED} | {"Brown_Hair": True, "No_Beard": True}
    # Male, 4 hair colours, No_Beard, Goatee, Mustache agree (8); low-confidence glasses disagrees (-0.5)
    assert A.match_score(a, labels) == 8 - 0.5


def test_keyword_baseline():
    k = A.from_keywords("A white man with black hair and no glasses. He is clean shaven.")
    assert k["Male"][0] and k["Black_Hair"][0] and not k["Gray_Hair"][0]
    assert k["Eyeglasses"] == (False, 1.0) and k["No_Beard"] == (True, 1.0)
    assert A.from_keywords("A bald man with a goatee")["No_Beard"] == (False, 1.0)


def test_rank_with_ties():
    scores = np.array([[3, 1, 3, 3, 0],      # true idx 0 tied with 2 others -> expected rank 2
                       [0, 5, 1, 1, 1]])     # true idx 1 alone at the top -> rank 1
    above, ties = R.true_ranks(scores, np.array([0, 1]))
    assert above.tolist() == [0, 0] and ties.tolist() == [2, 0]
    assert np.allclose(R.hit_prob(above, ties, 1), [1 / 3, 1])
    assert np.allclose(R.hit_prob(above, ties, 2), [2 / 3, 1])
    s = R.summary(above, ties, ks=(1,), n_boot=50)
    assert abs(s["rank1"] - (1 / 3 + 1) / 2) < 1e-9 and s["mean_rank"] == 1.5
    assert R.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


def test_leading_question_audit():
    assert audit("Did he have a beard?", "a man with short hair")["suggestive"]
    assert audit("Did he have a beard?", "a man with short hair")["closed"]
    a = audit("Can you describe the lower part of his face?", "a man with short hair")
    assert not a["suggestive"] and not a["closed"]
    assert not audit("Tell me more about the beard.", "he had a beard")["suggestive"]
    assert audit("Anything else, such as scars or tattoos?", "a man")["suggestive_terms"] == ["scar", "tattoo"]
    assert not audit("Can you describe his hair under the cap?", "he wore a cap")["suggestive"]


def test_benchmark_galleries_are_nested_and_use_another_photo():
    index = [{"stem": f"{c}_{i}", "celeb_id": c} for c in range(30) for i in range(3)]
    f2t = [{"response_id": c, "filename": f"{c}_0.jpg", "description": f"person {c}"} for c in range(10)]
    b = build_benchmark(f2t, index, n_queries=5, gallery_sizes=[10, 20], seed=1)
    small, large = b["galleries"]["10"], b["galleries"]["20"]
    assert large[:10] == small and len({g["celeb_id"] for g in large}) == 20
    for q in b["queries"]:
        assert q["gallery_stem"] != q["query_stem"] and q["gallery_stem"].startswith(f"{q['celeb_id']}_")
        assert sum(g["celeb_id"] == q["celeb_id"] for g in large) == 1

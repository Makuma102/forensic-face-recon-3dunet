"""Evaluate description-to-identity retrieval on the Face2Text/CelebA benchmark.

    python scripts/eval_text2id.py --bench benchmarks/text2id_face2text_test_s0.json --celeba data/celeba \
        --specs results/text2id/interview_turn1 --out results/text2id/eval.json

Methods (all scored on the same queries: those with a saved LLM specification):

  kw_attr      keyword attributes from the raw description (no LLM)  x  gallery attributes
  llm_attr     attributes from the LLM face specification              x  gallery attributes
  clip_raw     CLIP text embedding of the raw description              x  CLIP image embedding   (B1)
  clip_spec    CLIP text embedding of the specification rendered as a prompt  x  CLIP image embedding
  fusion       clip_raw + llm_attr (CLIP-predicted gallery attributes), per-query z-scores, equal weights
               fixed in advance (no tuning on the test set)

Gallery attributes come from two sources, reported separately: CelebA's annotated labels ("labels", an
upper bound: a perfect attribute classifier) and CLIP zero-shot predictions ("clip", what a deployed system
would have). Attribute fidelity is the agreement of each extractor with the CelebA labels of the photo the
description was written for.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch import spec as S  # noqa: E402
from sketch.eval import attributes as A  # noqa: E402
from sketch.eval import retrieval as R  # noqa: E402
from sketch.eval.leading import audit  # noqa: E402

# zero-shot prompts for gallery attributes: (positive, negative)
ZS = {
    "Male": ("a photo of a man", "a photo of a woman"),
    "Young": ("a photo of a young person", "a photo of an old person"),
    "Bald": ("a photo of a bald person", "a photo of a person with hair"),
    "Black_Hair": ("a photo of a person with black hair", "a photo of a person without black hair"),
    "Blond_Hair": ("a photo of a person with blond hair", "a photo of a person without blond hair"),
    "Brown_Hair": ("a photo of a person with brown hair", "a photo of a person without brown hair"),
    "Gray_Hair": ("a photo of a person with grey hair", "a photo of a person without grey hair"),
    "Straight_Hair": ("a photo of a person with straight hair", "a photo of a person with curly hair"),
    "Wavy_Hair": ("a photo of a person with wavy hair", "a photo of a person with straight hair"),
    "Receding_Hairline": ("a photo of a person with a receding hairline", "a photo of a person with a full hairline"),
    "Bangs": ("a photo of a person with bangs", "a photo of a person without bangs"),
    "Eyeglasses": ("a photo of a person wearing glasses", "a photo of a person without glasses"),
    "Goatee": ("a photo of a man with a goatee", "a photo of a person without a goatee"),
    "Mustache": ("a photo of a man with a mustache", "a photo of a person without a mustache"),
    "No_Beard": ("a photo of a person with no beard", "a photo of a man with a beard"),
    "Big_Nose": ("a photo of a person with a big nose", "a photo of a person with a small nose"),
    "Big_Lips": ("a photo of a person with big lips", "a photo of a person with thin lips"),
    "Bushy_Eyebrows": ("a photo of a person with bushy eyebrows", "a photo of a person with thin eyebrows"),
    "Arched_Eyebrows": ("a photo of a person with arched eyebrows", "a photo of a person with straight eyebrows"),
    "Oval_Face": ("a photo of a person with an oval face", "a photo of a person with a round face"),
    "Pale_Skin": ("a photo of a person with pale skin", "a photo of a person with tanned skin"),
    "Chubby": ("a photo of a chubby person", "a photo of a slim person"),
    "Wearing_Hat": ("a photo of a person wearing a hat", "a photo of a person without a hat"),
    "Narrow_Eyes": ("a photo of a person with narrow eyes", "a photo of a person with wide open eyes"),
    "Pointy_Nose": ("a photo of a person with a pointy nose", "a photo of a person with a flat nose"),
}
_MEDIUM = "frontal passport-style photograph, neutral expression, even lighting, plain background, "


def spec_text(spec: dict) -> str:
    p = S.to_prompt(spec)[0]
    return "a photo of a " + (p[len(_MEDIUM):] if p.startswith(_MEDIUM) else p)


def zscore(m: np.ndarray) -> np.ndarray:
    sd = m.std(1, keepdims=True)
    return (m - m.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--celeba", required=True)
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-model", default="ViT-B-16")
    ap.add_argument("--clip-pretrained", default="laion2b_s34b_b88k")
    args = ap.parse_args()

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    index = {r["stem"]: r for r in json.loads((Path(args.celeba) / "index.json").read_text())}
    img_dir = Path(args.celeba) / "img"
    specs = {}
    for q in bench["queries"]:
        f = Path(args.specs) / f"{q['qid']}.json"
        if f.exists():
            specs[q["qid"]] = json.loads(f.read_text(encoding="utf-8"))
    queries = [q for q in bench["queries"] if q["qid"] in specs]
    print(f"{len(queries)} of {len(bench['queries'])} queries have an LLM specification")

    # ---------------------------------------------------------------- extractors
    kw = [A.from_keywords(q["description"]) for q in queries]
    llm = [A.from_spec(specs[q["qid"]]["spec"]) for q in queries]

    fidelity = {}
    for name, preds in (("kw_attr", kw), ("llm_attr", llm)):
        per_attr: dict[str, list[bool]] = {}
        n_pred = []
        for q, p in zip(queries, preds):
            ag = A.agreement(p, index[q["query_stem"]])
            n_pred.append(len(ag))
            for a, ok in ag:
                per_attr.setdefault(a, []).append(ok)
        allv = [ok for v in per_attr.values() for ok in v]
        fidelity[name] = {"attrs_per_description": float(np.mean(n_pred)), "agreement": float(np.mean(allv)),
                          "n_judgements": len(allv),
                          "per_attribute": {a: {"n": len(v), "agreement": float(np.mean(v))}
                                            for a, v in sorted(per_attr.items())}}

    # LLM log statistics: quotes rejected by validation, distinctive items, follow-up question audit
    rejected = sum(len(specs[q["qid"]]["log"][0]["rejected"]) for q in queries)
    proposed = sum(len(specs[q["qid"]]["log"][0]["accepted"]["fields"]) + len(specs[q["qid"]]["log"][0]["accepted"]
                                                                               ["distinctive"]) for q in queries)
    audits = [audit(specs[q["qid"]]["first_question"], q["description"]) for q in queries
              if specs[q["qid"]].get("first_question")]
    interview = {
        "spec_entries_accepted": proposed, "spec_entries_rejected": rejected,
        "fields_per_description": float(np.mean([len(specs[q["qid"]]["spec"]["fields"]) for q in queries])),
        "distinctive_per_description": float(np.mean([len(specs[q["qid"]]["spec"]["distinctive"]) for q in queries])),
        "asked_follow_up": len(audits), "suggestive_questions": sum(a["suggestive"] for a in audits),
        "closed_questions": sum(a["closed"] for a in audits),
        "flagged": [a for a in audits if a["suggestive"] or a["closed"]],
        "model_versions": sorted({specs[q["qid"]]["log"][0]["model_version"] for q in queries}),
    }

    # ---------------------------------------------------------------- CLIP
    from sketch.eval.clip_retrieval import Clip

    clip = Clip(args.clip_model, args.clip_pretrained)
    sizes = sorted(bench["galleries"], key=int)
    big = bench["galleries"][sizes[-1]]
    g_stems = [g["stem"] for g in big]
    print(f"encoding {len(g_stems)} gallery photos with {clip.name}")
    g_img = clip.encode_images([img_dir / f"{s}.png" for s in g_stems], cache_dir=Path(args.celeba) / "clip_cache")
    t_raw = clip.encode_text([q["description"] for q in queries])
    t_spec = clip.encode_text([spec_text(specs[q["qid"]]["spec"]) for q in queries])

    # zero-shot gallery attributes
    pos = clip.encode_text([ZS[a][0] for a in A.SCORED])
    neg = clip.encode_text([ZS[a][1] for a in A.SCORED])
    zs_pred = (g_img @ pos.T) > (g_img @ neg.T)                                   # (G, attrs)
    zs_labels = [{a: bool(zs_pred[i, j]) for j, a in enumerate(A.SCORED)} for i in range(len(g_stems))]
    lab = np.array([[index[s][a] for a in A.SCORED] for s in g_stems])
    zs_acc = {a: float((zs_pred[:, j] == lab[:, j]).mean()) for j, a in enumerate(A.SCORED)}

    results = {"n_queries": len(queries), "clip": clip.name, "fidelity": fidelity, "interview": interview,
               "gallery_attr_zero_shot_accuracy": zs_acc, "flow": bench["flow"], "galleries": {}}
    for size in sizes:
        n = int(size)
        g = bench["galleries"][size]
        assert [x["stem"] for x in g] == g_stems[:n]          # nested galleries
        true_idx = np.array([next(i for i, x in enumerate(g) if x["celeb_id"] == q["celeb_id"]) for q in queries])
        g_lab = [index[s] for s in g_stems[:n]]
        mats = {
            "kw_attr@labels": np.array([[A.match_score(p, L) for L in g_lab] for p in kw]),
            "llm_attr@labels": np.array([[A.match_score(p, L) for L in g_lab] for p in llm]),
            "kw_attr@clip": np.array([[A.match_score(p, L) for L in zs_labels[:n]] for p in kw]),
            "llm_attr@clip": np.array([[A.match_score(p, L) for L in zs_labels[:n]] for p in llm]),
            "clip_raw": t_raw @ g_img[:n].T,
            "clip_spec": t_spec @ g_img[:n].T,
        }
        mats["fusion"] = zscore(mats["clip_raw"]) + zscore(mats["llm_attr@clip"])
        ranks = {m: R.true_ranks(s, true_idx) for m, s in mats.items()}
        res = {m: R.summary(*r) for m, r in ranks.items()}
        res["chance"] = {f"rank{k}": k / n for k in (1, 5, 10, 50, 100)}
        comps = {}
        for a, b in (("llm_attr@labels", "kw_attr@labels"), ("llm_attr@clip", "kw_attr@clip"),
                     ("clip_spec", "clip_raw"), ("fusion", "clip_raw")):
            for k in (10, 50):
                comps[f"{a} vs {b} @rank{k}"] = R.paired_test(*ranks[a], *ranks[b], k=k)
        # one Wilcoxon test per pair of methods (it compares expected ranks, so it does not depend on k)
        pair_p = {c.split(" @")[0]: v["wilcoxon_rank_p"] for c, v in comps.items()}
        holm = R.holm(pair_p)
        for c in comps:
            comps[c]["holm_p"] = holm[c.split(" @")[0]]
        res["comparisons"] = comps
        res["cmc"] = {m: R.cmc(*r, max_k=min(100, n)) for m, r in ranks.items()}
        results["galleries"][size] = res

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    for size, res in results["galleries"].items():
        print(f"\ngallery {size}")
        for m, r in res.items():
            if m in ("comparisons", "cmc"):
                continue
            print(f"  {m:18s} " + " ".join(f"r{k}={r.get(f'rank{k}', 0):.3f}" for k in (1, 10, 50, 100))
                  + (f"  mean_rank={r['mean_rank']:.0f}" if "mean_rank" in r else ""))
    print("\nfidelity", {k: (round(v["agreement"], 3), round(v["attrs_per_description"], 2)) for k, v in fidelity.items()})
    print("interview", {k: v for k, v in interview.items() if k != "flagged"})


if __name__ == "__main__":
    main()

"""Render an eval_text2id.py result file as a Markdown results section.

    python scripts/report_text2id.py results/text2id/eval_final.json > docs/sketch_results.md
"""
from __future__ import annotations

import json
import sys

NAMES = {
    "clip_raw": "B1 CLIP, raw description",
    "clip_spec": "CLIP, LLM spec rendered as text",
    "kw_attr@labels": "B2 keyword attributes, gallery labels (upper bound)",
    "llm_attr@labels": "LLM spec attributes, gallery labels (upper bound)",
    "kw_attr@clip": "B2 keyword attributes, CLIP-predicted gallery attributes",
    "llm_attr@clip": "LLM spec attributes, CLIP-predicted gallery attributes",
    "fusion": "Fusion: B1 + LLM attributes (fixed equal weights)",
}


def pct(x):
    return f"{100 * x:.1f}"


def ci(r, k):
    lo, hi = r[f"rank{k}_ci"]
    return f"{pct(r[f'rank{k}'])} [{pct(lo)}, {pct(hi)}]"


def main(path):
    r = json.load(open(path, encoding="utf-8"))
    iv, fid = r["interview"], r["fidelity"]
    out = [f"# Description-to-identity results ({r['n_queries']} human-written descriptions)", "",
           f"LLM: {', '.join(iv['model_versions'])} (temperature 0, seed 0). Text-image model: {r['clip']}. "
           "Data: Face2Text v2.1 test split (descriptions written by people looking at a CelebA photo) and CelebA "
           "identities. Each query is one description of one person; the gallery holds a *different* photo of that "
           "person and one photo of every distractor identity. Rank-k = % of queries whose person is in the top k "
           "(ties broken at random, in expectation). Brackets: 95 % bootstrap CI over queries.", ""]
    for size, g in r["galleries"].items():
        out += [f"## Gallery of {int(size):,} people", "",
                "| Method | Rank-1 % | Rank-10 % | Rank-50 % | Rank-100 % | Mean rank |", "|---|---|---|---|---|---|"]
        order = sorted((m for m in g if m in NAMES), key=lambda m: -g[m]["rank10"])
        for m in order:
            s = g[m]
            out.append(f"| {NAMES[m]} | {pct(s['rank1'])} | {ci(s, 10)} | {ci(s, 50)} | {pct(s['rank100'])} | "
                       f"{s['mean_rank']:.0f} |")
        c = g["chance"]
        out.append(f"| Chance | {pct(c['rank1'])} | {pct(c['rank10'])} | {pct(c['rank50'])} | {pct(c['rank100'])} | "
                   f"{(int(size) + 1) / 2:.0f} |")
        out += ["", "Paired comparisons (difference in rank-k, percentage points, 95 % paired bootstrap CI; "
                "p: Wilcoxon signed-rank test on expected rank, one per pair of methods, Holm-corrected over the 4 pairs):", "",
                "| Comparison | k | Difference | CI | Holm p |", "|---|---|---|---|---|"]
        for name, v in g["comparisons"].items():
            a, b = name.split(" @")[0].split(" vs ")
            out.append(f"| {NAMES[a]} vs {NAMES[b]} | {v['k']} | {100 * v['diff']:+.1f} | "
                       f"[{100 * v['diff_ci'][0]:+.1f}, {100 * v['diff_ci'][1]:+.1f}] | {v['holm_p']:.2g} |")
        out.append("")
    out += ["## Attribute fidelity", "",
            "Agreement of the extracted attributes with CelebA's labels for the photo the description was written "
            "about (only attributes the extractor committed to).", "",
            "| Extractor | Attributes per description | Agreement with CelebA labels % | Judgements |", "|---|---|---|---|"]
    for k, label in (("kw_attr", "Keyword rules (no LLM)"), ("llm_attr", "LLM face specification")):
        f = fid[k]
        out.append(f"| {label} | {f['attrs_per_description']:.2f} | {pct(f['agreement'])} | {f['n_judgements']} |")
    out += ["", "## Interview first turn", "",
            f"- Spec entries accepted: {iv['spec_entries_accepted']}; rejected by quote validation (the quoted words "
            f"were not in the description, or the value was not allowed): {iv['spec_entries_rejected']} "
            f"({pct(iv['spec_entries_rejected'] / (iv['spec_entries_accepted'] + iv['spec_entries_rejected']))} %).",
            f"- Fields per description: {iv['fields_per_description']:.2f}; distinctive items: "
            f"{iv['distinctive_per_description']:.2f}.",
            f"- Follow-up questions asked: {iv['asked_follow_up']}; flagged as naming an unmentioned feature: "
            f"{iv['suggestive_questions']}; yes/no questions: {iv['closed_questions']}.", ""]
    if iv["flagged"]:
        out += ["Flagged questions (for manual review):", ""]
        out += [f"- \"{a['question']}\" (terms: {', '.join(a['suggestive_terms']) or '-'}; closed: {a['closed']})"
                for a in iv["flagged"]]
        out.append("")
    zs = r["gallery_attr_zero_shot_accuracy"]
    out += ["## CLIP zero-shot gallery attributes", "",
            "Accuracy against CelebA labels on the gallery photos: "
            + ", ".join(f"{a} {pct(v)}" for a, v in sorted(zs.items(), key=lambda kv: -kv[1])) + ".", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])

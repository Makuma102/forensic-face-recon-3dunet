# Description-to-identity results (1000 human-written descriptions)

LLM: gemini-3.5-flash-lite (temperature 0, seed 0). Text-image model: ViT-B-16/laion2b_s34b_b88k. Data: Face2Text v2.1 test split (descriptions written by people looking at a CelebA photo) and CelebA identities. Each query is one description of one person; the gallery holds a *different* photo of that person and one photo of every distractor identity. Rank-k = % of queries whose person is in the top k (ties broken at random, in expectation). Brackets: 95 % bootstrap CI over queries.


## What this experiment shows and what it does not

- **Main finding.** On descriptions written while looking at a photo, searching the gallery with the raw text (CLIP, B1) finds the person more often than any method that goes through the LLM's structured face specification. Rewriting the description as a specification loses identity information (free wording such as "chiselled jaw" or "droopy features" is compressed into fixed values), and attribute matching is weaker still. This is the risk named in the plan ("B1 may beat generation"), measured on real data.
- **LLM vs keyword rules.** The LLM commits to more attributes per description (8.2 vs 6.3) at the same agreement with CelebA labels (80.5 % vs 79.2 %), but this does not improve attribute retrieval.
- **Not tested here: the interview itself.** Each description was used as the witness's free account; the follow-up questions were generated and audited but not answered, because answering them needs a person who saw the face. Whether follow-up questions recover information a free account misses, the core claim of the interview design, can only be tested in the witness study.
- **Not tested here: image generation.** No face was drawn: the free tier allows no Gemini image calls and this machine has no GPU. B3/B5 and the full system need either billing or a GPU.
- **Caveats.** CelebA attribute labels are noisy and subjective (e.g. "Oval_Face", "Narrow_Eyes"); "gallery labels" rows are an upper bound for attribute retrieval, not a deployable method. CLIP truncates text at 77 tokens. Descriptions describe the query photo; the gallery uses another photo, so hair, glasses and age can differ. The fusion weights were fixed before looking at results and not tuned.
- **Reproducibility.** Benchmark: `benchmarks/text2id_face2text_test_s0.json` (seed 0). LLM config: `configs/sketch_llm_lite.yaml`. Every LLM request and response is cached under `results/llm_cache/` (not committed; it holds the descriptions and model outputs) and `offline: true` replays it. The 1,000 first turns used two free-tier keys on the same model (`gemini-3.5-flash-lite`) and settings because of the daily limit.

Commands:

```bash
python scripts/prepare_text2id.py --celeba data/celeba --face2text data/face2text/clean_test_2.1.json \
    --n-queries 1000 --gallery-sizes 1000 10000 --out benchmarks/text2id_face2text_test_s0.json
python scripts/run_interview_turn.py --bench benchmarks/text2id_face2text_test_s0.json \
    --config configs/sketch_llm_lite.yaml --out results/text2id/turn1_flash_lite
python scripts/eval_text2id.py --bench benchmarks/text2id_face2text_test_s0.json --celeba data/celeba \
    --specs results/text2id/turn1_flash_lite --out results/text2id/eval_final.json
python scripts/report_text2id.py results/text2id/eval_final.json > docs/sketch_results.md
```

## Gallery of 1,000 people

| Method | Rank-1 % | Rank-10 % | Rank-50 % | Rank-100 % | Mean rank |
|---|---|---|---|---|---|
| B1 CLIP, raw description | 3.2 | 15.9 [13.7, 18.3] | 42.7 [39.6, 45.7] | 60.3 | 117 |
| CLIP, LLM spec rendered as text | 2.6 | 12.9 [10.9, 15.1] | 32.4 [29.3, 35.3] | 48.5 | 169 |
| Fusion: B1 + LLM attributes (fixed equal weights) | 2.2 | 12.2 [10.2, 14.3] | 35.2 [32.2, 38.0] | 51.9 | 154 |
| B2 keyword attributes, gallery labels (upper bound) | 1.3 | 8.2 [6.8, 9.5] | 25.4 [23.0, 27.5] | 40.4 | 214 |
| LLM spec attributes, gallery labels (upper bound) | 1.2 | 7.8 [6.5, 9.1] | 23.6 [21.4, 25.8] | 37.1 | 249 |
| B2 keyword attributes, CLIP-predicted gallery attributes | 1.1 | 5.9 [4.8, 7.0] | 20.8 [18.7, 22.8] | 34.1 | 239 |
| LLM spec attributes, CLIP-predicted gallery attributes | 0.7 | 4.7 [3.7, 5.7] | 17.4 [15.5, 19.4] | 29.1 | 311 |
| Chance | 0.1 | 1.0 | 5.0 | 10.0 | 500 |

Paired comparisons (difference in rank-k, percentage points, 95 % paired bootstrap CI; p: Wilcoxon signed-rank test on expected rank, one per pair of methods, Holm-corrected over the 4 pairs):

| Comparison | k | Difference | CI | Holm p |
|---|---|---|---|---|
| LLM spec attributes, gallery labels (upper bound) vs B2 keyword attributes, gallery labels (upper bound) | 10 | -0.3 | [-1.4, +0.7] | 9.6e-06 |
| LLM spec attributes, gallery labels (upper bound) vs B2 keyword attributes, gallery labels (upper bound) | 50 | -1.8 | [-3.4, -0.2] | 9.6e-06 |
| LLM spec attributes, CLIP-predicted gallery attributes vs B2 keyword attributes, CLIP-predicted gallery attributes | 10 | -1.2 | [-2.2, -0.3] | 1.4e-21 |
| LLM spec attributes, CLIP-predicted gallery attributes vs B2 keyword attributes, CLIP-predicted gallery attributes | 50 | -3.4 | [-5.0, -1.8] | 1.4e-21 |
| CLIP, LLM spec rendered as text vs B1 CLIP, raw description | 10 | -3.0 | [-5.0, -1.1] | 1.3e-30 |
| CLIP, LLM spec rendered as text vs B1 CLIP, raw description | 50 | -10.3 | [-13.0, -7.6] | 1.3e-30 |
| Fusion: B1 + LLM attributes (fixed equal weights) vs B1 CLIP, raw description | 10 | -3.7 | [-5.8, -1.6] | 1.9e-16 |
| Fusion: B1 + LLM attributes (fixed equal weights) vs B1 CLIP, raw description | 50 | -7.5 | [-10.5, -4.5] | 1.9e-16 |

## Gallery of 10,000 people

| Method | Rank-1 % | Rank-10 % | Rank-50 % | Rank-100 % | Mean rank |
|---|---|---|---|---|---|
| B1 CLIP, raw description | 1.0 | 3.7 [2.6, 4.9] | 10.9 [9.0, 13.0] | 16.2 | 1166 |
| CLIP, LLM spec rendered as text | 0.7 | 2.9 [1.9, 3.9] | 8.7 [7.0, 10.5] | 13.0 | 1708 |
| Fusion: B1 + LLM attributes (fixed equal weights) | 0.3 | 2.6 [1.7, 3.6] | 7.7 [6.0, 9.4] | 12.2 | 1511 |
| B2 keyword attributes, gallery labels (upper bound) | 0.1 | 1.3 [0.9, 1.7] | 5.2 [4.1, 6.2] | 8.5 | 2126 |
| LLM spec attributes, gallery labels (upper bound) | 0.1 | 1.2 [0.8, 1.6] | 4.9 [3.9, 5.9] | 8.1 | 2487 |
| B2 keyword attributes, CLIP-predicted gallery attributes | 0.1 | 0.9 [0.5, 1.3] | 3.4 [2.6, 4.2] | 5.8 | 2369 |
| LLM spec attributes, CLIP-predicted gallery attributes | 0.1 | 0.6 [0.3, 0.9] | 2.6 [1.9, 3.4] | 4.5 | 3104 |
| Chance | 0.0 | 0.1 | 0.5 | 1.0 | 5000 |

Paired comparisons (difference in rank-k, percentage points, 95 % paired bootstrap CI; p: Wilcoxon signed-rank test on expected rank, one per pair of methods, Holm-corrected over the 4 pairs):

| Comparison | k | Difference | CI | Holm p |
|---|---|---|---|---|
| LLM spec attributes, gallery labels (upper bound) vs B2 keyword attributes, gallery labels (upper bound) | 10 | -0.1 | [-0.5, +0.3] | 1e-05 |
| LLM spec attributes, gallery labels (upper bound) vs B2 keyword attributes, gallery labels (upper bound) | 50 | -0.3 | [-1.1, +0.5] | 1e-05 |
| LLM spec attributes, CLIP-predicted gallery attributes vs B2 keyword attributes, CLIP-predicted gallery attributes | 10 | -0.3 | [-0.7, +0.1] | 8.8e-22 |
| LLM spec attributes, CLIP-predicted gallery attributes vs B2 keyword attributes, CLIP-predicted gallery attributes | 50 | -0.8 | [-1.4, -0.2] | 8.8e-22 |
| CLIP, LLM spec rendered as text vs B1 CLIP, raw description | 10 | -0.8 | [-1.9, +0.2] | 7.5e-31 |
| CLIP, LLM spec rendered as text vs B1 CLIP, raw description | 50 | -2.2 | [-3.8, -0.6] | 7.5e-31 |
| Fusion: B1 + LLM attributes (fixed equal weights) vs B1 CLIP, raw description | 10 | -1.1 | [-2.3, +0.1] | 3.3e-15 |
| Fusion: B1 + LLM attributes (fixed equal weights) vs B1 CLIP, raw description | 50 | -3.2 | [-5.0, -1.4] | 3.3e-15 |

## Attribute fidelity

Agreement of the extracted attributes with CelebA's labels for the photo the description was written about (only attributes the extractor committed to).

| Extractor | Attributes per description | Agreement with CelebA labels % | Judgements |
|---|---|---|---|
| Keyword rules (no LLM) | 6.29 | 79.2 | 6285 |
| LLM face specification | 8.17 | 80.5 | 8169 |

## Interview first turn

- Spec entries accepted: 7608; rejected by quote validation (the quoted words were not in the description, or the value was not allowed): 261 (3.3 %).
- Fields per description: 6.76; distinctive items: 0.85.
- Follow-up questions asked: 999; flagged as naming an unmentioned feature: 1; yes/no questions: 2.

Flagged questions (for manual review):

- "Is there anything else distinctive about his appearance, such as scars, tattoos, or accessories?" (terms: scar, tattoo; closed: True)
- "Is there anything else you can recall about her appearance, such as her age or build?" (terms: -; closed: True)

## CLIP zero-shot gallery attributes

Accuracy against CelebA labels on the gallery photos: Male 98.6, Bald 96.8, Bangs 90.4, Gray_Hair 90.0, Eyeglasses 89.6, No_Beard 86.3, Young 85.4, Chubby 83.9, Goatee 78.9, Blond_Hair 78.7, Mustache 75.1, Big_Nose 74.9, Big_Lips 74.3, Wavy_Hair 73.4, Pale_Skin 67.5, Black_Hair 65.4, Bushy_Eyebrows 52.8, Wearing_Hat 52.2, Receding_Hairline 51.7, Pointy_Nose 49.9, Brown_Hair 49.5, Oval_Face 45.9, Arched_Eyebrows 42.4, Narrow_Eyes 35.8, Straight_Hair 29.9.


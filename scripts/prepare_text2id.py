"""Build the description-to-identity benchmark (Face2Text descriptions, CelebA identities).

    python scripts/prepare_text2id.py --celeba data/celeba --face2text data/face2text/clean_test_2.1.json \
        --n-queries 1000 --gallery-sizes 1000 10000 --out benchmarks/text2id_face2text_test_s0.json

Writes the benchmark (ids, photo names and descriptions only; no images) and extracts the needed photos to
``<celeba>/img/``. The CelebA index (identity + attributes per photo) is cached as ``<celeba>/index.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch.data import benchmark as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--celeba", required=True, help="folder with the flwrlabs/celeba parquet files")
    ap.add_argument("--face2text", required=True)
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--gallery-sizes", type=int, nargs="+", default=[1000, 10000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    idx_path = Path(args.celeba) / "index.json"
    if idx_path.exists():
        index = json.loads(idx_path.read_text())
    else:
        index = B.build_celeba_index(args.celeba)
        idx_path.write_text(json.dumps(index))
    print(f"CelebA index: {len(index)} photos, {len({r['celeb_id'] for r in index})} identities")

    bench = B.build_benchmark(B.load_face2text(args.face2text), index, args.n_queries, args.gallery_sizes,
                              seed=args.seed)
    bench["source"] = {"face2text": Path(args.face2text).name, "celeba": "flwrlabs/celeba img_align+identity+attr"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(bench, ensure_ascii=False, indent=1), encoding="utf-8")
    print("flow:", bench["flow"])

    stems = {q["query_stem"] for q in bench["queries"]}
    for g in bench["galleries"].values():
        stems |= {x["stem"] for x in g}
    n = B.extract_images(args.celeba, index, stems, Path(args.celeba) / "img")
    print(f"extracted {n} photos ({len(stems)} needed) -> {Path(args.celeba) / 'img'}")


if __name__ == "__main__":
    main()

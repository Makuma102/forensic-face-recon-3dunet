"""Description-to-identity benchmark from Face2Text (human-written descriptions) and CelebA (identities).

Face2Text v2.1 (Tanti et al., 2022; MIT licence; https://doi.org/10.5281/zenodo.6569853) holds 18,690
descriptions written by people for 12,227 CelebA photos. CelebA (Liu et al., 2015; non-commercial research
only) gives the identity of every photo and 40 binary attribute labels. Images are read from the parquet
files of the Hugging Face copy ``flwrlabs/celeba`` (config ``img_align+identity+attr``).

A query is one description of one photo. The gallery holds a *different* photo of the same person plus
photos of other people (distractors), one photo per identity, so a method must find the person, not the
photo it was described from. Galleries are nested (the small one is a subset of the large one) and always
contain every query identity.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path

ATTRS = ("5_o_Clock_Shadow Arched_Eyebrows Attractive Bags_Under_Eyes Bald Bangs Big_Lips Big_Nose Black_Hair "
         "Blond_Hair Blurry Brown_Hair Bushy_Eyebrows Chubby Double_Chin Eyeglasses Goatee Gray_Hair Heavy_Makeup "
         "High_Cheekbones Male Mouth_Slightly_Open Mustache Narrow_Eyes No_Beard Oval_Face Pale_Skin Pointy_Nose "
         "Receding_Hairline Rosy_Cheeks Sideburns Smiling Straight_Hair Wavy_Hair Wearing_Earrings Wearing_Hat "
         "Wearing_Lipstick Wearing_Necklace Wearing_Necktie Young").split()


def stem(filename: str) -> str:
    return Path(filename).stem


# ------------------------------------------------------------------ CelebA

def build_celeba_index(parquet_dir: str | Path) -> list[dict]:
    """One row per CelebA photo: stem, celeb_id, split, 40 attributes, parquet file and row (no image bytes)."""
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(Path(parquet_dir).glob("*.parquet")):
        split = f.name.split("-")[0]
        pf = pq.ParquetFile(f)
        offset = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["image", "celeb_id", *ATTRS])
            paths = t.column("image").combine_chunks().field("path").to_pylist()
            cols = {c: t.column(c).to_pylist() for c in ["celeb_id", *ATTRS]}
            for i, p in enumerate(paths):
                rows.append({"stem": stem(p), "celeb_id": cols["celeb_id"][i], "split": split,
                             "file": f.name, "row": offset + i, **{a: bool(cols[a][i]) for a in ATTRS}})
            offset += t.num_rows
    return rows


def extract_images(parquet_dir: str | Path, index: list[dict], stems: set[str], out_dir: str | Path) -> int:
    """Write the photos named in ``stems`` as PNG files ``<stem>.png``; returns the number written."""
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = {}
    for r in index:
        if r["stem"] in stems and not (out / f"{r['stem']}.png").exists():
            todo.setdefault(r["file"], set()).add(r["row"])
    n = 0
    for fname, rows in todo.items():
        pf = pq.ParquetFile(Path(parquet_dir) / fname)
        offset = 0
        for rg in range(pf.num_row_groups):
            nrows = pf.metadata.row_group(rg).num_rows
            want = [r - offset for r in rows if offset <= r < offset + nrows]
            if want:
                col = pf.read_row_group(rg, columns=["image"]).column("image").combine_chunks()
                for i in want:
                    img = col[i].as_py()
                    (out / f"{stem(img['path'])}.png").write_bytes(img["bytes"])
                    n += 1
            offset += nrows
    return n


def load_image(path: str | Path):
    from PIL import Image

    return Image.open(io.BytesIO(Path(path).read_bytes())).convert("RGB")


# ------------------------------------------------------------------ Face2Text

def load_face2text(path: str | Path) -> list[dict]:
    """A cleaned Face2Text split: list of {response_id, filename, description}."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_benchmark(face2text: list[dict], index: list[dict], n_queries: int, gallery_sizes: list[int],
                    seed: int = 0) -> dict:
    """Pick ``n_queries`` descriptions (one per identity) and build nested galleries.

    Exclusions are counted and returned, so the selection can be reported as a flow diagram.
    """
    rng = random.Random(seed)
    by_stem = {r["stem"]: r for r in index}
    by_id: dict[int, list[str]] = {}
    for r in index:
        by_id.setdefault(r["celeb_id"], []).append(r["stem"])
    for v in by_id.values():
        v.sort()

    flow = {"descriptions": len(face2text)}
    cands = [d for d in face2text if stem(d["filename"]) in by_stem]
    flow["photo_found_in_celeba"] = len(cands)
    cands = [d for d in cands if len(by_id[by_stem[stem(d["filename"])]["celeb_id"]]) >= 2]
    flow["identity_has_second_photo"] = len(cands)
    per_id: dict[int, list[dict]] = {}
    for d in sorted(cands, key=lambda d: d["response_id"]):
        per_id.setdefault(by_stem[stem(d["filename"])]["celeb_id"], []).append(d)
    flow["identities"] = len(per_id)
    ids = sorted(per_id)
    rng.shuffle(ids)
    ids = ids[:n_queries]
    flow["queries"] = len(ids)

    queries = []
    for cid in ids:
        d = rng.choice(per_id[cid])
        q_stem = stem(d["filename"])
        others = [s for s in by_id[cid] if s != q_stem]
        queries.append({"qid": str(d["response_id"]), "description": d["description"], "query_stem": q_stem,
                        "celeb_id": cid, "gallery_stem": rng.choice(others)})

    # distractor identities: never a query identity; any identity with a photo
    query_ids = set(ids)
    pool = sorted(c for c in by_id if c not in query_ids)
    rng.shuffle(pool)
    need_max = max(gallery_sizes) - len(queries)
    if min(gallery_sizes) < len(queries) or need_max > len(pool):
        raise ValueError(f"gallery sizes {gallery_sizes} impossible with {len(queries)} queries")
    distractors = [{"celeb_id": c, "stem": rng.choice(by_id[c])} for c in pool[:need_max]]
    true_items = [{"celeb_id": q["celeb_id"], "stem": q["gallery_stem"]} for q in queries]
    galleries = {str(s): true_items + distractors[:s - len(queries)] for s in sorted(gallery_sizes)}
    return {"seed": seed, "flow": flow, "queries": queries, "galleries": galleries}

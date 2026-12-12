"""Run a witness interview in the terminal (pilot sessions) and save the full record.

    export GEMINI_API_KEY=...
    python scripts/interview.py --config configs/sketch_llm.yaml --out results/interviews/p01.json

Type the free account first, then answer each question. An empty line ends the interview.
Afterwards, refinement feedback can be typed; an empty line stops.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch import spec as S  # noqa: E402
from sketch.interview import Interviewer  # noqa: E402
from sketch.llm import make_client  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sketch_llm.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", choices=["vi", "en"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    iv = Interviewer(make_client(cfg["llm"]), language=args.language or cfg["interview"]["language"],
                     max_questions=cfg["interview"]["max_questions"])
    first = input("Witness, free account:\n> ").strip()
    q = iv.start(first) if first else None
    while q:
        a = input(f"\n{q}\n> ").strip()
        if not a:
            break
        q = iv.answer(a)
    print("\nSpecification:\n" + json.dumps(iv.spec, ensure_ascii=False, indent=1))
    print("\nPrompt:", S.to_prompt(iv.spec)[0])
    while True:
        fb = input("\nRefinement feedback (empty to stop):\n> ").strip()
        if not fb:
            break
        r = iv.refine(fb)
        print("Regions to redraw:", r["regions"], "| question:", r["question"])
    iv.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()

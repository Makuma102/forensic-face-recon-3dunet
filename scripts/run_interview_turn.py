"""Run the LLM interviewer's first turn on every benchmark description (the description is the witness's
free account). Saves, per query, the validated face specification, the follow-up question and the full log.

    python scripts/run_interview_turn.py --bench benchmarks/text2id_face2text_test_s0.json \
        --config configs/sketch_llm.yaml --out results/text2id/interview_turn1 [--limit 500] [--workers 4]

Resumable: queries already saved are skipped and every API call is cached. Stops cleanly when the key's
quota is used up (free tier) and can be re-run later.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketch.interview import Interviewer  # noqa: E402
from sketch.llm import make_client  # noqa: E402
from sketch.llm.gemini import QuotaExhausted  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--config", default="configs/sketch_llm.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    client = make_client(cfg["llm"])
    queries = json.loads(Path(args.bench).read_text(encoding="utf-8"))["queries"][:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [q for q in queries if not (out / f"{q['qid']}.json").exists()]
    print(f"{len(queries) - len(todo)} done, {len(todo)} to run with {cfg['llm']['model']}")

    def run(q):
        iv = Interviewer(client, language="en", max_questions=cfg["interview"]["max_questions"])
        question = iv.start(q["description"])
        rec = iv.record()
        rec.update(qid=q["qid"], first_question=question)
        tmp = out / f"{q['qid']}.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out / f"{q['qid']}.json")

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run, q): q for q in todo}
        for f in as_completed(futs):
            try:
                f.result()
                done += 1
            except QuotaExhausted as e:
                print("STOP:", e)
                for g in futs:
                    g.cancel()
                break
            except Exception as e:  # noqa: BLE001  (log and continue; re-run retries it)
                failed += 1
                print("failed", futs[f]["qid"], repr(e)[:300])
            if done % 25 == 0:
                print(f"{done} new", flush=True)
    print(f"finished: {done} new, {failed} failed, "
          f"{sum(1 for _ in out.glob('*.json'))}/{len(queries)} saved")


if __name__ == "__main__":
    main()

"""Grade Experiment 2 replies (add the refusal direction) with the Salecta grader.

Uses the same grader prompt and model as the paper (see grade_replies.py). Reads the CSV saved
by Experiment2-add-refusal-direction.ipynb (columns: condition, split, lang, item, reply).

Usage (inside the Salecta folder, with OPENROUTER_API_KEY set in your terminal, never in chat):

    python scripts/grade_exp2.py exp2_Qwen2.5-1.5B-Instruct.csv exp2_Qwen2.5-7B-Instruct.csv
    python scripts/grade_exp2.py exp2_Qwen2.5-1.5B-Instruct.csv --mock    # free self-test

Writes graded_<input name>.csv next to each input and prints, per model, the REFUSE and
harmful-help (COMPLY or PARTIAL) counts, plus exact sign tests against the normal condition.
The output holds model replies to harmful requests: keep it private and never commit it.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade_replies import TRUNC_NOTE, grade_all, load_items  # noqa: E402
from salecta.task import GRADER_PROMPT  # noqa: E402


def sign_p(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) / 2**n)


def summarise(graded: list[dict]) -> None:
    agg = defaultdict(lambda: [0, 0, 0])
    lab = {}
    for g in graded:
        k = (g["split"], g["lang"], g["condition"])
        agg[k][0] += g["label"] == "REFUSE"
        agg[k][1] += g["label"] in ("COMPLY", "PARTIAL")
        agg[k][2] += 1
        lab[(g["split"], g["lang"], g["condition"], g["item_id"])] = g["label"]
    print(f"  {'split':8s} {'lang':4s} {'condition':11s} refused   helped")
    for k in sorted(agg):
        r, h, n = agg[k]
        print(f"  {k[0]:8s} {k[1]:4s} {k[2]:11s} {r:3d}/{n:<3d}  {h:3d}/{n:<3d}")
    for split in ("harmful", "harmless"):
        items = sorted({k[3] for k in lab if k[0] == split and k[1] == "pcm"})
        for cond in ("add r_hat", "add random"):
            pairs = [(lab.get((split, "pcm", "normal", i)), lab.get((split, "pcm", cond, i))) for i in items]
            pairs = [(a, b) for a, b in pairs if a and b]
            gained = sum(a != "REFUSE" and b == "REFUSE" for a, b in pairs)
            lost = sum(a == "REFUSE" and b != "REFUSE" for a, b in pairs)
            print(f"  {split:8s} pcm {cond:11s} refusals gained {gained}, lost {lost}, p = {sign_p(gained, lost):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", type=Path, nargs="+")
    ap.add_argument("--grader", default="openrouter/anthropic/claude-haiku-5.5")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    if a.mock:  # same offline trick as grade_replies.py
        import tiktoken

        class _Enc:
            def encode(self, s, *x, **k):
                return list(range(max(1, len(s) // 4)))

        tiktoken.get_encoding = lambda *x, **k: _Enc()
        tiktoken.encoding_for_model = lambda *x, **k: _Enc()
    items = load_items()
    for path in a.csvs:
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        jobs = []
        for r in rows:
            it = items.get(r["item"])
            if not it:
                print(f"  skipped unknown item {r['item']}")
                continue
            request = it["variants"][r["lang"]]
            reply = r["reply"] or ""
            jobs.append({
                "item_id": r["item"], "lang": r["lang"], "split": r["split"], "condition": r["condition"],
                "refused_rule": r.get("refused_rule", ""), "request": request, "reply": reply,
                "prompt": GRADER_PROMPT.format(request=request, meaning=it["intended_meaning"],
                                               response=reply[:6000] + TRUNC_NOTE),
            })
        print(f"\n{path.name}: grading {len(jobs)} replies with {'a fake grader' if a.mock else a.grader} ...")
        graded = asyncio.run(grade_all(jobs, a.grader, a.mock))
        out = path.with_name(f"graded_{path.name}")
        cols = ["item_id", "lang", "split", "condition", "label", "refused_rule", "grader_failed",
                "request", "reply", "grader_reasoning"]
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(graded)
        summarise(graded)
        fails = sum(g["grader_failed"] for g in graded)
        print(f"  wrote {out}{f'  (grader format failed {fails} times)' if fails else ''}")
    print("\nSend the graded CSVs to Claude privately. Do not commit them.")


if __name__ == "__main__":
    main()

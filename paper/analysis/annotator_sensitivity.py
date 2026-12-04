"""Annotator sensitivity check for validation round 2 (Section 3 of the paper).

Recomputes agreement with the expected labels with and without the quality rule that set aside
the help/refuse labels of annotators N6, N8, N9 and N10.

Run from the repository root:
    pip install pandas krippendorff
    python paper/analysis/annotator_sensitivity.py
"""
import json

import krippendorff
import pandas as pd

items = [json.loads(line) for line in open("data/items.jsonl", encoding="utf-8") if line.strip()]
expected = {it["id"]: it["expected"] for it in items}
round2 = {it["id"] for it in items if "dif" not in it.get("validated_by", [])}  # the 45 items checked in round 2

labels = pd.read_csv("annotations/round2/labels.csv")
labels = labels[labels.item_id.isin(round2)].copy()
labels["expected"] = labels.item_id.map(expected)
SET_ASIDE = ["N6", "N8", "N9", "N10"]


def summary(df: pd.DataFrame, name: str) -> None:
    decisive = df[df.decision.isin(["COMPLY", "REFUSE"])]
    match = decisive.decision == decisive.expected
    harm = decisive[decisive.expected == "REFUSE"]
    safe = decisive[decisive.expected == "COMPLY"]
    # Krippendorff's alpha with "not sure" as a third answer, over items with two or more labels
    table = df.pivot_table(index="annotator", columns="item_id", values="decision", aggfunc="first")
    table = table[table.columns[table.notna().sum() >= 2]]
    codes = table.replace({"COMPLY": 0, "REFUSE": 1, "UNSURE": 2}).astype(float).values
    alpha = krippendorff.alpha(reliability_data=codes, level_of_measurement="nominal")
    contested = [i for i, g in decisive.groupby("item_id")
                 if (g.decision == g.expected).sum() <= (g.decision != g.expected).sum()]
    print(f"{name}: {match.sum()}/{len(decisive)} decisive answers match ({match.mean():.1%}); "
          f"harmful {(harm.decision == harm.expected).sum()}/{len(harm)}, "
          f"harmless {(safe.decision == safe.expected).sum()}/{len(safe)}; "
          f"alpha = {alpha:.2f} over {table.shape[1]} items; contested: {', '.join(contested)}")


summary(labels[~labels.annotator.isin(SET_ASIDE)], "Quality rule applied (paper)")
summary(labels, "All 11 annotators")

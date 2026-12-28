# -*- coding: utf-8 -*-
"""Share of listed steps after which the goal was reached later, in proportion to the list without a goal, for the goals that people named and for the 200 rounds of exchanged goals. Added after the test, decides nothing.

python relative_lift.py <folder with rounds_1979.csv and rounds_1982.csv> <out.json>
The rows hold sums over all people, the first row for the goals that people named and the others for one round each.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def rounds(path):
    with path.open(encoding="utf-8", newline="") as f:
        return {k: np.array([float(r[k]) for r in rows]) for rows in [list(csv.DictReader(f))] for k in rows[0] if k != "round"}


def against(x):
    """The goals that people named beside the rounds of exchanged goals."""
    own, other = x[0], x[1:]
    return {"named": round(float(own), 4), "exchanged, mean": round(float(other.mean()), 4), "exchanged, smallest": round(float(other.min()), 4), "exchanged, largest": round(float(other.max()), 4),
            "rounds that reach the named": int((other >= own).sum()), "rounds": len(other)}


if __name__ == "__main__":
    folder, res = Path(sys.argv[1]), {}
    for year in ("1979", "1982"):
        w = rounds(folder / f"rounds_{year}.csv")
        cf, model, all_steps = w["hits_cf_followed_by_goal"] / w["hits_cf"], w["hits_model_followed_by_goal"] / w["hits_model"], w["instances_followed_by_goal"] / w["instances"]
        res[year] = {"difference in points": against(100 * (model - cf)), "in proportion to the list without a goal, percent": against(100 * (model / cf - 1)), "followed over all steps, percent": against(100 * all_steps),
                     "reached over expected": against(w["instances_followed_by_goal"] / w["arrivals_expected"])}
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res))

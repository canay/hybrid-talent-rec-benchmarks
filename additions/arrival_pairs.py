# -*- coding: utf-8 -*-
"""How many pairs of a step and a goal have an arrival in the training careers, over all pairs and in the test instances. Describes, decides nothing.

python arrival_pairs.py <folder of the arrays> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

data, res = Path(sys.argv[1]), {}
for s in ("jobhop", "karrierewege"):
    f, t = np.load(data / f"{s}_fit.npz"), np.load(data / f"{s}_test.npz")
    A, K = f["arrived"], int(f["K"])
    r, c = np.nonzero(t["goals"] >= 0)
    step, goal = t["vq"][t["pos"][r]], t["goals"][r, c]
    res[s] = {"pairs of a step and another goal": K * (K - 1), "with an arrival": int((A > 0).sum()), "percent": float(100 * (A > 0).sum() / (K * (K - 1))), "test instances": len(r), "percent of test instances whose pair has an arrival": float(100 * (A[step, goal] > 0).mean())}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
print(json.dumps(res))

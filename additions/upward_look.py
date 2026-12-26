# -*- coding: utf-8 -*-
"""Goals above the skill level of the occupation held. Describes, decides nothing.

python upward_look.py <folder with choose.json, PLAN_FROZEN and test/> <folder of the arrays> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from goal_tables import SOURCES, Draws, load

LEVEL = {"1": 4, "2": 4, "3": 3, "4": 2, "5": 2, "6": 2, "7": 2, "8": 2, "9": 1}


def levels(codes):
    """Skill level of ISCO-08 for every candidate, 0 for the armed forces."""
    c = [str(x).lstrip("C") for x in codes]
    return np.array([3 if x.startswith("14") else LEVEL.get(x[0], 0) for x in c])


if __name__ == "__main__":
    out, data, to = (Path(x) for x in sys.argv[1:4])
    ch = json.loads((out / "choose.json").read_text(encoding="utf-8"))["sources"]
    res = {}
    for s in SOURCES:
        d, q = load(out, data, s), ch[s]
        t = np.load(data / f"{s}_test.npz")
        lv = levels(d["codes"])
        a = np.load(out / f"test/{s}_s42.npz")
        held = lv[t["vq"][t["pos"][a["row"]] - 1]]
        goal = lv[d["goal"]]
        up = (goal > held) & (held > 0)
        B, at = Draws(d["unit"]), {n: i for i, n in enumerate(d["names"])}
        hit = lambda n: 100.0 * (d["ranks"][:, at[n]] <= 5).mean(0)
        r = {"upward instances": int(up.sum()), "share": float(100 * up.mean()), "HR@5": {k: float(hit(n)[up].mean()) for k, n in (("CF", "p:COUNT"), ("method", q["method"]), ("network form", q["network"]))}}
        for k, x, y in (("H1", q["method"], "p:COUNT"), ("H2", q["method"], q["method_one_move"])):
            v = hit(x) - hit(y)
            r[k] = {"upward": B.mean(v, up), "all others": B.mean(v, ~up), "upward minus others": B.contrast(v, up, ~up)}
        res[s] = r
        print(s, json.dumps({k: (v if not isinstance(v, dict) or "upward" not in v else {a: f"{b['est']:+.2f} [{b['low']:+.2f}, {b['high']:+.2f}]" for a, b in v.items()}) for k, v in r.items()}))
    to.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")

# -*- coding: utf-8 -*-
"""The counted tables of the training careers read backward, for the placebo of order.

python panel_back.py <folder of the arrays> <source>
Reads <source>_fit.npz, writes <source>_back.npz with Q, on, arrived and open made by the functions of goal_prep.py on every career turned around. Check, the same functions on the careers as they are give the arrays of the study.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import hcf_counts as C  # noqa: E402
from goal_prep import first_held, goes_on, returns_after  # noqa: E402

data, s = Path(sys.argv[1]), sys.argv[2]
z = np.load(data / f"{s}_fit.npz", allow_pickle=False)
q, p, K, groups = z["tq"], z["tp"], int(z["K"]), z["isco"]
m = json.loads((SRC / "rule_settings.json").read_text(encoding="utf-8"))[s]["m"]


def tables(q):
    _, Q, _ = C.Models(C.Counts(q, p, K, groups)).first(m)
    arrived, held, moves = returns_after(q, p, first_held(q, p), K)
    return {"Q": Q.astype(np.float32), "on": goes_on(q, p, K, groups, m).astype(np.float64), "arrived": arrived.astype(np.float32), "open": (moves[:, None] - held).astype(np.float32)}


same = tables(q)
for k, v in same.items():
    assert np.allclose(v, z[k], rtol=1e-6, atol=1e-9), f"{k} differs from the array of the study"
turned = np.concatenate([q[a:b][::-1] for a, b in zip(p[:-1], p[1:])])
assert len(turned) == len(q) and (np.sort(turned) == np.sort(q)).all()
back = tables(turned)
assert back["arrived"].sum() > 0 and not np.allclose(back["arrived"], same["arrived"])
np.savez_compressed(data / f"{s}_back.npz", **back)
print(s, "moves forward", int(same["open"].max()), "arrivals forward", int(same["arrived"].sum()), "backward", int(back["arrived"].sum()))

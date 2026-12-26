# -*- coding: utf-8 -*-
"""Estimates that were added after the test. No test, no decision.

python after_test.py <folder with choose.json, PLAN_FROZEN and test/> <folder of the arrays> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from goal_tables import SOURCES, Draws, load  # noqa: E402

if __name__ == "__main__":
    out, data, to = (Path(x) for x in sys.argv[1:4])
    ch, res = json.loads((out / "choose.json").read_text(encoding="utf-8"))["sources"], {}
    for s in SOURCES:
        d, q = load(out, data, s), ch[s]
        t = np.load(data / f"{s}_test.npz")
        row = np.load(out / f"test/{s}_s42.npz")["row"]
        at, B = {n: i for i, n in enumerate(d["names"])}, Draws(d["unit"])
        rank = lambda n: d["ranks"][:, at[n]]
        m = {"HR@5": lambda n: 100.0 * (rank(n) <= 5).mean(0), "HR@1": lambda n: 100.0 * (rank(n) <= 1).mean(0), "NDCG@5": lambda n: 100.0 * np.where(rank(n) <= 5, 1.0 / np.log2(rank(n) + 1.0), 0.0).mean(0)}
        r = {}
        for lab, a, b in (("model minus CF branch of the network form", q["method"], "p:CF"), ("product minus CF branch of the network form", q["product"], "p:CF"), ("model minus the same with one move", q["method"], q["method_one_move"])):
            r[lab] = {k: B.mean(f(a) - f(b)) for k, f in m.items()}
        r["model minus simpler counts, HR@5"] = {lab: B.mean(m["HR@5"](q["method"]) - m["HR@5"](q[k])) for lab, k in (("G9", "product_count"), ("two moves", "product_two"), ("three moves", "product_three"), ("best path", "product_path"), ("v", "product_plain"))}
        # was the step taken an occupation held before
        pos, person, q0, p0 = t["pos"], t["person"], t["vq"], t["vp"]
        back = np.array([q0[pos[i]] in q0[p0[person[i]]: pos[i] - 1] for i in range(len(pos))])[row]
        assert not (q0[pos] == q0[pos - 1]).any()
        h = {k: m["HR@5"](n) for k, n in (("CF branch", "p:COUNT"), ("model", q["method"]), ("one move", q["method_one_move"]), ("network form", q["network"]), ("CF branch of the network form", "p:CF"))}
        r["steps back"] = {"share of instances": float(100 * back.mean())}
        for lab, w in (("back", back), ("new", ~back)):
            r["steps back"][lab] = {"HR@5": {k: float(v[w].mean()) for k, v in h.items()}, "H1": B.mean(h["model"] - h["CF branch"], w), "H2": B.mean(h["model"] - h["one move"], w), "network form minus model": B.mean(h["network form"] - h["model"], w)}
        res[s] = r
        say = lambda x: f"{x['est']:+.2f} [{x['low']:+.2f}, {x['high']:+.2f}]" if isinstance(x, dict) and "est" in x else ({k: say(v) for k, v in x.items()} if isinstance(x, dict) else round(x, 2))
        print(s, json.dumps(say(r), indent=1), flush=True)
    to.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")

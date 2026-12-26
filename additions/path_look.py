# -*- coding: utf-8 -*-
"""Estimates that were added after the test. The sum over all ways without observed arrivals against the best single path, and the plain products with the recursion against the model. No test, no decision.

python path_look.py <folder with choose.json and test/> <folder of the arrays> <out.json>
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
        at, B = {n: i for i, n in enumerate(d["names"])}, Draws(d["unit"])
        hit = lambda k: 100.0 * (d["ranks"][:, at[q[k] if k in q else k]] <= 5).mean(0)
        r = {"names": {k: q[k] for k in ("product_plain", "product_path", "product", "product_three", "product_two", "method", "product_one_move")}}
        for lab, a, b in (("v minus best path, products", "product_plain", "product_path"), ("z minus best path, products", "product", "product_path"), ("z minus v, products", "product", "product_plain"), ("v minus lookahead, products", "product_plain", "product_one_move"), ("best path minus lookahead, products", "product_path", "product_one_move"),
                          ("product with v minus model", "product_plain", "method"), ("product with three moves minus model", "product_three", "method"), ("product with two moves minus model", "product_two", "method"), ("product with z minus model", "product", "method")):
            r[lab] = B.mean(hit(a) - hit(b))
        res[s] = r
        print(s, {k: [round(v[x], 2) for x in ("est", "low", "high")] for k, v in r.items() if k != "names"}, flush=True)
    to.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")

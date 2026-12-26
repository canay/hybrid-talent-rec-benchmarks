# -*- coding: utf-8 -*-
"""Totals that a reader needs to follow the data rules. Records left out of JobHop v2 and Karrierewege by the rules of hcf_data.py, and the returns behind the worked example.

python exclusions.py <out.json>
Prints and writes totals only.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import hcf_counts as C  # noqa: E402
from goal_prep import GOAL  # noqa: E402
from hcf_data import DATA, SPLITS, quarter  # noqa: E402

res = {}
for sp in SPLITS:
    d = pd.read_parquet(DATA / f"jobhop_v2/JobHop_v2_{sp}.parquet", columns=["resume_id", "matched_code", "start_date", "end_date"])
    u = {v: quarter(v) for v in pd.unique(pd.concat([d["start_date"], d["end_date"]]))}
    a, b = d["start_date"].map(u).astype(int), d["end_date"].map(u).astype(int)
    s = a.where(a >= 0, b)
    bad = d["resume_id"].isin(d.loc[s < 0, "resume_id"].unique())
    k = d[~bad]
    known = k[k["matched_code"] != "unknown"]
    n = known.groupby("resume_id")["matched_code"].size()
    r = res.setdefault("jobhop", {})
    r[sp] = {"resumes": int(d["resume_id"].nunique()), "entries": len(d), "resumes with an undated entry": int(d.loc[bad, "resume_id"].nunique()), "entries without a code in the others": int((k["matched_code"] == "unknown").sum()), "entries in the others": len(k), "resumes with fewer than two entries left": int(k["resume_id"].nunique() - (n >= 2).sum()), "careers used": int((n >= 2).sum())}
    name = "validation" if sp == "val" else sp
    e = pd.concat([pd.read_parquet(f, columns=["_id"]) for f in sorted((DATA / "karrierewege/raw").glob(f"{name}_*.parquet"))])
    m = e.groupby("_id").size()
    res.setdefault("karrierewege", {})[sp] = {"resumes": len(m), "careers used": int((m >= 2).sum())}
assert [res["jobhop"][x]["careers used"] for x in SPLITS] == [232780, 29093, 29221] and [res["karrierewege"][x]["careers used"] for x in SPLITS] == [455129, 56909, 56850], res
for s in res:
    res[s]["all"] = {k: sum(res[s][x][k] for x in SPLITS) for k in res[s]["train"]}
f = np.load(GOAL / "jobhop_fit.npz")
i = [str(x) for x in f["labels"]].index("commercial sales representative")
c = C.Counts(f["tq"], f["tp"], int(f["K"]), f["isco"])
res["returns"] = {"occupation": "commercial sales representative", "moves out of it that could have been returns": int(c.v[i]), "returns among them": int(c.u[i]), "smoothed rate": float(f["back"][i])}
Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
print(json.dumps({"jobhop": res["jobhop"]["all"], "karrierewege": res["karrierewege"]["all"], "returns": res["returns"]}, indent=1))

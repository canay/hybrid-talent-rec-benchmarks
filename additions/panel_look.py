# -*- coding: utf-8 -*-
"""Estimates that were added after the test, with intervals over the test careers. No test, no decision.

python panel_look.py <folder with choose.json and test/> <arrays> <folder with the files of panel_gpu.py> <folder with the files of panel_train.py> <out.json> [source ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "src")]
from goal_tables import SOURCES, Draws, load  # noqa: E402
from hcf_neural import read_unit  # noqa: E402
from upward_look import levels  # noqa: E402

M = {"HR@5": lambda r: 100.0 * (r <= 5), "HR@1": lambda r: 100.0 * (r <= 1), "NDCG@5": lambda r: 100.0 * np.where(r <= 5, 1.0 / np.log2(r + 1.0), 0.0)}


def lists(d, B, z, r):
    """The lists of panel_gpu.py."""
    names = [str(n) for n in z["names"]]
    rk = {n: z["ranks"][i].astype(np.int64) for i, n in enumerate(names)}
    hit = {n: M["HR@5"](v) for n, v in rk.items()}
    r["lists"] = {n: {k: float(f(rk[n]).mean()) for k, f in M.items()} | {"minus the model, HR@5": B.mean(hit[n] - hit["model"]), "minus the CF branch, HR@5": B.mean(hit[n] - hit["CF branch"]), "minus the product, HR@5": B.mean(hit[n] - hit["product"])} for n in names}
    five = [str(n) for n in z["five_of"]]
    r["support of the five steps"], r["skills covered"] = {}, {}
    for i, n in enumerate(five):
        same, held, arr, mov, own = z["support"][i]
        some = (same >= 1) | (held > 0)
        r["support of the five steps"][n] = {
            "a move in training or a return": B.mean(100.0 * some.mean(1)), "at least one arrival after the step": B.mean(100.0 * (arr >= 1).mean(1)), "at least five arrivals": B.mean(100.0 * (arr >= 5).mean(1)), "both, a move or return and an arrival": B.mean(100.0 * (some & (arr >= 1)).mean(1)),
            "first step, a move or return": float(100 * some[:, 0].mean()), "first step, an arrival": float(100 * (arr[:, 0] >= 1).mean()), "moves into the step, median": float(np.median(mov)), "moves into the step, tenth": float(np.quantile(mov, 0.1)),
            "weight of the own counts, median": float(np.median(own)), "weight of the own counts, mean": float(own.mean()), "weight of the own counts, quartiles": [float(v) for v in np.quantile(own, [0.25, 0.75])]}
        c = 100.0 * z["cover"][i]
        ok = ~np.isnan(c[1])
        r["skills covered"][n] = {"of the goal": B.mean(c[0].astype(float)), "missing before the step": B.mean(np.where(ok, c[1], 0.0).astype(float), ok), "instances with a missing skill": float(100 * ok.mean())}


def forecast(d, z, r):
    """The balance of both chances, for steps taken and later arrivals."""
    u = np.unique(d["person_unit"][z["fc_person"]], return_inverse=True)[1]
    D = Draws(u, 11)
    n = [str(x) for x in z["fc_names"]]
    r["forecast by evidence"] = {"arrivals in pairs without a training arrival, percent": float(100 * z["fc_observed"][0] / z["fc_observed"].sum())}
    for g, lab in enumerate(("no arrival in training", "at least one arrival in training")):
        x = {k: z["fc"][i, g].astype(float) for i, k in enumerate(n)}
        r["forecast by evidence"][lab] = {"log score": {k: float(v.mean()) for k, v in x.items()}, "z minus G9": D.mean(x["cs"] - x["mc"]), "z minus the scaled look": D.mean(x["cs"] - x["one"]), "observed over expected": {k: float(z["fc_observed"][g] / z["fc_expected"][i, g]) for i, k in enumerate(n)}}


def balance(d, z, r):
    """The forecast by the evidence behind a pair."""
    u = np.unique(d["person_unit"][z["person"]], return_inverse=True)[1]
    D, names, out = Draws(u, 7), [str(n) for n in z["names"]], {}
    g = lambda v: np.bincount(u, v, D.n)
    one = np.bincount(u, minlength=D.n).astype(float)
    for t, lab in enumerate(("all goals", "seldom", "sometimes", "often")):
        F0, R0 = g(z["follow"][:, 0, t]), g(z["arrive"][:, 0, t])
        out[lab] = {"reached at all": float(100 * z["base"][:, t].sum() / (len(u) if t == 0 else 1)), "lists": {}}
        for j, n in enumerate(names):
            F, R = g(z["follow"][:, j, t]), g(z["arrive"][:, j, t])
            e = {"listed": float(100 * F.sum() / len(u)), "reached": float(100 * R.sum() / F.sum()), "listed and reached": float(100 * R.sum() / len(u))}
            if j:
                e["reached minus no goal"] = D.say(*D.ratios((100, R, F), (-100, R0, F0)))
                e["ratio to no goal"] = float((R.sum() / F.sum()) / (R0.sum() / F0.sum()))
                e["listed and reached minus no goal"] = D.say(*D.ratios((100, R, one), (-100, R0, one)))
            out[lab]["lists"][n] = e
    out["only on one list"] = {}
    for j, (a, b) in enumerate(z["pairs"]):
        F, R = [g(z["only_follow"][:, j, x]) for x in (0, 1)], [g(z["only_arrive"][:, j, x]) for x in (0, 1)]
        out["only on one list"][f"{a} | {b}"] = {"first": float(100 * R[0].sum() / F[0].sum()), "second": float(100 * R[1].sum() / F[1].sum()), "first minus second": D.say(*D.ratios((100, R[0], F[0]), (-100, R[1], F[1]))), "listed": [float(100 * F[x].sum() / len(u)) for x in (0, 1)]}
    r["balance"] = out


def small(d, B, q, out, data, s, r):
    """Parts of the test careers, direct moves and unequal weights."""
    t = np.load(data / f"{s}_test.npz")
    f = np.load(data / f"{s}_fit.npz")
    direct, later = t["nv"][t["pos"]], (t["goals"] >= 0).sum(1)
    m = np.unique(t["unit"][t["person"]], return_inverse=True)[1]
    D = Draws(m, 13)
    r["direct moves"] = {"share of first arrivals that are the move itself": D.say(*D.ratios((100, np.bincount(m, direct, D.n), np.bincount(m, direct + later, D.n)))), "moves into an occupation new to the person": float(100 * direct.mean())}
    lv = levels(d["codes"])
    row = np.load(out / f"test/{s}_s42.npz")["row"]
    held, goal = lv[t["vq"][t["pos"][row] - 1]], lv[d["goal"]]
    at = {n: i for i, n in enumerate(d["names"])}
    hit = {k: 100.0 * (d["ranks"][:, at[n]] <= 5).mean(0) for k, n in (("CF", "p:COUNT"), ("model", q["method"]), ("one", q["method_one_move"]))}
    h1, h2 = hit["model"] - hit["CF"], hit["model"] - hit["one"]
    known = (held > 0) & (goal > 0)
    r["level of the goal"] = {}
    for lab, w in (("above", known & (goal > held)), ("at", known & (goal == held)), ("below", known & (goal < held)), ("armed forces", ~known)):
        r["level of the goal"][lab] = {"share": float(100 * w.mean()), "instances": int(w.sum())} | ({"H1": B.mean(h1, w), "H2": B.mean(h2, w)} if lab != "armed forces" else {})
    n = np.diff(t["vp"])
    kinds = np.array([len(set(t["vq"][a:b].tolist())) for a, b in zip(t["vp"][:-1], t["vp"][1:])])
    reach = ((n >= 5) & (kinds >= 4))
    w = reach[t["person"][row]]
    clean = t["vkeep"]
    r["within reach of the twin rule"] = {"share of the clean test careers": float(100 * reach[clean].mean()), "share of the instances": float(100 * w.mean()), "inside": {"H1": B.mean(h1, w), "H2": B.mean(h2, w)}, "outside": {"H1": B.mean(h1, ~w), "H2": B.mean(h2, ~w)},
                                          "clean test careers with an instance": float(100 * len(np.unique(t["person"][row])) / clean.sum())}
    return f, t, lv


def train(folder, s, d, B, q, r):
    """Other parts of the training careers and wider grids."""
    at = {n: i for i, n in enumerate(d["names"])}
    v = {k: json.loads((folder / f"part_{s}_{k}.json").read_text(encoding="utf-8"))["HR@5"] for k in range(-1, 10)}
    r["training careers left out"] = {"the ten values": {}}
    for lab, a, b in (("H1", "model", "CF branch"), ("H2", "model", "one move ahead")):
        x = np.array([v[k][a] - v[k][b] for k in range(10)])
        full = v[-1][a] - v[-1][b]
        jack = float(np.sqrt(0.9 * ((x - x.mean()) ** 2).sum()))
        boot = B.mean(100.0 * (d["ranks"][:, at[q["method"]]] <= 5).mean(0) - 100.0 * (d["ranks"][:, at["p:COUNT" if lab == "H1" else q["method_one_move"]]] <= 5).mean(0))
        both = float(np.hypot(jack, boot["se"]))
        r["training careers left out"][lab] = {"whole file": full, "smallest": float(x.min()), "largest": float(x.max()), "jackknife error": jack, "bootstrap error": boot["se"], "interval with both": [boot["est"] - 1.96 * both, boot["est"] + 1.96 * both]}
        r["training careers left out"]["the ten values"][lab] = x.tolist()
    j = folder / f"grid_{s}.json"
    if j.exists():
        g = json.loads(j.read_text(encoding="utf-8"))
        z = np.load(folder / f"grid_{s}.npz")
        rk = {str(n): 100.0 * (z["ranks"][i] <= 5) for i, n in enumerate(z["names"])}
        old = lambda n: 100.0 * (d["ranks"][:, at[n]] <= 5).mean(0)
        r["wider grids"] = {k: g[k] for k in ("locked", "wider", "test HR@5")} | {"CF branch minus the locked one": B.mean(rk["CF branch"] - old("p:COUNT")), "model minus the locked one": B.mean(rk["model"] - old(q["method"])), "H1": B.mean(rk["model"] - rk["CF branch"]), "H2": B.mean(rk["model"] - rk["one move ahead"]), "best network minus the model": B.mean(old(q["best_network"]) - rk["model"])}


if __name__ == "__main__":
    out, data, gpu, tr, to = (Path(x) for x in sys.argv[1:6])
    ch = json.loads((out / "choose.json").read_text(encoding="utf-8"))["sources"]
    res = json.loads(to.read_text(encoding="utf-8")) if to.exists() else {}
    chosen = json.loads((gpu / "chosen.json").read_text(encoding="utf-8"))
    for s in sys.argv[6:] or SOURCES:
        d, q, r = load(out, data, s), ch[s], {"names": chosen["sources"][s], "weight of the missing skills": chosen["weight of the missing skills"], "rule met": chosen["rule met"]}
        B = Draws(d["unit"])
        z = np.load(gpu / f"{s}_lists.npz")
        a = np.load(out / f"test/{s}_s42.npz")
        assert (z["row"] == a["row"]).all() and (np.minimum(z["dist"], 100) == np.minimum(a["dist"], 100)).all()
        old = lambda n: d["ranks"][0, d["names"].index(n)]
        for k, n in (("CF branch", "p:COUNT"), ("product", q["product"]), ("model", q["method"]), ("product, G9", q["product_count"])):
            same = float((z["ranks"][[str(x) for x in z["names"]].index(k)] == old(n)).mean())
            assert same > 0.9995, (s, k, same)
        lists(d, B, z, r)
        forecast(d, z, r)
        small(d, B, q, out, data, s, r)
        if (gpu / f"{s}_balance.npz").exists():
            b = np.load(gpu / f"{s}_balance.npz")
            meta, e = read_unit(out / f"extra/{s}.npz")
            assert (b["step"] == e["step"]).all() and np.abs(b["follow"][:, :5, 0] - e["follow"]).max() < 1e-4 and np.abs(b["arrive"][:, :5, 0] - e["arrive"]).max() < 1e-4, "the locked second look does not come out again"
            balance(d, b, r)
        if (tr / f"part_{s}_9.json").exists():
            train(tr, s, d, B, q, r)
        res[s] = r
        to.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        print(s, "written")

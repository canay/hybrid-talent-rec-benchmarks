# -*- coding: utf-8 -*-
"""Tables and decisions from the rank files of the test units. S1 to S9 are the planned comparisons C1 to C9 of the paper.

python goal_tables.py <folder with choose.json, PLAN_FROZEN and test/> <folder of the arrays> <output folder>
Reads   PLAN_FROZEN, choose.json, status/, test/<source>_s<seed>.npz, extra/<source>.npz, <source>_fit.npz, <source>_test.npz. Stops when a file is not the one that the frozen plan made
Writes  tables.json (every number), tables.md (the same to read)
A hit is the mean over the five seeds. Intervals are percentile intervals of 5,000 draws over linked test persons.
p values are doubled one-sided ones against the margin of the hypothesis, so p below 0.05 says the same as the 95 percent interval.
"""
import csv
import json
import sys
from datetime import datetime
from math import erfc, sqrt
from pathlib import Path

import numpy as np

from goal_mark import finished_units, sha
from hcf_neural import read_unit

SOURCES, SEEDS, DRAWS = ("jobhop", "karrierewege"), (42, 43, 44, 45, 46), 5000
ROOT = Path(__file__).resolve().parents[1] / "earlier_form"


def load(out, data, s):
    """Rank arrays of all seeds in one order, and what describes an instance."""
    z = {x: read_unit(out / f"test/{s}_s{x}.npz") for x in SEEDS}
    a = z[42][1]
    names = [str(n) for n in a["names"]]
    for x in SEEDS:
        assert (z[x][1]["row"] == a["row"]).all() and (z[x][1]["dist"] == a["dist"]).all() and [str(n) for n in z[x][1]["names"]] == names
    t = np.load(data / f"{s}_test.npz")
    f = np.load(data / f"{s}_fit.npz")
    person = t["person"][a["row"]]
    goal = t["goals"][a["row"], a["dist"] - 1]
    held = t["vq"][t["pos"][a["row"]] - 1]
    N = f["later"]
    q = (N + 20 * (N.sum(0) / N.sum())[None]) / (N.sum(1, keepdims=True) + 20)
    r, c = np.nonzero(f["goals"] >= 0)
    cut = np.quantile(q[f["vq"][f["pos"][r] - 1], f["goals"][r, c]], [1 / 3, 2 / 3])  # cut points from the validation persons
    d = {"names": names, "ranks": np.stack([z[x][1]["ranks"] for x in SEEDS]), "unit": np.unique(t["unit"][person], return_inverse=True)[1], "person": np.unique(person, return_inverse=True)[1], "old": t["old"][person],
         "dist": np.minimum(a["dist"], 5).astype(int), "third": np.digitize(q[held, goal], cut), "goal": goal, "cut": cut.tolist(), "ties": a["ties"], "person_unit": t["unit"],
         "ll_names": [str(n) for n in a["loglik_names"]], "ll": np.stack([z[x][1]["loglik"] for x in SEEDS]), "sk_names": [str(n) for n in a["skill_names"]], "sk": np.stack([z[x][1]["skills"] for x in SEEDS]),
         "sk1": np.stack([z[x][1]["skills_step"] for x in SEEDS]), "drawn": z[42][0]["drawn_from_all"],
         "labels": f["labels"], "codes": f["codes"]}
    for k in ("placebo", "near"):
        d[f"{k}_names"], d[k] = [str(n) for n in a[f"{k}_names"]], np.stack([z[x][1][f"{k}_ranks"] for x in SEEDS])
    return d


def pvalue(est, se, side, margin):
    """Doubled one-sided p. more, the value lies above the margin. less, below it. within, inside plus and minus margin. two, not zero."""
    up = lambda x: 0.5 * erfc(x / sqrt(2))  # chance of a normal value above x
    if se <= 0:
        x = {"two": est != 0, "more": est > margin, "less": est < margin, "within": abs(est) < margin}[side]
        return 0.0 if x else 1.0
    one = {"two": up(abs(est) / se), "more": up((est - margin) / se), "less": up((margin - est) / se), "within": max(up((est + margin) / se), up((margin - est) / se))}[side]
    return float(min(1.0, 2 * one))


class Draws:
    """Bootstrap over linked persons. The same draws serve every quantity of a source."""

    def __init__(self, unit, seed=20261225):
        self.unit, self.n = unit, int(unit.max()) + 1
        rng = np.random.default_rng(seed)
        self.w = [np.bincount(rng.integers(0, self.n, self.n), minlength=self.n).astype(np.float32) for _ in range(DRAWS)]

    def ratios(self, *parts):
        """Estimate and draws of a sum of ratios. A part is (sign, sum of each linked group, weight of each linked group)."""
        est = sum(s * a.sum() / c.sum() for s, a, c in parts)
        return float(est), np.array([sum(s * (w @ a) / (w @ c) for s, a, c in parts) for w in self.w])

    def group(self, v, m=None, unit=None):
        """Sum of v and number of cases in m for every linked group."""
        u = self.unit if unit is None else unit
        m = np.ones(len(v), bool) if m is None else m
        return np.bincount(u, np.where(m, v, 0.0), self.n), np.bincount(u, m.astype(float), self.n)

    @staticmethod
    def say(est, d, side="two", margin=0.0):
        se = float(d.std())
        r = {"est": est, "low": float(np.quantile(d, 0.025)), "high": float(np.quantile(d, 0.975)), "se": se, "p": pvalue(est, se, side, margin), "side": side, "margin": margin}
        r["holds"] = {"two": r["low"] > 0 or r["high"] < 0, "more": r["low"] > margin, "less": r["high"] < margin, "within": r["low"] > -margin and r["high"] < margin}[side]
        return r

    def mean(self, v, m=None, side="two", margin=0.0):
        """Mean of v over the cases in m."""
        return self.say(*self.ratios((1, *self.group(v, m))), side, margin)

    def contrast(self, v, m1, m2):
        """Mean of v in m1 minus its mean in m2."""
        return self.say(*self.ratios((1, *self.group(v, m1)), (-1, *self.group(v, m2))))

    def persons(self, v, person):
        """Mean over persons of the mean of each person."""
        n = np.bincount(person)
        u = np.empty(len(n), int)
        u[person] = self.unit
        return self.say(*self.ratios((1, *self.group(np.bincount(person, v) / n, None, u))))


def holm(rows):
    """Adjusted p values in the order of the rows."""
    p = np.array([r["p"] for r in rows])
    o = np.argsort(p, kind="stable")
    out, top = np.empty(len(p)), 0.0
    for i, k in enumerate(o):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out.tolist()


def ict(s, d):
    """Occupations of the earlier form as numbers of the candidate list."""
    f = ROOT / f"data/prepared/{s}_ict_benchmark_v1/items.csv"
    with open(f, encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    if s == "jobhop":
        want = {r["matched_code"].strip() for r in rows}
        return np.flatnonzero([str(c) in want for c in d["codes"]])
    want = {r["label"].strip().lower() for r in rows}
    return np.flatnonzero([str(c).strip().lower() in want for c in d["labels"]])


def forecast(m, a, d):
    """S1 and the calibration of the forecasts."""
    names = [str(n) for n in a["fc_names"]]
    u = np.unique(d["person_unit"][a["fc_person"]], return_inverse=True)[1]
    D = Draws(u, 11)
    x = {n: a["fc_score"][i].astype(float) for i, n in enumerate(names)}
    S = {"S1a forecast, z minus frequency": D.mean(x["cs"] - x["usual"], side="more"), "S1b forecast, z minus scaled look one move ahead": D.mean(x["cs"] - x["one"], side="more"), "S1c forecast, z minus counting without a process": D.mean(x["cs"] - x["mc"], side="more")}
    more = {"forecast, z minus v without the correction": D.mean(x["cs"] - x["cu"])}
    r = {"moves": len(u), "arrivals for each move": float(a["fc_seen"].mean()), "log score": {n: float(v.mean()) for n, v in x.items()}, "calibration": {}}
    for i, n in enumerate(names):
        c = a["fc_bins"][i]
        cum = np.cumsum(c[1])
        tenth = np.minimum((cum / cum[-1] * 10 - 1e-9).astype(int), 9)
        ex, ob = np.bincount(tenth, c[1], 10), np.bincount(tenth, c[2], 10)
        ratio = np.divide(ob, ex, out=np.full(10, np.nan), where=ex > 0)
        total = float(c[1].sum() / c[2].sum())
        r["calibration"][n] = {"expected over observed": total, "observed over expected by tenth": [float(v) for v in ratio], "calibrated": bool(abs(total - 1) <= 0.1 and np.nanmin(ratio) >= 0.75 and np.nanmax(ratio) <= 1.33)}
    return S, more, r


def tables(out, data, s, q):
    d = load(out, data, s)
    at = {n: i for i, n in enumerate(d["names"])}
    B = Draws(d["unit"])
    rank = lambda n: d["ranks"][:, at[n]]
    hit = lambda n, k=5: 100.0 * (rank(n) <= k).mean(0)
    gain = lambda n: 100.0 * np.where(rank(n) <= 5, 1.0 / np.log2(rank(n) + 1.0), 0.0).mean(0)
    size = np.bincount(d["person"]).astype(float)
    top = np.sort(size)[::-1]
    r = {"instances": len(d["dist"]), "persons": len(size), "linked": B.n, "by_distance": np.bincount(d["dist"], minlength=6)[1:].tolist(), "cut": d["cut"], "top tenth of persons holds": float(100 * top[: int(np.ceil(len(top) / 10))].sum() / top.sum()),
         "persons of the submitted version": int(len(np.unique(d["person"][d["old"]]))), "placebo goals drawn from all careers": d["drawn"], "lists": {}, "tests": {}}
    for n in d["names"]:
        h = hit(n)
        e = {"HR@5": B.mean(h), "NDCG@5": float(gain(n).mean()), "HR@10": float(hit(n, 10).mean()), "HR@1": float(hit(n, 1).mean()), "HR@5 person mean": float((np.bincount(d["person"], h) / size).mean()),
             "seeds": (100.0 * (rank(n) <= 5).mean(1)).tolist(), "by_distance": [float(h[d["dist"] == k].mean()) for k in range(1, 6)], "by_usual": [float(h[d["third"] == k].mean()) for k in range(3)]}
        if n in d["ll_names"]:
            e["loglik"] = float(d["ll"][:, d["ll_names"].index(n)].mean())
        if n in d["sk_names"]:
            e["skills"] = float(100 * d["sk"][:, d["sk_names"].index(n)].mean())
            e["skills of one step"] = float(100 * d["sk1"][:, d["sk_names"].index(n)].mean())
        r["lists"][n] = e
    best, same = d["ties"][0].astype(int), d["ties"][1].astype(int)
    r["ties of the counted CF branch"] = {"share": float(100 * (same > 0).mean()), "HR@5 every tie lost": float(100 * (best + same <= 5).mean()), "HR@5 every tie won": float(100 * (best <= 5).mean())}
    diff = lambda a, b, m=None, side="two", margin=0.0: B.mean(hit(a) - hit(b), m, side, margin)

    def full(a, b, side="more"):
        """A primary difference with everything that is printed beside it."""
        v = hit(a) - hit(b)
        return B.mean(v, None, side) | {"distance": [B.mean(v, d["dist"] == k) for k in range(1, 6)], "usual": [B.mean(v, d["third"] == k) for k in range(3)], "over persons": B.persons(v, d["person"]),
                                        "distance three and more minus one": B.contrast(v, d["dist"] >= 3, d["dist"] == 1), "without persons of the submitted version": B.mean(v, ~d["old"])}

    T = r["tests"]
    T["H1 method minus CF"] = full(q["method"], "p:COUNT")
    T["H2 method minus the same with one move"] = full(q["method"], q["method_one_move"])
    T["H2 beside it, products"] = full(q["product"], q["product_one_move"])
    sk = lambda a: 100 * d["sk"][:, d["sk_names"].index(a)].mean(0)
    foreign = {k: {n: 100.0 * (d[k][:, i] <= 5).mean(0) for i, n in enumerate(d[f"{k}_names"])} for k in ("placebo", "near")}
    S, extra = {}, out / f"extra/{s}.npz"
    m, a = read_unit(extra)
    fs, fm, r["forecast"] = forecast(m, a, d)
    S.update(fs)
    S.update({
        "S2 z minus counting without a process": diff(q["product"], q["product_count"]),
        "S3 z minus best counted path": diff(q["product"], q["product_path"], side="more"),
        "S4 method minus product": diff(q["method"], q["product"], side="more", margin=-0.5),
        "S5a skills covered, TOPSIS minus weighted sum": B.mean(sk(q["method"]) - sk(q["sum"])),
        "S5b hits, TOPSIS minus weighted sum": diff(q["method"], q["sum"]),
        "S6a goals of the same tenth minus CF": B.mean(foreign["placebo"][q["method"]] - foreign["placebo"]["p:COUNT"], side="less"),
        "S6b goals of the same occupation left minus CF": B.mean(foreign["near"][q["method"]] - foreign["near"]["p:COUNT"], side="less"),
        "S6c method minus best list without a goal": diff(q["method"], q["goal_free"], side="more"),
        "S7 network form minus network look one move ahead": diff(q["network"], q["network_one_move"], side="within", margin=0.3),
        "S8a network form minus best of G5 and G6": diff(q["network"], q["goal_net"], side="more"),
        "S8b network form minus best path of the network": diff(q["network"], q["network_beam"], side="more"),
        "S9a method minus submitted model": diff(q["method"], "p:SUB", side="more"),
    })
    for b in q["other_branches"]:
        k = b.split(":")[1]
        S[f"S9b z on {k} minus {k}"] = diff(b, f"p:{k}", side="more")
    for k, v in zip(S, holm(list(S.values()))):
        S[k]["holm"] = v
    S["S7 network form minus network look one move ahead"]["distance"] = [diff(q["network"], q["network_one_move"], d["dist"] == k) for k in range(1, 6)]
    T.update(S)
    E = r["estimates"] = dict(fm)
    for k, a_, b_ in (("price, method minus best list with a network", q["method"], q["best_network"]), ("price, product minus best list with a network", q["product"], q["best_network"]), ("z minus two moves ahead", q["product"], q["product_two"]),
                      ("z minus three moves ahead", q["product"], q["product_three"]), ("z minus v without the correction", q["product"], q["product_plain"]), ("counted CF branch minus T7", "p:COUNT", "p:RULE"), ("network form minus mixture", q["network"], "p:CF"),
                      ("network form with TOPSIS minus the same with one move", q["network_method"], q["network_method_one_move"]), ("method minus TOPSIS without skills", q["method"], q["method_no_skills"]), ("product minus CF", q["product"], "p:COUNT"),
                      ("z minus network look one move ahead, counted branch", q["product"], q["product_network_look"]), ("counted value on the mixture minus counted one move", q["network_counted"], q["network_counted_one_move"])):
        E[k] = diff(a_, b_)
    E["skills covered, method minus product"] = B.mean(sk(q["method"]) - sk(q["product"]))
    one = lambda a: 100 * d["sk1"][:, d["sk_names"].index(a)].mean(0)
    E["mean skill share of one step, method minus product"] = B.mean(one(q["method"]) - one(q["product"]))
    E["mean skill share of one step, TOPSIS minus weighted sum"] = B.mean(one(q["method"]) - one(q["sum"]))
    E["log probability, z minus one move"] = B.mean((d["ll"][:, d["ll_names"].index(q["product"])] - d["ll"][:, d["ll_names"].index(q["product_one_move"])]).mean(0))
    g = np.isin(d["goal"], ict(s, d))
    r["ict"] = {"occupations": len(ict(s, d)), "instances": int(g.sum()), **{k: float(hit(n)[g].mean()) for k, n in (("method", q["method"]), ("CF", "p:COUNT"), ("submitted", "p:SUB"), ("network form", q["network"]))}, "method minus submitted": diff(q["method"], "p:SUB", g)}
    h1, h2 = T["H1 method minus CF"], T["H2 method minus the same with one move"]
    r["decisions"] = {"H1": bool(h1["holds"] and h1["est"] >= 0.5), "H2": bool(h2["holds"]), **{k: bool(v["holds"] and v["holm"] < 0.05) for k, v in S.items()}}
    # the look forward
    u = np.unique(d["person_unit"][a["person"]], return_inverse=True)[1]
    D, look = Draws(u, 7), {}
    F0, R0 = np.bincount(u, a["follow"][:, 0], D.n), np.bincount(u, a["arrive"][:, 0], D.n)
    for j, n in enumerate(m["names"]):
        F, R = np.bincount(u, a["follow"][:, j], D.n), np.bincount(u, a["arrive"][:, j], D.n)
        e = D.say(*D.ratios((100, R, F), (-100, R0, F0))) if j else None
        look[n] = {"follow": float(100 * F.sum() / len(u)), "arrive": float(100 * R.sum() / F.sum()), "joint": float(100 * R.sum() / a["base"].sum()), "arrive minus blind": e}
    r["forward"] = {"steps": m["steps"], "reached": float(100 * a["base"].mean()), "lists": look}
    return r


def show(res, choose):
    f = lambda t: f"{t['est']:+.3f} [{t['low']:+.3f}, {t['high']:+.3f}]"
    L = []
    for s, r in res.items():
        L += [f"## {s}", "", f"{r['instances']} instances, {r['persons']} persons, {r['linked']} linked groups, by distance {r['by_distance']}, the tenth of persons with most instances holds {r['top tenth of persons holds']:.1f} percent, {r['persons of the submitted version']} persons were in the submitted version", "",
              f"Ties of the counted CF branch {json.dumps(r['ties of the counted CF branch'])}. Placebo goals drawn from all careers for want of a free one {json.dumps(r['placebo goals drawn from all careers'])}", "",
              "STEP runs with the public text encoder and without its adapted encoder. Skills, share of the goal's essential skills that the five steps cover together, and the mean share of one step", "",
              "| list | HR@5 | NDCG@5 | HR@10 | HR@1 | person mean | log prob | skills | one step | seeds |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, e in r["lists"].items():
            L.append(f"| `{n}` | {e['HR@5']['est']:.2f} [{e['HR@5']['low']:.2f}, {e['HR@5']['high']:.2f}] | {e['NDCG@5']:.2f} | {e['HR@10']:.2f} | {e['HR@1']:.2f} | {e['HR@5 person mean']:.2f} | {e.get('loglik', float('nan')):.3f} | {e.get('skills', float('nan')):.2f} | {e.get('skills of one step', float('nan')):.2f} | {min(e['seeds']):.2f} to {max(e['seeds']):.2f} |")
        L += ["", "| hypothesis | difference | direction | p | Holm | holds |", "|---|---|---|---|---|---|"]
        for k, t in r["tests"].items():
            L.append(f"| {k} | {f(t)} | {t['side']} {t['margin']:g} | {t['p']:.2g} | {format(t['holm'], '.2g') if 'holm' in t else ''} | {r['decisions'].get(k, t['holds'])} |")
        for k, t in r["tests"].items():
            for x in ("distance", "usual"):
                if x in t:
                    L += ["", f"{k}, by {x}: " + ", ".join(f(v) for v in t[x])]
            for x in ("over persons", "distance three and more minus one", "without persons of the submitted version"):
                if x in t:
                    L += ["", f"{k}, {x}: {f(t[x])}"]
        L += ["", "| estimate without a test | difference |", "|---|---|"] + [f"| {k} | {f(t)} |" for k, t in r["estimates"].items()]
        L += ["", f"Primary H1 {r['decisions']['H1']}, H2 {r['decisions']['H2']}", "", f"Information technology {json.dumps(r['ict'])}", "", f"Forecast after {r['forecast']['moves']} real moves, {r['forecast']['arrivals for each move']:.3f} first arrivals for each", "",
              "| chance | log score | expected over observed | observed over expected by tenth | calibrated |", "|---|---|---|---|---|"]
        for n, c in r["forecast"]["calibration"].items():
            L.append(f"| {n} | {r['forecast']['log score'][n]:.4f} | {c['expected over observed']:.3f} | {' '.join(f'{v:.2f}' for v in c['observed over expected by tenth'])} | {c['calibrated']} |")
        L += ["", f"Looking forward, {r['forward']['steps']} steps, goals reached {r['forward']['reached']:.2f} percent of the weight", ""] + [f"- `{n}` {json.dumps(v)}" for n, v in r["forward"]["lists"].items()] + [""]
    return "\n".join(L)


if __name__ == "__main__":
    out, data, to = (Path(x) for x in sys.argv[1:4])
    z = finished_units(out, out / "PLAN_FROZEN", [f"test/{s}_s{x}" for s in SOURCES for x in SEEDS] + [f"extra/{s}" for s in SOURCES])
    c = json.loads((out / "choose.json").read_text(encoding="utf-8"))
    res = {s: tables(out, data, s, c["sources"][s]) for s in SOURCES}
    both = {h: all(res[s]["decisions"].get(h, False) for s in SOURCES) for h in dict.fromkeys(k for s in SOURCES for k in res[s]["decisions"])}
    to.mkdir(parents=True, exist_ok=True)
    (to / "tables.json").write_text(json.dumps({"sources": res, "both_sources": both, "marker_sha256": sha(out / "PLAN_FROZEN"), "protocol_sha256": z["protocol_sha256"], "choose": {k: c[k] for k in ("skill_weight", "skill_weight_rule_met")}}, indent=1), encoding="utf-8", newline="\n")
    st = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z")
    (to / "tables.md").write_text(f"# Test persons, all numbers\n\n{st[:-2]}:{st[-2:]};goal_tables.py;made by the program\n\nBoth sources {json.dumps(both)}\n\n" + show(res, c), encoding="utf-8", newline="\n")
    print("both sources", both)

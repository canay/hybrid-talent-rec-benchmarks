"""Checks goal_second.py with plain loops on the made-up study.

usage: python check_second.py <folder out> <folder data> <result.json> [--draws 5000] [--seed 7] [--subgroup 1,2,6]
The arguments are the ones that made result.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44, 45, 46)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def avg(v):
    return sum(v) / len(v) if v else float("nan")


def quantile(v, q):
    v = sorted(v)
    h = (len(v) - 1) * q
    a = int(math.floor(h))
    b = min(a + 1, len(v) - 1)
    return v[a] + (h - a) * (v[b] - v[a])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("data")
    ap.add_argument("result")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--subgroup", default="1,2,6")
    a = ap.parse_args()
    out, data = Path(a.out), Path(a.data)
    R = json.loads(Path(a.result).read_text(encoding="utf-8"))
    choose = json.loads((out / "choose.json").read_text(encoding="utf-8"))["sources"]
    checked, bad = 0, []

    def same(source, key, value, tol=1e-6):
        nonlocal checked
        checked += 1
        got = R[source][key]
        if not (abs(got - value) <= tol or (math.isnan(got) and math.isnan(value))):
            bad.append((source, key, got, value))

    rng = np.random.default_rng(a.seed)
    for source in ("jobhop", "karrierewege"):
        q = choose[source]
        fit, test = load(data / f"{source}_fit.npz"), load(data / f"{source}_test.npz")
        files = [load(out / "test" / f"{source}_s{s}.npz") for s in SEEDS]
        names = [str(x) for x in files[0]["names"]]
        row, dist = files[0]["row"].tolist(), files[0]["dist"].tolist()
        n = len(row)
        person = [int(test["person"][r]) for r in row]
        goal = [int(test["goals"][r][d - 1]) for r, d in zip(row, dist)]

        def hits(name):
            j = names.index(name)
            return [avg([100.0 * (int(f["ranks"][j][i]) <= 5) for f in files]) for i in range(n)]

        # how usual the goal is, one pair at a time
        later = fit["later"].astype(float).tolist()
        K = len(later)
        col = [sum(later[i][g] for i in range(K)) for g in range(K)]
        total = sum(col)

        def usual(i, g):
            return (later[i][g] + 20 * col[g] / total) / (sum(later[i]) + 20)

        val = []
        for m in range(len(fit["pos"])):
            for g in fit["goals"][m]:
                if g >= 0:
                    val.append(usual(int(fit["vq"][fit["pos"][m] - 1]), int(g)))
        cuts = [quantile(val, 1 / 3), quantile(val, 2 / 3)]
        third = []
        for i in range(n):
            v = usual(int(test["vq"][test["pos"][row[i]] - 1]), goal[i])
            third.append(sum(v >= c for c in cuts))

        persons = sorted(set(person))
        same(source, "instances", n)
        same(source, "persons", len(persons))
        same(source, "linked", len({int(test["unit"][p]) for p in persons}))
        counts = sorted((person.count(p) for p in persons), reverse=True)
        same(source, "top_tenth", 100 * sum(counts[:math.ceil(len(persons) / 10)]) / n)

        units = sorted({int(test["unit"][p]) for p in persons})
        gi = [units.index(int(test["unit"][p])) for p in person]
        # the weights of the first population, drawn as the program draws them
        weights = []
        for _ in range(a.draws):
            c = [0] * len(units)
            for x in rng.integers(len(units), size=len(units)).tolist():
                c[x] += 1
            weights.append(c)

        def plain_interval(v):
            s, m = [0.0] * len(units), [0] * len(units)
            for x, g in zip(v, gi):
                s[g] += x
                m[g] += 1
            d = [sum(w * x for w, x in zip(c, s)) / sum(w * x for w, x in zip(c, m)) for c in weights]
            sd = math.sqrt(sum((x - avg(d)) ** 2 for x in d) / (len(d) - 1))
            return quantile(d, 0.025), quantile(d, 0.975), sd

        for name in ("p:COUNT", q["method"], q["network"], "p:SUB"):
            h = hits(name)
            k = f"list|{name}|"
            same(source, k + "hr5", avg(h))
            same(source, k + "hr5_person", avg([avg([h[i] for i in range(n) if person[i] == p]) for p in persons]))
            for d in range(1, 6):
                same(source, k + f"d{d}", avg([h[i] for i in range(n) if min(dist[i], 5) == d]))
            for u in range(3):
                same(source, k + f"u{u}", avg([h[i] for i in range(n) if third[i] == u]))

        h1 = [x - y for x, y in zip(hits(q["method"]), hits("p:COUNT"))]
        lo, hi, se = plain_interval(h1)
        same(source, "test|H1|est", avg(h1))
        same(source, "test|H1|low", lo)
        same(source, "test|H1|high", hi)
        same(source, "test|H1|se", se)
        p = min(1.0, math.erfc(avg(h1) / se / math.sqrt(2))) if avg(h1) >= 0 else 1.0
        same(source, "test|H1|p", p)

        sub = [int(x) for x in a.subgroup.split(",")]
        inside = [i for i in range(n) if goal[i] in sub]
        same(source, "ict|instances", len(inside))
        same(source, "ict|method", avg([hits(q["method"])[i] for i in inside]))

        ex = load(out / "extra" / f"{source}.npz")
        fc = [str(x) for x in ex["fc_names"]]
        for j, name in enumerate(fc):
            bins = ex["fc_bins"][j]
            total_e, total_o = float(sum(bins[1])), float(sum(bins[2]))
            e10, o10, run = [0.0] * 10, [0.0] * 10, 0.0
            for b in range(bins.shape[1]):
                run += float(bins[1][b])
                t = 0
                while t < 9 and run / total_e > (t + 1) / 10 + 1e-10:
                    t += 1
                e10[t] += float(bins[1][b])
                o10[t] += float(bins[2][b])
            same(source, f"forecast|{name}|ratio", total_e / total_o)
            for t in range(10):
                same(source, f"forecast|{name}|t{t}", o10[t] / e10[t] if e10[t] > 0 else float("nan"))
        for j in range(ex["follow"].shape[1]):
            f, ar = ex["follow"][:, j].tolist(), ex["arrive"][:, j].tolist()
            same(source, f"forward|{j}|follow", 100 * avg(f))
            same(source, f"forward|{j}|arrive", 100 * sum(ar) / sum(f) if sum(f) else float("nan"))
            if j > 0:
                f0, a0 = ex["follow"][:, 0].tolist(), ex["arrive"][:, 0].tolist()
                same(source, f"forward|{j}|minus_blind", 100 * (sum(ar) / sum(f) - sum(a0) / sum(f0)) if sum(f) and sum(f0) else float("nan"))
        same(source, "test|S4|est", avg([x - y for x, y in zip(hits(q["method"]), hits(q["product"]))]))

        # the other two populations use up their weights before the next source starts
        for people in (ex["fc_person"], ex["person"]):
            G = len({int(test["unit"][int(p)]) for p in people})
            for _ in range(a.draws):
                rng.integers(G, size=G)

    print("values compared", checked, "differences", len(bad))
    for b in bad[:20]:
        print(" ", b)


if __name__ == "__main__":
    main()

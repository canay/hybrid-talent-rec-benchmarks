# -*- coding: utf-8 -*-
"""Compares every value of the first program (goal_tables.py, tables.json or a made-up study) with the second program (goal_second.py).

python compare_with_first.py <tables.json> <second.json>                      the real study
python compare_with_first.py --made-up <folder out> <folder data> <second.json> [subgroup]   runs the first program here, subgroup such as 1,2,6

Estimates have to agree within one part in a million (or 1e-4 absolute, the files hold 32-bit numbers). Ends of intervals, standard errors and p values rest on different random draws and have to agree within a tenth of a standard error times a factor of three.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def flat(r, q):
    """Values of the first program under the keys of the second one."""
    o = {"instances": r["instances"], "persons": r["persons"], "linked": r["linked"], "old_persons": r["persons of the submitted version"], "top_tenth": r["top tenth of persons holds"]}
    t = r["ties of the counted CF branch"]
    o.update({"ties_share": t["share"], "ties_lost": t["HR@5 every tie lost"], "ties_won": t["HR@5 every tie won"]})
    for n, e in r["lists"].items():
        k = f"list|{n}|"
        o.update({k + "hr5": e["HR@5"]["est"], k + "hr5_low": e["HR@5"]["low"], k + "hr5_high": e["HR@5"]["high"], k + "ndcg5": e["NDCG@5"], k + "hr10": e["HR@10"], k + "hr1": e["HR@1"], k + "hr5_person": e["HR@5 person mean"]})
        o.update({k + f"seed{42 + i}": v for i, v in enumerate(e["seeds"])} | {k + f"d{i + 1}": v for i, v in enumerate(e["by_distance"])} | {k + f"u{i}": v for i, v in enumerate(e["by_usual"])})
        o.update({k + b: e[a] for a, b in (("loglik", "loglik"), ("skills", "skills"), ("skills of one step", "skills_step")) if a in e})
    name = {"H1 method minus CF": "H1", "H2 method minus the same with one move": "H2", "H2 beside it, products": "H2products"}
    for k, v in r["tests"].items():
        s = name.get(k) or (f"S9b_{k.split()[3]}" if k.startswith("S9b") else k.split()[0])
        if s != "H2products":
            o.update({f"test|{s}|{x}": v[x] for x in ("est", "low", "high", "se", "p")} | {f"test|{s}|holds": float(v["holds"])})
            o[f"test|{s}|decision"] = float(r["decisions"][s if s in ("H1", "H2") else k])
        else:
            o.update({f"test|{s}|{x}": v[x] for x in ("est", "low", "high")})
        if "holm" in v:
            o[f"test|{s}|holm"] = v["holm"]
        if "distance" in v and s in ("H1", "H2", "H2products"):
            o.update({f"test|{s}|d{i + 1}": x["est"] for i, x in enumerate(v["distance"])} | {f"test|{s}|u{i}": x["est"] for i, x in enumerate(v["usual"])})
            for a, b in (("over persons", "persons"), ("distance three and more minus one", "far_minus_one"), ("without persons of the submitted version", "without_old")):
                o.update({f"test|{s}|{b}": v[a]["est"], f"test|{s}|{b}_low": v[a]["low"], f"test|{s}|{b}_high": v[a]["high"]})
    e = {"price, method minus best list with a network": "price_method", "price, product minus best list with a network": "price_product", "z minus two moves ahead": "two_moves", "z minus three moves ahead": "three_moves", "z minus v without the correction": "no_correction",
         "counted CF branch minus T7": "evidence", "network form minus mixture": "network_minus_mixture", "network form with TOPSIS minus the same with one move": "network_topsis_h2", "method minus TOPSIS without skills": "without_skills", "product minus CF": "product_minus_cf",
         "z minus network look one move ahead, counted branch": "network_look", "counted value on the mixture minus counted one move": "counted_on_mixture", "skills covered, method minus product": "skills_method_product", "mean skill share of one step, method minus product": "skills_step_method_product",
         "mean skill share of one step, TOPSIS minus weighted sum": "skills_step_method_sum", "log probability, z minus one move": "loglik_product", "forecast, z minus v without the correction": "forecast_correction"}
    assert set(e) == set(r["estimates"]), set(e) ^ set(r["estimates"])
    for k, v in r["estimates"].items():
        o.update({f"e|{e[k]}": v["est"], f"e|{e[k]}|low": v["low"], f"e|{e[k]}|high": v["high"]})
    f = r["forecast"]
    o.update({"forecast|moves": f["moves"], "forecast|arrivals": f["arrivals for each move"]})
    for k, c in f["calibration"].items():
        o.update({f"forecast|{k}|score": f["log score"][k], f"forecast|{k}|ratio": c["expected over observed"], f"forecast|{k}|calibrated": float(c["calibrated"])} | {f"forecast|{k}|t{i}": v for i, v in enumerate(c["observed over expected by tenth"])})
    o["forward|reached"] = r["forward"]["reached"]
    for j, v in enumerate(r["forward"]["lists"].values()):
        o.update({f"forward|{j}|{x}": v[x] for x in ("follow", "arrive", "joint")})
        if j:
            b = v["arrive minus blind"]
            o.update({f"forward|{j}|minus_blind": b["est"], f"forward|{j}|minus_blind_low": b["low"], f"forward|{j}|minus_blind_high": b["high"]})
    i = r["ict"]
    o.update({"ict|occupations": i["occupations"], "ict|instances": i["instances"], "ict|method": i["method"], "ict|cf": i["CF"], "ict|submitted": i["submitted"], "ict|network": i["network form"], "ict|method_minus_submitted": i["method minus submitted"]["est"],
              "ict|method_minus_submitted_low": i["method minus submitted"]["low"], "ict|method_minus_submitted_high": i["method minus submitted"]["high"]})
    return {k: float(v) for k, v in o.items()}


def compare(a, b):
    drawn = lambda k: k.endswith(("_low", "|low", "_high", "|high", "|se", "|p", "|holm"))
    out, checked = [], [0, 0]
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append((k, a.get(k), b.get(k), "only in one"))
            continue
        x, y = a[k], b[k]
        if np.isnan(x) and np.isnan(y):
            continue
        checked[drawn(k)] += 1
        if not drawn(k):
            ok = abs(x - y) <= max(1e-4, 1e-6 * abs(x))
        elif k.endswith(("|p", "|holm")):
            ok = abs(x - y) < 0.02 or (x > 0 and y > 0 and abs(np.log(x / y)) < 0.6) or max(x, y) < 1e-6
        elif k.endswith("|se"):
            ok = abs(x / y - 1) < 0.06 if y else x == y
        else:
            stem = k[:-5] if k.endswith("high") else k[:-4]
            sep = k[len(stem)]
            ok = abs(x - y) <= 0.075 * abs(a[f"{stem}{sep}high"] - a[f"{stem}{sep}low"]) + 1e-4  # three times the noise of 5,000 draws at the end of an interval
        if not ok:
            out.append((k, x, y, ""))
    return out, checked


if __name__ == "__main__":
    if sys.argv[1] == "--made-up":
        sys.path.insert(0, str(HERE.parent / "src"))
        sys.dont_write_bytecode = True
        import goal_tables as T

        out, data = Path(sys.argv[2]), Path(sys.argv[3])
        if len(sys.argv) > 5:
            T.ict = lambda s, d: np.array([int(x) for x in sys.argv[5].split(",")])
        c = json.loads((out / "choose.json").read_text(encoding="utf-8"))
        first = {s: T.tables(out, data, s, c["sources"][s]) for s in T.SOURCES}
        second = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
    else:
        first, second = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["sources"], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    bad = 0
    for s in first:
        d, n = compare(flat(first[s], None), second[s])
        bad += len(d)
        print(s, "values without draws", n[0], "with draws", n[1], "differences", len(d))
        for x in d[:40]:
            print("  ", *x)
    sys.exit(bad > 0)

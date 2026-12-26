"""Second, independent computation of all table values.

usage: python goal_second.py <folder out> <folder data> <result.json> [--draws 5000] [--seed 7] [--subgroup 1,2,6]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

SOURCES = ("jobhop", "karrierewege")
SEEDS = (42, 43, 44, 45, 46)
PREPARED = Path(__file__).resolve().parents[1] / "earlier_form" / "data" / "prepared"
NAN = float("nan")


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (keys or z.files)}


def mean(a):
    return float(a.mean()) if a.size else NAN


def draw_weights(rng, draws, groups):
    """How often every group is drawn (with replacement) in every draw."""
    w = np.empty((draws, groups))
    for b in range(draws):
        w[b] = np.bincount(rng.integers(groups, size=groups), minlength=groups)
    return w


class Boot:
    """Ratios of sums over linked groups. All requests are collected first and then multiplied with the weights in parts."""

    def __init__(self, unit_of_row):
        ids, self.gid = np.unique(unit_of_row, return_inverse=True)
        self.G = len(ids)
        self.cols = []
        self.draws = None

    def ratio(self, num, den=None, gid=None):
        """num and den are one value per row (instance, person or move). Returns a handle."""
        gid = self.gid if gid is None else gid
        den = np.ones(len(num)) if den is None else den
        self.cols.append(np.bincount(gid, np.asarray(num, np.float64), self.G))
        self.cols.append(np.bincount(gid, np.asarray(den, np.float64), self.G))
        return len(self.cols) // 2 - 1

    def run(self, rng, draws, part=64):
        w = draw_weights(rng, draws, self.G)
        n = len(self.cols) // 2
        self.draws = np.empty((draws, n))
        for a in range(0, n, part):
            m = np.stack(self.cols[2 * a: 2 * (a + part)], 1)
            s = w @ m
            with np.errstate(invalid="ignore", divide="ignore"):
                self.draws[:, a: a + s.shape[1] // 2] = s[:, 0::2] / s[:, 1::2]
        self.cols = []

    def of(self, h):
        return self.draws[:, h]


def interval(d):
    d = d[np.isfinite(d)]  # a draw without any row of a small subset has no ratio
    if not d.size:
        return NAN, NAN
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def std_error(d):
    d = d[np.isfinite(d)]
    return float(d.std(ddof=1)) if d.size > 1 else NAN


def upper_tail(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def over(a, se):
    """a / se, also for a standard error of zero."""
    if se > 0:
        return a / se
    return math.copysign(math.inf, a) if a != 0 else 0.0


def p_value(direction, est, se, margin):
    if not (math.isfinite(est) and math.isfinite(se)):
        return NAN
    if direction == "more":
        p = 2 * upper_tail(over(est - margin, se))
    elif direction == "less":
        p = 2 * upper_tail(over(margin - est, se))
    elif direction == "two":
        p = 2 * upper_tail(abs(over(est - margin, se)))
    else:  # within
        p = 2 * max(upper_tail(over(margin - est, se)), upper_tail(over(est + margin, se)))
    return min(1.0, p)


def holds(direction, lo, hi, margin):
    if direction == "more":
        return lo > margin
    if direction == "less":
        return hi < margin
    if direction == "two":
        return lo > margin or hi < margin
    return lo > -margin and hi < margin


def holm(ps):
    """Holm adjusted p values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: (math.inf if math.isnan(ps[i]) else ps[i]))
    out, top = [NAN] * len(ps), 0.0
    for k, i in enumerate(order):
        p = 1.0 if math.isnan(ps[i]) else ps[i]
        top = max(top, min(1.0, (len(ps) - k) * p))
        out[i] = top
    return out


def usual_table(later):
    """q(i, g), how usual the goal is after the occupation held."""
    N = later.astype(np.float64)
    q0 = N.sum(0) / N.sum()
    return (N + 20.0 * q0[None, :]) / (N.sum(1, keepdims=True) + 20.0)


def subgroup_of(source, fit, given):
    if given is not None:
        return np.unique(np.array(given, np.int64))
    path = PREPARED / f"{source}_ict_benchmark_v1" / "items.csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if source == "jobhop":
        want = {r["matched_code"].strip() for r in rows}
        have = [str(c).strip() for c in fit["codes"]]
    else:
        want = {r["label"].strip().lower() for r in rows}
        have = [str(c).strip().lower() for c in fit["labels"]]
    return np.array([i for i, c in enumerate(have) if c in want], np.int64)


def read_tests(out, source):
    """Seed means of every instance quantity. Ranks are turned into hits while the files are read."""
    acc, first = None, None
    seed_hr = []
    for s in SEEDS:
        z = load(out / "test" / f"{source}_s{s}.npz")
        z.pop("meta", None)
        keys = {k: [str(x) for x in z[k]] for k in ("names", "loglik_names", "skill_names", "placebo_names", "near_names")}
        if first is None:
            first = (z["row"].astype(np.int64), z["dist"].astype(np.int64), keys)
            n = len(first[0])
            acc = {k: np.zeros((len(keys["names"]), n)) for k in ("hit", "ndcg", "hit10", "hit1")}
            for k, names in (("loglik", "loglik_names"), ("skills", "skill_names"), ("skills_step", "skill_names"),
                             ("placebo", "placebo_names"), ("near", "near_names")):
                acc[k] = np.zeros((len(keys[names]), n))
            acc["ties"] = np.zeros((3, n))
        assert np.array_equal(first[0], z["row"]) and np.array_equal(first[1], z["dist"]), "instances differ between seeds"
        assert keys == first[2], "lists differ between seeds"
        hr = []
        for j in range(len(keys["names"])):
            r = z["ranks"][j].astype(np.float64)
            h = r <= 5
            hr.append(mean(h) * 100)
            acc["hit"][j] += h
            acc["ndcg"][j] += np.where(h, 1.0 / np.log2(r + 1.0), 0.0)
            acc["hit10"][j] += r <= 10
            acc["hit1"][j] += r <= 1
        seed_hr.append(hr)
        acc["loglik"] += z["loglik"]
        acc["skills"] += z["skills"]
        acc["skills_step"] += z["skills_step"]
        acc["placebo"] += z["placebo_ranks"] <= 5
        acc["near"] += z["near_ranks"] <= 5
        won = z["ties"][0].astype(np.int64)
        tied = z["ties"][1].astype(np.int64)
        acc["ties"][0] += tied > 0
        acc["ties"][1] += (won + tied) <= 5
        acc["ties"][2] += won <= 5
    for k in acc:
        acc[k] /= len(SEEDS)
    return first[0], first[1], first[2], acc, np.array(seed_hr)


def source_values(source, q, out_dir, data_dir, draws, rng, subgroup):
    R = {}
    fit = load(data_dir / f"{source}_fit.npz", ["later", "labels", "codes", "vq", "pos", "goals"])
    test = load(data_dir / f"{source}_test.npz", ["person", "pos", "vq", "goals", "unit", "old"])
    row, dist, keys, acc, seed_hr = read_tests(out_dir, source)
    names = keys["names"]
    L = {n: j for j, n in enumerate(names)}
    LL = {n: j for j, n in enumerate(keys["loglik_names"])}
    SK = {n: j for j, n in enumerate(keys["skill_names"])}
    n_inst = len(row)

    person = test["person"].astype(np.int64)[row]
    goal = test["goals"].astype(np.int64)[row, dist - 1]
    assert (goal >= 0).all()
    unit = test["unit"].astype(np.int64)
    old = test["old"].astype(bool)
    persons, pid, count = np.unique(person, return_inverse=True, return_counts=True)
    P = len(persons)

    # how usual the goal is
    qt = usual_table(fit["later"])
    fm, fc = np.nonzero(fit["goals"] >= 0)
    held_val = fit["vq"].astype(np.int64)[fit["pos"].astype(np.int64)[fm] - 1]
    cuts = np.quantile(qt[held_val, fit["goals"][fm, fc]], [1 / 3, 2 / 3])
    held = test["vq"].astype(np.int64)[test["pos"].astype(np.int64)[row] - 1]
    third = np.digitize(qt[held, goal], cuts)
    far = np.minimum(dist, 5)
    by_d = [far == d for d in range(1, 6)]
    by_u = [third == u for u in range(3)]

    # counts
    top = np.sort(count)[::-1][: (P + 9) // 10]
    R["instances"] = n_inst
    R["persons"] = P
    R["linked"] = len(np.unique(unit[persons]))
    R["old_persons"] = int(old[persons].sum())
    R["top_tenth"] = 100.0 * top.sum() / n_inst
    for j, k in enumerate(("ties_share", "ties_lost", "ties_won")):
        R[k] = 100.0 * mean(acc["ties"][j])

    B = Boot(unit[person])
    gid_person = np.empty(P, np.int64)
    gid_person[pid] = B.gid
    later_work = []  # filled after the draws

    def person_means(v):
        return np.bincount(pid, v, P) / count

    # lists
    for n, j in L.items():
        h = acc["hit"][j] * 100
        k = f"list|{n}|"
        R[k + "hr5"] = mean(h)
        handle = B.ratio(h)
        later_work.append(lambda k=k, handle=handle: R.update(zip((k + "hr5_low", k + "hr5_high"), interval(B.of(handle)))))
        R[k + "ndcg5"] = 100 * mean(acc["ndcg"][j])
        R[k + "hr10"] = 100 * mean(acc["hit10"][j])
        R[k + "hr1"] = 100 * mean(acc["hit1"][j])
        R[k + "hr5_person"] = mean(person_means(h))
        for i, s in enumerate(SEEDS):
            R[k + f"seed{s}"] = float(seed_hr[i, j])
        for d in range(5):
            R[k + f"d{d + 1}"] = mean(h[by_d[d]])
        for u in range(3):
            R[k + f"u{u}"] = mean(h[by_u[u]])
        if n in LL:
            R[k + "loglik"] = mean(acc["loglik"][LL[n]])
        if n in SK:
            R[k + "skills"] = 100 * mean(acc["skills"][SK[n]])
            R[k + "skills_step"] = 100 * mean(acc["skills_step"][SK[n]])

    def hit(n):
        return acc["hit"][L[n]] * 100

    def diff(a, b):
        return hit(a) - hit(b)

    def skills(n, what="skills"):
        return acc[what][SK[n]] * 100

    # forecast (per move)
    ex = load(out_dir / "extra" / f"{source}.npz",
              ["fc_names", "fc_score", "fc_bins", "fc_seen", "fc_person", "meta", "follow", "arrive", "base", "person"])
    fc_names = [str(x) for x in ex["fc_names"]]
    fscore = {n: ex["fc_score"][j].astype(np.float64) for j, n in enumerate(fc_names)}
    F = Boot(unit[ex["fc_person"].astype(np.int64)])

    # tests
    tests = []  # name, boot, per row difference, direction, margin

    def add(name, v, direction, margin=0.0, boot=None):
        boot = B if boot is None else boot
        tests.append((name, boot, mean(v), boot.ratio(v), direction, margin))

    p_count = "p:COUNT"
    add("H1", diff(q["method"], p_count), "more")
    add("H2", diff(q["method"], q["method_one_move"]), "more")
    add("S1a", fscore["cs"] - fscore["usual"], "more", boot=F)
    add("S1b", fscore["cs"] - fscore["one"], "more", boot=F)
    add("S1c", fscore["cs"] - fscore["mc"], "more", boot=F)
    add("S2", diff(q["product"], q["product_count"]), "two")
    add("S3", diff(q["product"], q["product_path"]), "more")
    add("S4", diff(q["method"], q["product"]), "more", -0.5)  # the plain product is the one with z
    add("S5a", skills(q["method"]) - skills(q["sum"]), "two")
    add("S5b", diff(q["method"], q["sum"]), "two")
    for name, kind in (("S6a", "placebo"), ("S6b", "near")):
        pn = keys[kind + "_names"]
        add(name, (acc[kind][pn.index(q["method"])] - acc[kind][pn.index(p_count)]) * 100, "less")
    add("S6c", diff(q["method"], q["goal_free"]), "more")
    add("S7", diff(q["network"], q["network_one_move"]), "within", 0.3)
    add("S8a", diff(q["network"], q["goal_net"]), "more")
    add("S8b", diff(q["network"], q["network_beam"]), "more")
    add("S9a", diff(q["method"], "p:SUB"), "more")
    for other in q["other_branches"]:
        b = other.split(":")[1]
        add(f"S9b_{b}", diff(other, f"p:{b}"), "more")

    # breakdowns of H1, H2 and H2 with the products
    young = ~old[person]
    for t, v in (("H1", diff(q["method"], p_count)), ("H2", diff(q["method"], q["method_one_move"])),
                 ("H2products", diff(q["product"], q["product_one_move"]))):
        k = f"test|{t}|"
        for d in range(5):
            R[k + f"d{d + 1}"] = mean(v[by_d[d]])
        for u in range(3):
            R[k + f"u{u}"] = mean(v[by_u[u]])
        pm = person_means(v)
        R[k + "persons"] = mean(pm)
        hp = B.ratio(pm, gid=gid_person)
        one, away = dist == 1, dist >= 3
        h1 = B.ratio(v * one, one.astype(float))
        h3 = B.ratio(v * away, away.astype(float))
        R[k + "far_minus_one"] = mean(v[away]) - mean(v[one])
        ho = B.ratio(v * young, young.astype(float))
        R[k + "without_old"] = mean(v[young])

        def finish(k=k, hp=hp, h1=h1, h3=h3, ho=ho):
            R[k + "persons_low"], R[k + "persons_high"] = interval(B.of(hp))
            R[k + "far_minus_one_low"], R[k + "far_minus_one_high"] = interval(B.of(h3) - B.of(h1))
            R[k + "without_old_low"], R[k + "without_old_high"] = interval(B.of(ho))

        later_work.append(finish)
        if t == "H2products":
            R[k + "est"] = mean(v)
            he = B.ratio(v)
            later_work.append(lambda k=k, he=he: R.update(zip((k + "low", k + "high"), interval(B.of(he)))))

    # estimates
    def estimate(name, v, boot=None):
        boot = B if boot is None else boot
        k = f"e|{name}"
        R[k] = mean(v)
        h = boot.ratio(v)
        later_work.append(lambda k=k, h=h, boot=boot: R.update(zip((k + "|low", k + "|high"), interval(boot.of(h)))))

    estimate("price_method", diff(q["method"], q["best_network"]))
    estimate("price_product", diff(q["product"], q["best_network"]))
    estimate("two_moves", diff(q["product"], q["product_two"]))
    estimate("three_moves", diff(q["product"], q["product_three"]))
    estimate("no_correction", diff(q["product"], q["product_plain"]))
    estimate("evidence", diff(p_count, "p:RULE"))
    estimate("network_minus_mixture", diff(q["network"], "p:CF"))
    estimate("network_topsis_h2", diff(q["network_method"], q["network_method_one_move"]))
    estimate("without_skills", diff(q["method"], q["method_no_skills"]))
    estimate("product_minus_cf", diff(q["product"], p_count))
    estimate("network_look", diff(q["product"], q["product_network_look"]))
    estimate("counted_on_mixture", diff(q["network_counted"], q["network_counted_one_move"]))
    estimate("skills_method_product", skills(q["method"]) - skills(q["product"]))
    estimate("skills_step_method_product", skills(q["method"], "skills_step") - skills(q["product"], "skills_step"))
    estimate("skills_step_method_sum", skills(q["method"], "skills_step") - skills(q["sum"], "skills_step"))
    estimate("loglik_product", acc["loglik"][LL[q["product"]]] - acc["loglik"][LL[q["product_one_move"]]])
    estimate("forecast_correction", fscore["cs"] - fscore["cu"], boot=F)

    # forecast descriptions
    R["forecast|moves"] = len(ex["fc_person"])
    R["forecast|arrivals"] = mean(ex["fc_seen"].astype(np.float64))
    for j, n in enumerate(fc_names):
        _, expected, observed = ex["fc_bins"][j].astype(np.float64)
        k = f"forecast|{n}|"
        R[k + "score"] = mean(fscore[n])
        ratio = expected.sum() / observed.sum()
        R[k + "ratio"] = ratio
        share = np.cumsum(expected) / expected.sum()
        tenth = np.clip(np.ceil(share * 10 - 1e-9).astype(np.int64) - 1, 0, 9)
        e10 = np.bincount(tenth, expected, 10)
        o10 = np.bincount(tenth, observed, 10)
        good = abs(expected.sum() - observed.sum()) <= 0.1 * observed.sum()
        for t in range(10):
            R[k + f"t{t}"] = o10[t] / e10[t] if e10[t] > 0 else NAN
            if e10[t] > 0:  # a tenth in which no bin ends is not judged
                good = good and 0.75 <= o10[t] / e10[t] <= 1.33
        R[k + "calibrated"] = float(good)

    # look forward
    W = Boot(unit[ex["person"].astype(np.int64)])
    follow, arrive, base = (ex[k].astype(np.float64) for k in ("follow", "arrive", "base"))
    R["forward|reached"] = 100 * mean(base)
    for j in range(follow.shape[1]):
        k = f"forward|{j}|"
        R[k + "follow"] = 100 * mean(follow[:, j])
        R[k + "arrive"] = 100 * arrive[:, j].sum() / follow[:, j].sum() if follow[:, j].sum() > 0 else NAN
        R[k + "joint"] = 100 * arrive[:, j].sum() / base.sum() if base.sum() > 0 else NAN
        if j > 0:
            R[k + "minus_blind"] = R[k + "arrive"] - R["forward|0|arrive"]
            hj = W.ratio(100 * arrive[:, j], follow[:, j])
            h0 = W.ratio(100 * arrive[:, 0], follow[:, 0])
            later_work.append(lambda k=k, hj=hj, h0=h0: R.update(zip((k + "minus_blind_low", k + "minus_blind_high"), interval(W.of(hj) - W.of(h0)))))

    # subgroup
    sub = subgroup_of(source, fit, subgroup)
    m = np.isin(goal, sub)
    R["ict|occupations"] = len(sub)
    R["ict|instances"] = int(m.sum())
    for k, n in (("method", q["method"]), ("cf", p_count), ("submitted", "p:SUB"), ("network", q["network"])):
        R[f"ict|{k}"] = mean(hit(n)[m])
    v = diff(q["method"], "p:SUB")
    R["ict|method_minus_submitted"] = mean(v[m])
    hs = B.ratio(v * m, m.astype(float))
    later_work.append(lambda: R.update(zip(("ict|method_minus_submitted_low", "ict|method_minus_submitted_high"), interval(B.of(hs)))))

    # draws, one set of weights for each of the three populations
    B.run(rng, draws)
    F.run(rng, draws)
    W.run(rng, draws)
    for job in later_work:
        job()

    results = []
    for name, boot, est, h, direction, margin in tests:
        d = boot.of(h)
        lo, hi = interval(d)
        se = std_error(d)
        k = f"test|{name}|"
        p = p_value(direction, est, se, margin)
        R.update({k + "est": est, k + "low": lo, k + "high": hi, k + "se": se, k + "p": p, k + "holds": float(holds(direction, lo, hi, margin))})
        results.append((name, p))
    R["test|H1|decision"] = float(R["test|H1|holds"] == 1 and R["test|H1|est"] >= 0.5)
    R["test|H2|decision"] = R["test|H2|holds"]
    second = [(n, p) for n, p in results if n.startswith("S")]
    assert len(second) == 19, f"{len(second)} secondary tests"
    for (name, _), h in zip(second, holm([p for _, p in second])):
        R[f"test|{name}|holm"] = h
        R[f"test|{name}|decision"] = float(R[f"test|{name}|holds"] == 1 and h < 0.05)
    return {k: float(v) for k, v in R.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("data")
    ap.add_argument("result")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--subgroup", default=None)
    a = ap.parse_args()
    out_dir, data_dir = Path(a.out), Path(a.data)
    given = None if a.subgroup is None else [int(x) for x in a.subgroup.split(",")]
    choose = json.loads((out_dir / "choose.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(a.seed)
    res = {s: source_values(s, choose["sources"][s], out_dir, data_dir, a.draws, rng, given) for s in SOURCES}
    Path(a.result).parent.mkdir(parents=True, exist_ok=True)
    Path(a.result).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("written", a.result, {s: len(v) for s, v in res.items()})


if __name__ == "__main__":
    main()

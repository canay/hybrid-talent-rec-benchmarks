# -*- coding: utf-8 -*-
"""The count-based model with goals that people stated in advance, in the National Longitudinal Survey of Youth 1979.

python stated.py careers <careers.npz>                    careers, goals and households from the survey file, prints the totals
python stated.py fold <careers.npz> <out folder> <k>      settings chosen inside the nine other folds, then the lists of test fold k
python stated.py shuffle <careers.npz> <out folder> <y>   the lists of all folds with goals exchanged among persons who are alike, y = 1979 or 1982
python stated.py look <careers.npz> <out folder> <json>   claims N1 to N5 with their intervals
python stated.py engine <careers.npz> <out folder> <k>    the lists of fold k once more with the engine of the paper

Counting functions come from goal_prep.py and hcf_counts.py. The smoothing is written again here with the levels as an argument, because the census has one level of groups and ISCO has four. The tests compare both.
"""
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from math import erfc, sqrt
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path[:0] = [str(HERE), str(PAPER / "src")]
import goal_prep as P  # noqa: E402
import hcf_counts as C  # noqa: E402

DATA = Path(os.environ.get("NLSY_DATA", str(PAPER / "data/nlsy79")))
GOALS = {1979: ("R0170100", "R0170300", "R0170500"), 1982: ("R0808300", "R0808500", "R0808700")}
MAJOR = ((1, 196), (201, 246), (260, 296), (301, 396), (401, 579), (580, 590), (601, 726), (740, 796), (801, 806), (821, 846), (901, 976), (980, 986))
LAST = 2000
FOLDS, SEED, DRAWS = 10, 20261226, 5000
M_GRID, D_GRID, S_GRID = (3, 10, 30, 100, 300), (1, 3, 10, 30, 100), (1, 3, 10, 30, 100)
EV_GRID = [(k, b, d) for k in (3, 10, 30) for b in (0.5, 0.75, 1.0) for d in (0.5, 0.7, 1.0)]
POWER = (0.0, 0.1, 0.25, 0.35, 0.5, 0.75, 1.0)
FIXED = 0.75  # power that validation had chosen in the paper for goals read from careers
SHUFFLES = 200
LISTS = ("chain", "CF", "MODEL", "PAPER", "LOOK")
FLOOR = 1e-9


# ---------------------------------------------------------------- careers


def records(jobs):
    """jobs holds (number in the roster, first week, [(round, code), ...]) with valid codes in time order. Result, (round, code) of every record of the career in its order."""
    r = []
    for number, week, c in jobs:
        if not c:
            continue
        r.append((c[0][0], week, number, c[0][1]))
        had = {c[0][1]}
        for (y, v), (_, after) in zip(c[1:], c[2:]):
            if v == after and v not in had:
                r.append((y, week, number, v))
                had.add(v)
    return [(y, v) for y, _, _, v in sorted(r)]


def valid(v):
    return any(a <= v <= b for a, b in MAJOR)


def read():
    """Persons of the survey as (household, sex, goal 1979, goal 1982, records, born 1961 or later)."""
    names = [l.rstrip("\n").split("\t") for l in open(DATA / "names.txt", encoding="utf-8")]
    col = {n[0]: i for i, n in enumerate(names)}
    occ, week = defaultdict(list), defaultdict(list)
    for i, n in enumerate(names):
        m = re.match(r"EMPLOYERS_ALL_(OCC|STARTWEEK)_(\d{4})\.(\d\d)$", n[3])
        if m and int(m[2]) <= LAST:
            (occ if m[1] == "OCC" else week)[int(m[3])].append((int(m[2]), i))
    with open(DATA / "household.csv", encoding="latin-1") as h:
        r = csv.reader(h)
        head = [x.strip('"') for x in next(r)]
        a, b = head.index("R0000100"), head.index("R0000149")
        home = {int(x[a]): int(x[b]) for x in r}
    out = []
    with open(DATA / "small.csv", encoding="latin-1") as h:
        r = csv.reader(h)
        assert [x.strip('"') for x in next(r)] == [n[0] for n in names]
        for x in r:
            v = lambda i: int(x[i] or -9)
            jobs = []
            for s in occ:
                w = min((v(i) for _, i in week[s] if v(i) > 0), default=99999)
                jobs.append((s, w, [(y, v(i)) for y, i in sorted(occ[s]) if valid(v(i))]))
            goal = [next((v(col[c]) for c in GOALS[y] if valid(v(col[c]))), 0) for y in GOALS]
            assert 57 <= v(col["R0000500"]) <= 64, "year of birth"
            out.append((home[v(col["R0000100"])], v(col["R0214800"]), goal[0], goal[1], records(jobs), v(col["R0000500"]) >= 61))
    return out


def pack(persons):
    """Arrays of the careers. Candidates are all codes that occur as a record or as a stated goal."""
    codes = sorted({v for p in persons for _, v in p[4]} | {g for p in persons for g in p[2:4] if g})
    at = {c: i for i, c in enumerate(codes)}
    major = np.array([next(i for i, (a, b) in enumerate(MAJOR) if a <= c <= b) for c in codes])
    n = np.array([len(p[4]) for p in persons])
    home = np.unique([p[0] for p in persons], return_inverse=True)[1]
    fold = (np.random.default_rng(SEED).permutation(int(home.max()) + 1) % FOLDS)[home]
    return {"codes": np.array(codes), "group": np.unique(major, return_inverse=True)[1], "seq": np.array([at[v] for p in persons for _, v in p[4]], np.int32), "year": np.array([y for p in persons for y, _ in p[4]], np.int32),
            "ptr": np.concatenate([[0], np.cumsum(n)]).astype(np.int64), "home": home, "fold": fold, "sex": np.array([p[1] for p in persons]), "late": np.array([p[5] for p in persons]), "g1979": np.array([at.get(p[2], -1) for p in persons], np.int32), "g1982": np.array([at.get(p[3], -1) for p in persons], np.int32)}


@njit(cache=True)
def _steps(seq, year, ptr, goal, after):
    """Places of the moves before the goal is held, whose record is later than the round of the goal, and whether the goal was held later."""
    pos, person, reached = [], [], []
    for p in range(len(ptr) - 1):
        g = goal[p]
        if g < 0:
            continue
        for t in range(ptr[p], ptr[p + 1]):
            if seq[t] == g:
                break
            if t > ptr[p] and year[t] > after and seq[t] != seq[t - 1]:
                pos.append(t)
                person.append(p)
                reached.append(bool(np.any(seq[t + 1:ptr[p + 1]] == g)))
    return np.array(pos, np.int64), np.array(person, np.int64), np.array(reached, np.bool_)


def steps(d, year):
    return _steps(d["seq"], d["year"], d["ptr"], d[f"g{year}"], year)


def part(d, keep):
    """Careers of the persons in keep with at least two records, as one file."""
    n = np.diff(d["ptr"])
    keep = keep & (n >= 2)
    return d["seq"][np.repeat(keep, n)], np.concatenate([[0], np.cumsum(n[keep])]).astype(np.int64)


# ---------------------------------------------------------------- counts as in goal_prep.py, with the levels as an argument


def rate(num, den, G, m):
    up = np.full(len(num), num.sum() / den.sum() if den.sum() > 0 else 0.0)
    for g in G:
        up = (np.bincount(g, num)[g] + m * up) / (np.bincount(g, den)[g] + m)
    return (num + m * up) / (den + m)


def rows(M, G, m):
    """Smoothed rows of moves. At the level of the whole file every occupation counts one move more than was seen."""
    K, tot = len(M), M.sum(1)
    up = np.broadcast_to((M.sum(0) + 1.0) / (M.sum() + K), (K, K))
    for g in G:
        Z = np.zeros((g.max() + 1, K))
        Z[g, np.arange(K)] = 1.0
        up = ((Z @ M + m * up[Z.argmax(1)]) / (Z @ tot + m)[:, None])[g]
    return (M + m * up) / (tot + m)[:, None]


def ratio(O, X, G, s):
    """(observed + s f) / (expected + s) for every pair, f the same ratio for the groups of both, one at the top."""
    K = len(O)
    f = np.ones((K, K))
    for g in G:
        Z = np.zeros((g.max() + 1, K))
        Z[g, np.arange(K)] = 1.0
        a = Z.argmax(1)
        f = ((Z @ O @ Z.T + s * f[np.ix_(a, a)]) / (Z @ X @ Z.T + s))[np.ix_(g, g)]
    return (O + s * f) / (X + s)


def arrivals(P1):
    """Equation 5 of the paper by sweeps, column is the goal."""
    step, v, off = P1, P1.copy(), 1.0 - np.eye(len(P1))
    for _ in range(1000):
        step = P1 @ (step * off)
        v = v + step
        if step.max() < 1e-9:
            return v
    raise RuntimeError("the value did not settle")


def scale(v):
    """A chance on the scale of the decision layer, one in a million or less is zero."""
    return np.clip(1.0 + np.log10(np.maximum(v, FLOOR)) / 6.0, 0.0, 1.0)


class Fit:
    """Everything that is counted on one set of careers."""

    def __init__(self, q, p, K, G):
        self.K, self.G = K, G
        c = C.Counts(q, p, K, np.zeros((K, 4), np.int64))
        self.M, self.key, self.u, self.v = c.M, c.key, c.u, c.v
        self.N1, self.A1, self.O1 = P.first_moves(q, p, K)
        self.arrived, held, moves = P.returns_after(q, p, P.first_held(q, p), K)
        self.open = moves[:, None] - held
        first = np.zeros(len(q), bool)
        first[p[:-1][np.diff(p) > 0]] = True
        at = np.flatnonzero(~first & np.append(False, q[1:] != q[:-1]))
        who = np.repeat(np.arange(len(p) - 1), np.diff(p))[at]
        last = np.append(who[1:] != who[:-1], True)
        self.den, self.num = np.bincount(q[at], minlength=K).astype(float), np.bincount(q[at], ~last, minlength=K).astype(float)

    def chain(self, m):
        return rows(self.M, self.G, m)

    def back(self, m):
        return rate(self.u, self.v, self.G, m)

    def new(self, m):
        return rows(self.N1, self.G, m)

    def evidence(self, Q, kappa):
        return np.log(ratio(self.O1, self.A1 @ Q, self.G, float(kappa)))

    def value(self, m):
        """One-step lookahead without and with c(j), and the recursion."""
        Pm = self.chain(m).copy()
        np.fill_diagonal(Pm, 0.0)
        Pm /= Pm.sum(1, keepdims=True)
        P1 = rate(self.num, self.den, self.G, m)[:, None] * Pm
        return Pm, P1, arrivals(P1)

    def z(self, v, s):
        """Equation 6 of the paper."""
        return np.minimum(v * ratio(self.arrived, v * self.open, self.G, float(s)), 1.0)


# ---------------------------------------------------------------- lists


@njit(cache=True)
def chances(i, r, ix, w, Q, E, beta, delta, out):
    """Equation 3 of the paper for one history, given that the person moves. ix holds the earlier occupations, the latest first, -1 behind them."""
    K = len(out)
    out[:] = 0.0
    f = beta
    for c in range(len(ix)):
        if ix[c] < 0:
            break
        for j in range(K):
            out[j] += f * E[ix[c], j]
        f *= delta
    for j in range(K):
        out[j] = Q[i, j] * np.exp(out[j])
    out[i] = 0.0
    for c in range(len(ix)):
        if ix[c] >= 0:
            out[ix[c]] = 0.0
    tot = out.sum()
    for j in range(K):
        out[j] *= (1.0 - r) / tot
    for c in range(len(ix)):
        if ix[c] >= 0:
            out[ix[c]] = r * w[c]


@njit(cache=True)
def place(v, key, y, a, b):
    """Rank of y among the candidates without a and b, equal values go to the occupation that follows others more often."""
    r = 1
    for j in range(len(v)):
        if j != a and j != b and (v[j] > v[y] or (v[j] == v[y] and key[j] < key[y])):
            r += 1
    return r


@njit(parallel=True, cache=True)
def ranks_chain(i, y, g, Q, key):
    out = np.empty(len(i), np.int32)
    for a in prange(len(i)):
        out[a] = place(Q[i[a]], key, y[a], i[a], g[a])
    return out


@njit(parallel=True, cache=True)
def ranks(i, r, ix, w, y, g, Q, E, beta, delta, V, table, share, key):
    """Rank of the step y for every list. table[l] < 0 is the CF branch. Else the closeness of the chance of the step (share[l]) and of V[table[l], goal, step] on the scale of the layer.
    The occupation held and the goal g are no candidates."""
    n, L, K = len(i), len(table), Q.shape[1]
    out = np.empty((L, n), np.int32)
    for a in prange(n):
        p, v = np.empty(K), np.empty(K)
        chances(i[a], r[a], ix[a], w[a], Q, E, beta, delta, p)
        for j in range(K):
            p[j] = np.log10(max(p[j], 1e-9))
        for l in range(L):
            if table[l] < 0:
                out[l, a] = place(p, key, y[a], i[a], g[a])
                continue
            z = V[table[l], g[a]]
            w1, w2 = share[l], 1.0 - share[l]
            for j in range(K):
                x = min(1.0, max(0.0, 1.0 + p[j] / 6.0))
                up = np.sqrt((w1 * x) ** 2 + (w2 * z[j]) ** 2)
                dn = np.sqrt((w1 * (1.0 - x)) ** 2 + (w2 * (1.0 - z[j])) ** 2)
                v[j] = up / (up + dn)
            out[l, a] = place(v, key, y[a], i[a], g[a])
    return out


@njit(cache=True)
def log_score(q, p, Z):
    """Log score of Z over all occupations not held so far, after every move of the careers, and the number of moves."""
    K = Z.shape[0]
    tot, n = 0.0, 0
    one, zero = np.log(np.minimum(np.maximum(Z, 1e-9), 1.0 - 1e-6)), np.log1p(-np.minimum(np.maximum(Z, 1e-9), 1.0 - 1e-6))
    base = zero.sum(1)
    for c in range(len(p) - 1):
        for t in range(p[c] + 1, p[c + 1]):
            if q[t] == q[t - 1]:
                continue
            j = q[t]
            tot += base[j]
            n += 1
            for k in range(p[c], p[c + 1]):
                new = True
                for x in range(p[c], k):
                    if q[x] == q[k]:
                        new = False
                        break
                if new:
                    tot += (one[j, q[k]] if k > t else 0.0) - zero[j, q[k]]
    return tot, n


class Cases:
    """Instances of some persons with the parts of the history that every list needs."""

    def __init__(self, d, year, persons):
        pos, person, reached = steps(d, year)
        k = persons[person]
        self.pos, self.person, self.reached = pos[k], person[k], reached[k]
        self.d, self.i, self.y, self.g = d, d["seq"][self.pos - 1], d["seq"][self.pos], d[f"g{year}"][self.person]
        self.width = int(np.diff(d["ptr"]).max())

    def history(self, back, weight):
        """Chance of a return, earlier occupations and their even weights, by the function of the paper."""
        K = len(back)
        _, r, ix, w = P.rule_parts(self.d["seq"], self.d["ptr"][self.person], self.pos, np.zeros(K), back, 1.0, float(weight), 1.0, self.width)
        return r.astype(float), ix, w.astype(float)

    def ranks(self, f, Q, E, h, ev, V, table, share):
        r, ix, w = h
        return ranks(self.i, r, ix, w, self.y, self.g, Q, E, float(ev[1]), float(ev[2]), V, np.array(table), np.array(share, float), f.key)


def share(power):
    return 1.0 / (1.0 + power)


def layer(tables):
    """Tables of values for the lists, first the goal and then the step."""
    return np.stack([scale(t).T.copy() for t in tables])


# ---------------------------------------------------------------- one test fold


def choose(d, test, say):
    """All settings from the nine other folds."""
    K, G = len(d["codes"]), [d["group"]]
    inner = []
    for v in range(FOLDS):
        if v == test:
            continue
        train = (d["fold"] != test) & (d["fold"] != v)
        assert not set(d["home"][train]) & set(d["home"][~train]), "a household on both sides"
        inner.append((Fit(*part(d, train), K, G), Cases(d, 1979, d["fold"] == v), part(d, d["fold"] == v)))
    n = sum(len(c.i) for _, c, _ in inner)
    hit = lambda r: int((r <= 5).sum())
    pick = lambda values, grid: grid[int(np.argmax(values))]  # the first of equal values
    log = {"instances": n}

    v = [sum(hit(ranks_chain(c.i, c.y, c.g, f.chain(m), f.key)) for f, c, _ in inner) for m in M_GRID]
    m = pick(v, M_GRID)
    log["m"] = [100 * x / n for x in v]
    none, empty, cf = np.zeros((K, K)), np.zeros((1, K, K)), ([-1], [1.0])
    Q = [f.new(m) for f, _, _ in inner]
    back = [f.back(m) for f, _, _ in inner]
    v = [sum(hit(c.ranks(f, q, none, c.history(b, x), (0, 0.0, 1.0), empty, *cf)) for (f, c, _), q, b in zip(inner, Q, back)) for x in D_GRID]
    a = pick(v, D_GRID)
    log["d"] = [100 * x / n for x in v]
    H = [c.history(b, a) for (_, c, _), b in zip(inner, back)]
    E = {k: [f.evidence(q, k) for (f, _, _), q in zip(inner, Q)] for k in {e[0] for e in EV_GRID}}
    v = [sum(hit(c.ranks(f, q, e, h, x, empty, *cf)) for (f, c, _), q, e, h in zip(inner, Q, E[x[0]], H)) for x in EV_GRID]
    ev = pick(v, EV_GRID)
    log["evidence"] = [100 * x / n for x in v]
    T = [f.value(m) for f, _, _ in inner]
    v = []
    for s in S_GRID:
        x = [log_score(*career, f.z(t[2], s)) for (f, _, career), t in zip(inner, T)]
        v.append(sum(e[0] for e in x) / sum(e[1] for e in x))
    s = pick(v, S_GRID)
    log["s"] = v
    v = sum(np.array([(r <= 5).sum() for r in c.ranks(f, q, e, h, ev, layer((f.z(t[2], s),)), [0] * len(POWER), [share(x) for x in POWER])]) for (f, c, _), q, e, h, t in zip(inner, Q, E[ev[0]], H, T))
    power = pick(v, POWER)
    log["power"] = (100 * v / n).tolist()
    say("settings", m, a, ev, s, power)
    return {"m": m, "d": a, "evidence": ev, "s": s, "power": power, "validation": log}


def alike(d, year):
    """Persons are alike when they share the sex, the half of the birth years and the major group of the last job known in the round of the goal, or had no job yet."""
    last = np.full(len(d["ptr"]) - 1, -1)
    for p in range(len(last)):
        a = d["ptr"][p]
        k = np.flatnonzero(d["year"][a:d["ptr"][p + 1]] <= year)
        if len(k):
            last[p] = d["group"][d["seq"][a + k[-1]]]
    return d["sex"] * 1000 + d["late"] * 100 + last


def exchanged(d, year, rng):
    """The goals of the persons who named one, exchanged among persons who are alike."""
    g, s = d[f"g{year}"].copy(), alike(d, year)
    named = np.flatnonzero(g >= 0)
    for x in np.unique(s[named]):
        at = named[s[named] == x]
        g[at] = g[rng.permutation(at)]
    return g


def tables(d, test, q):
    """Counts from the nine training folds with the chosen settings."""
    K, G = len(d["codes"]), [d["group"]]
    train = d["fold"] != test
    assert not set(d["home"][train]) & set(d["home"][~train]), "a household on both sides"
    f = Fit(*part(d, train), K, G)
    Q = f.new(q["m"])
    _, P1, v = f.value(q["m"])
    return f, Q, f.evidence(Q, q["evidence"][0]), f.back(q["m"]), f.z(v, q["s"]), P1


def fold(d, to, k):
    t0 = time.time()
    say = lambda *a: print("fold", k, *a, round(time.time() - t0), "s", flush=True)
    q = choose(d, k, say)
    f, Q, E, back, z, one = tables(d, k, q)
    V = layer((z, one))
    out = {}
    for year in GOALS:
        c = Cases(d, year, d["fold"] == k)
        h = c.history(back, q["d"])
        R = [ranks_chain(c.i, c.y, c.g, f.chain(q["m"]), f.key)]
        R += list(c.ranks(f, Q, E, h, q["evidence"], V, [-1, 0, 0, 1], [1.0, share(q["power"]), share(FIXED), share(FIXED)]))
        out |= {f"{year}_ranks": np.stack(R).astype(np.int16), f"{year}_pos": c.pos, f"{year}_person": c.person, f"{year}_reached": c.reached, f"{year}_expected": z[c.y, c.g]}
    to.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(to / f"fold_{k}.npz", **out)
    (to / f"fold_{k}.json").write_text(json.dumps(q, indent=1), encoding="utf-8", newline="\n")
    say("done, instances", len(out["1979_pos"]))


def shuffle(d, folder, year):
    """The own goals first, then the exchanged ones. For every round the sums over all instances, from which the gain over CF, the shares reached and the ratio of arrivals follow."""
    t0, fits = time.time(), []
    for k in range(FOLDS):
        q = json.loads((folder / f"fold_{k}.json").read_text(encoding="utf-8"))
        f, Q, E, back, z, _ = tables(d, k, q)
        fits.append((f, Q, E, back, z, layer((z,)), q))
    rng, out = np.random.default_rng([SEED, year]), []
    for s in range(-1, SHUFFLES):
        e = d if s < 0 else dict(d, **{f"g{year}": exchanged(d, year, rng)})
        row = np.zeros(8)
        for k, (f, Q, E, back, z, V, q) in enumerate(fits):
            c = Cases(e, year, e["fold"] == k)
            cf, model = (r <= 5 for r in c.ranks(f, Q, E, c.history(back, q["d"]), q["evidence"], V, [-1, 0], [1.0, share(FIXED)]))
            row += [len(c.i), cf.sum(), model.sum(), (cf & c.reached).sum(), (model & c.reached).sum(), c.reached.sum(), z[c.y, c.g].sum(), (e[f"g{year}"] == d[f"g{year}"])[c.person].sum()]
        out.append(row)
        if s in (-1, 0, 50, 100, 150):
            print(year, "round", s, round(time.time() - t0), "s", flush=True)
    np.save(folder / f"shuffle_{year}.npy", np.stack(out))


# ---------------------------------------------------------------- claims


class Draws:
    """Bootstrap over households, the same draws for every quantity."""

    def __init__(self, unit, seed=SEED):
        self.unit, self.n = np.unique(unit, return_inverse=True)[1], len(np.unique(unit))
        rng = np.random.default_rng(seed)
        self.w = np.stack([np.bincount(rng.integers(0, self.n, self.n), minlength=self.n) for _ in range(DRAWS)]).astype(np.float32)

    def say(self, *parts):
        """Estimate, interval and p value of a sum of ratios. A part is (factor, numerator of each instance, denominator of each instance)."""
        g = lambda v: np.bincount(self.unit, np.asarray(v, float), self.n)
        P_ = [(f, g(a), g(b)) for f, a, b in parts]
        est = sum(f * a.sum() / b.sum() for f, a, b in P_)
        x = sum(f * (self.w @ a) / (self.w @ b) for f, a, b in P_)
        se = float(x.std())
        return {"est": float(est), "low": float(np.quantile(x, 0.025)), "high": float(np.quantile(x, 0.975)), "se": se, "p": erfc(abs(est) / se / sqrt(2)) if se > 0 else 1.0}


def holm(p):
    """Adjusted p values, in the order of the input."""
    o, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for r, k in enumerate(o):
        top = max(top, min(1.0, (len(p) - r) * p[k]))
        out[k] = top
    return out.tolist()


def look(d, folder, to):
    z = [np.load(folder / f"fold_{k}.npz") for k in range(FOLDS)]
    res = {"study": "goals stated in advance", "settings": {k: {a: b for a, b in json.loads((folder / f"fold_{k}.json").read_text(encoding="utf-8")).items() if a != "validation"} for k in range(FOLDS)}}
    for year in GOALS:
        R = np.concatenate([x[f"{year}_ranks"] for x in z], 1)
        get = lambda n: np.concatenate([x[f"{year}_{n}"] for x in z])
        person, reached, expected = get("person"), get("reached").astype(float), get("expected")
        pos, all_person, _ = steps(d, year)
        assert len(np.unique(get("pos"))) == len(pos) == R.shape[1], "an instance is missing or doubled"
        B, one = Draws(d["home"][person]), np.ones(len(person))
        H = {n: 100.0 * (R[i] <= 5) for i, n in enumerate(LISTS)}
        own = 1.0 / np.bincount(person)[person]
        on = {n: h / 100.0 for n, h in H.items()}
        r = {"persons with an instance": len(np.unique(person)), "instances": len(person), "instances of persons who reached the goal": int(reached.sum()), "persons who reached it after an instance": len(np.unique(person[reached > 0])), "lists": {}}
        for n in H:
            r["lists"][n] = {"HR@5": float(H[n].mean()), "persons": float((H[n] * own).sum() / own.sum()), "HR@5 of those who arrived": float((H[n] * reached).sum() / reached.sum()), "listed": float(H[n].mean()), "reached": float(100 * (on[n] * reached).sum() / on[n].sum()),
                             "minus CF": B.say((1, H[n] - H["CF"], one)), "minus CF, arrived": B.say((1, (H[n] - H["CF"]) * reached, reached)), "minus CF, persons": B.say((1, (H[n] - H["CF"]) * own, own))}
        a, b = on["PAPER"], on["CF"]
        W = np.load(folder / f"shuffle_{year}.npy")
        assert (W[0, :7] == [len(person), b.sum(), a.sum(), (b * reached).sum(), (a * reached).sum(), reached.sum(), W[0, 6]]).all() and abs(W[0, 6] - expected.sum()) < 1e-6 * W[0, 6], "the round with the own goals differs from the folds"
        gain, times, lead = 100 * (W[:, 2] - W[:, 1]) / W[:, 0], W[:, 5] / W[:, 6], 100 * (W[:, 4] / W[:, 2] - W[:, 3] / W[:, 1])
        against = lambda v: {"own": float(v[0]), "exchanged, mean": float(v[1:].mean()), "exchanged, 2.5 and 97.5 percent": [float(x) for x in np.quantile(v[1:], [0.025, 0.975])], "exchanged, largest": float(v[1:].max()), "p": float((1 + (v[1:] >= v[0]).sum()) / len(v))}
        c = {"N1": B.say((100, a * reached, a), (-100, b * reached, b)), "N2": B.say((1, H["PAPER"] - H["CF"], one)) | against(gain), "N3": B.say((1, (H["PAPER"] - H["CF"]) * reached, reached)), "N4": B.say((1, H["MODEL"] - H["CF"], one)), "N5": B.say((1, reached, expected)) | against(times)}
        r["reached after listed steps, exchanged goals"] = against(lead)
        r["same goal after the exchange, percent"] = float(100 * (W[1:, 7] / W[1:, 0]).mean())
        for k, v in zip(("N3", "N4", "N5"), holm([c[k]["p"] for k in ("N3", "N4", "N5")])):
            c[k]["holm"] = v
        for k in c if year == 1979 else ():  # the goals of 1982 are a second reading without a claim
            c[k]["holds"] = bool((c[k]["own"] > c[k]["exchanged, 2.5 and 97.5 percent"][1] if k in ("N2", "N5") else c[k]["low"] > 0) and c[k].get("holm", 0) < 0.05)
        r["claims"] = c
        x, w = a * (1 - b), b * (1 - a)
        if x.sum() and w.sum():
            r["only on one list"] = {"PAPER": float(100 * (x * reached).sum() / x.sum()), "CF": float(100 * (w * reached).sum() / w.sum()), "difference": B.say((100, x * reached, x), (-100, w * reached, w)), "share of the steps": [float(100 * x.mean()), float(100 * w.mean())]}
        r["reached at all"] = float(100 * reached.mean())
        r["PAPER minus LOOK, arrived"] = B.say((1, (H["PAPER"] - H["LOOK"]) * reached, reached))
        r["PAPER minus LOOK, reached after listed steps"] = B.say((100, a * reached, a), (-100, on["LOOK"] * reached, on["LOOK"]))
        r["MODEL minus CF, reached after listed steps"] = B.say((100, on["MODEL"] * reached, on["MODEL"]), (-100, b * reached, b))
        res[str(year)] = r
    res["precise"] = bool(res["1979"]["claims"]["N2"]["high"] - res["1979"]["claims"]["N2"]["low"] <= 1.0)  # bootstrap interval of the gain with the own goals
    Path(to).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    for year in ("1979", "1982"):
        print(year, {k: v for k, v in res[year].items() if not isinstance(v, dict)})
        print({n: {k: round(v, 2) for k, v in x.items() if isinstance(v, float)} for n, x in res[year]["lists"].items()})
        for k, v in res[year]["claims"].items():
            print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
    print("precise", res["precise"])


# ---------------------------------------------------------------- the engine of the paper


def engine(d, folder, k):
    """The lists of a fold again with goal_lists.Engine (PyTorch, single precision)."""
    import torch
    sys.path.insert(0, str(PAPER / "additions"))
    import goal_lists as L
    from panel_gpu import batches, score
    torch.set_num_threads(3)
    q = json.loads((folder / f"fold_{k}.json").read_text(encoding="utf-8"))
    f, Q, E, back, z, one = tables(d, k, q)
    K = len(d["codes"])
    old = np.load(folder / f"fold_{k}.npz")
    fit = {"K": K, "Q": f.chain(q["m"]).astype(np.float32), "on": rate(f.num, f.den, f.G, q["m"]), "arrived": f.arrived.astype(np.float32), "open": f.open.astype(np.float32), "Qnew": Q.astype(np.float32), f"E{q['evidence'][0]}": E.astype(np.float32), "key": f.key,
           "skills": np.zeros((K, 1), np.uint8), "nskills": 1, "isco": np.zeros((K, 4), np.int64)}
    res = {}
    for year, e_ in ((1979, d), (1982, d), (0, dict(d, g1979=exchanged(d, 1979, np.random.default_rng([SEED, 1979]))))):  # year 0 is the first round of exchanged goals
        c = Cases(e_, year or 1979, d["fold"] == k)
        r, ix, w = c.history(back, q["d"])
        mine = old[f"{year}_ranks"] if year else c.ranks(f, Q, E, (r, ix, w), q["evidence"], layer((z, one)), [-1, -1, 0, 0, 1], [1.0, 1.0, share(q["power"]), share(FIXED), share(FIXED)])
        data = {"vq": d["seq"], "vp": d["ptr"], "vday": np.zeros(len(d["seq"]), np.float32), "pos": c.pos, "person": c.person, "goals": c.g[:, None].astype(np.int64), "s": np.zeros(len(r), np.float32), "r": r.astype(np.float32), "hx": ix, "hw": w.astype(np.float32)}
        e = L.Engine(fit, data, {}, L.torch.device("cpu"), 1.0)
        e.evidence = tuple(q["evidence"])
        T = lambda x: torch.from_numpy(x.astype(np.float32))
        e.cs, e.P1, e.back = T(z), T(one), None  # the smoothing over the groups is compared in the tests, its levels differ from those of the engine
        names = {"CF": "p", "MODEL": f"t:cs:{share(q['power'])}:0:S", "PAPER": f"t:cs:{share(FIXED)}:0:S", "LOOK": f"t:p1:{share(FIXED)}:0:S"}
        R = {n: [] for n in names}
        with torch.no_grad():
            for o in batches(e, 256):
                for n, x in names.items():
                    R[n].append(e.ranks(score(x, e, o), o).numpy())
        for n in names:
            a, b = np.concatenate(R[n]), mine[LISTS.index(n)]
            res[f"{year or 'exchanged'} {n}"] = [float((a == b).mean()), float(((a <= 5) == (b <= 5)).mean())]
    print("fold", k, {a: [round(x, 5) for x in b] for a, b in res.items()}, flush=True)
    assert min(b[1] for b in res.values()) > 0.999, "the two programs do not agree"


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "careers":
        d = pack(read())
        np.savez_compressed(sys.argv[2], **d)
        print("persons", len(d["ptr"]) - 1, "records", len(d["seq"]), "candidates", len(d["codes"]), "groups", int(d["group"].max()) + 1, "households", int(d["home"].max()) + 1, "careers with two records or more", int((np.diff(d["ptr"]) >= 2).sum()))
        for y in GOALS:
            pos, person, reached = steps(d, y)
            hold = [d[f"g{y}"][p] >= 0 and d[f"g{y}"][p] in d["seq"][d["ptr"][p]:d["ptr"][p + 1]] for p in range(len(d["ptr"]) - 1)]
            before = [bool(h) and d["g" + str(y)][p] in d["seq"][d["ptr"][p]:d["ptr"][p + 1]][d["year"][d["ptr"][p]:d["ptr"][p + 1]] <= y] for p, h in enumerate(hold)]
            print(y, "goal named", int((d[f"g{y}"] >= 0).sum()), "persons with an instance", len(np.unique(person)), "instances", len(pos), "of persons who arrived", int(reached.sum()), "persons", len(np.unique(person[reached])), "held later", int(sum(hold)) - int(sum(before)))
    else:
        z_ = np.load(sys.argv[2])
        d = {k: z_[k] for k in z_.files}
        if mode == "fold":
            fold(d, Path(sys.argv[3]), int(sys.argv[4]))
        elif mode == "shuffle":
            shuffle(d, Path(sys.argv[3]), int(sys.argv[4]))
        elif mode == "look":
            look(d, Path(sys.argv[3]), sys.argv[4])
        elif mode == "engine":
            engine(d, Path(sys.argv[3]), int(sys.argv[4]))
        else:
            raise SystemExit("unknown mode " + mode)

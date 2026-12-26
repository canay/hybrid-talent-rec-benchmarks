# -*- coding: utf-8 -*-
"""Checks of stated.py. Made-up persons only, the survey is not opened.

python test_stated.py small                       careers, instances, smoothing and lists against the functions and the engine of the paper
python test_stated.py whole <folder> <a|b|c>      the whole program on made-up persons, a = every person follows the stated goal, b = goals mean nothing, c = goals tell the sex and nothing else
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stated as S  # noqa: E402


def world(persons, seed, follow, K=60, groups=6, inside=6.0, apart=False):
    """Careers of a first-order process with groups. follow is the share of persons whose steps are drawn toward the stated goal. The goals of all others are drawn in the same way and mean nothing."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), K // groups)
    go, kinds = 0.85, []
    for _ in range(2 if apart else 1):  # women and men have a process of their own when they are apart
        pop = rng.dirichlet(np.full(K, 0.6)) + 1e-3
        P0 = np.array([pop * np.exp(1.2 * rng.normal(size=K)) * np.where(g == g[i], inside, 1.0) for i in range(K)])
        np.fill_diagonal(P0, 0)
        P0 /= P0.sum(1, keepdims=True)
        kinds.append((pop, P0, S.arrivals(go * P0)))
    seq, year, ptr, goal = [], [], [0], []
    for p in range(persons):
        pop, P0, V = kinds[p % len(kinds)]
        aim = int(rng.choice(K, p=pop / pop.sum()))
        real = rng.random() < follow
        x = [int(rng.choice(K, p=pop / pop.sum()))]
        while rng.random() < go and len(x) < 25:
            w = P0[x[-1]] * (V[:, aim] ** 0.8 if real and aim not in x else 1.0)
            if real and aim not in x:
                w[aim] = P0[x[-1], aim]
            x.append(int(rng.choice(K, p=w / w.sum())))
        seq += x
        year += [1979 + k for k in range(len(x))]
        ptr.append(len(seq))
        goal.append(aim)
    home = np.repeat(np.arange(persons), 2)[:persons]  # two persons in a household
    fold = (np.random.default_rng(1).permutation(int(home.max()) + 1) % S.FOLDS)[home]
    goal = np.array(goal, np.int32)
    return {"codes": np.arange(K), "group": g, "seq": np.array(seq, np.int32), "year": np.array(year, np.int32), "ptr": np.array(ptr, np.int64), "home": home, "fold": fold, "sex": np.arange(persons) % 2 + 1 if apart else rng.integers(1, 3, persons), "late": np.random.default_rng(2).integers(0, 2, persons), "g1979": goal, "g1982": goal}


def small():
    # careers and instances of hand-made persons
    r = S.records([(1, 50, [(1979, 10), (1980, 20), (1981, 20), (1982, 10)]), (2, 90, [(1980, 30)]), (3, 95, [(1981, 40), (1982, 41), (1983, 40), (1984, 41), (1985, 41)]), (4, 10, [])])
    assert r == [(1979, 10), (1980, 20), (1980, 30), (1981, 40), (1984, 41)], r
    assert S.records([(1, 5, [(1979, 7), (1980, 8)])]) == [(1979, 7)]  # a single change in the last round is no record
    assert S.records([(1, 80, [(1980, 7)]), (2, 60, [(1980, 8)]), (3, 70, [(1979, 9)])]) == [(1979, 9), (1980, 8), (1980, 7)]  # by round, then by the first week and not by the number of the job
    d = {"seq": np.array([1, 2, 2, 3, 4, 5, 1, 2, 5, 5, 3, 1, 4], np.int32), "year": np.array([1979, 1980, 1981, 1982, 1983, 1979, 1980, 1981, 1982, 1983, 1979, 1980, 1981], np.int32), "ptr": np.array([0, 5, 10, 13], np.int64), "g1979": np.array([4, 2, -1], np.int32)}
    pos, person, reached = S.steps(d, 1979)
    assert pos.tolist() == [1, 3, 6] and person.tolist() == [0, 0, 1] and reached.tolist() == [True, True, True], (pos, person, reached)
    d["g1979"] = np.array([1, 5, 9], np.int32)
    pos, person, reached = S.steps(d, 1979)
    assert pos.tolist() == [11, 12] and not reached.any(), pos  # two goals held at the start give nothing, the third is never reached
    d["g1979"], d["year"][1] = np.array([4, -1, -1], np.int32), 1979
    assert S.steps(d, 1979)[0].tolist() == [3]  # a step in the round of the goal is no instance

    # smoothing against the functions of the paper, four levels
    rng = np.random.default_rng(3)
    K = 48
    d = world(1500, 5, 0.5, K, 4)
    groups = np.stack([np.arange(K) // 2, np.arange(K) // 4, np.arange(K) // 12, np.arange(K) // 24], 1)  # levels inside each other, as those of ISCO
    G = [groups[:, l] for l in (3, 2, 1, 0)]
    q, p = d["seq"].copy(), d["ptr"]
    again = rng.random(len(q)) < 0.15  # some records repeat the one before, as in real careers
    for t in np.flatnonzero(again):
        if t not in p:
            q[t] = q[t - 1]
    c = S.C.Counts(q, p, K, groups)
    f = S.Fit(q, p, K, G)
    near = lambda a, b, e=1e-9: float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max()) < e
    for m in (3, 30):
        assert near(f.chain(m), c.move_rows(m)) and near(f.back(m), c.chain(c.u, c.v, m))
        assert near(S.rate(f.num, f.den, G, m), S.P.goes_on(q, p, K, groups, m))
        Qn, E = S.P.evidence(q, p, K, groups, m, 10.0)
        assert near(f.new(m), Qn) and near(f.evidence(f.new(m), 10), E)
    import torch
    sys.path.insert(0, str(S.PAPER / "additions"))
    import goal_lists as L
    Pm, P1, v = f.value(3)
    T = lambda x: torch.from_numpy(np.asarray(x, np.float64))
    assert near(v, L.counted(T(P1)).numpy(), 1e-7)
    assert near(f.z(v, 10), (T(v) * L.shrunk(T(f.arrived), T(v * f.open), torch.from_numpy(groups), 10.0)).clamp(max=1.0).numpy())
    direct = np.linalg.solve(np.eye(K) - P1 * (1 - np.eye(K)[7]), P1[:, 7])  # one goal by the linear system
    assert near(v[:, 7], direct, 1e-7)
    # log score against a plain loop
    a = b = 0
    z = f.z(v, 10)
    for x in range(200):
        s = q[p[x]:p[x + 1]].tolist()
        for t in range(1, len(s)):
            if s[t] != s[t - 1]:
                b += 1
                for g in range(K):
                    if g not in s[:t + 1]:
                        y = min(max(z[s[t], g], 1e-9), 1 - 1e-6)
                        a += np.log(y) if g in s[t + 1:] else np.log1p(-y)
    e = S.log_score(q[:p[200]], p[:201], z)
    assert abs(a - e[0]) < 1e-6 * abs(a) and b == e[1]
    # persons without a record between the others change nothing
    d = world(800, 4, 0.5)
    n = np.diff(d["ptr"])
    grow = np.zeros(len(n) + 200, int)
    where = np.sort(rng.choice(len(grow), len(n), replace=False))
    grow[where] = n
    more = {"seq": d["seq"], "year": d["year"], "ptr": np.concatenate([[0], np.cumsum(grow)]).astype(np.int64), "g1979": np.full(len(grow), -1, np.int32)}
    more["g1979"][where] = d["g1979"]
    a, b = S.Fit(*S.part(d, np.ones(len(n), bool)), 60, [d["group"]]), S.Fit(*S.part(more, np.ones(len(grow), bool)), 60, [d["group"]])
    c = S.Fit(d["seq"], d["ptr"], 60, [d["group"]])  # careers with one record
    assert (n == 1).any()
    for k in ("M", "u", "v", "N1", "A1", "O1", "arrived", "open", "num", "den", "key"):
        assert np.array_equal(getattr(a, k), getattr(b, k)) and np.array_equal(getattr(a, k), getattr(c, k)), k
    x, y = S.steps(d, 1979), S.steps(more, 1979)
    assert np.array_equal(x[0], y[0]) and np.array_equal(where[x[1]], y[1]) and np.array_equal(x[2], y[2])
    # exchanged goals are the same goals inside every group of alike persons, persons without a goal keep none
    d["g1979"][:50] = -1
    s = S.alike(d, 1979)
    held = np.array([d["group"][d["seq"][a + (d["year"][a:b] <= 1979).sum() - 1]] if (d["year"][a:b] <= 1979).any() else -1 for a, b in zip(d["ptr"][:-1], d["ptr"][1:])])
    assert np.array_equal(s, 1000 * d["sex"] + 100 * d["late"] + held)
    g = S.exchanged(d, 1979, np.random.default_rng(5))
    assert (g[:50] == -1).all() and (g != d["g1979"]).mean() > 0.5
    for x in np.unique(s):
        assert np.array_equal(np.sort(g[s == x]), np.sort(d["g1979"][s == x]))
    # other careers and goals for the persons of the test fold change no table
    q = {"m": 10, "d": 10, "evidence": (10, 0.75, 0.7), "s": 10}
    one = S.tables(d, 3, q)
    e = {k: v.copy() for k, v in d.items()}
    mine = np.repeat(d["fold"] == 3, np.diff(d["ptr"]))
    e["seq"][mine] = rng.integers(0, 60, mine.sum())
    e["g1979"][d["fold"] == 3] = 5
    assert (e["seq"] != d["seq"]).any()
    two, three = S.tables(e, 3, q), S.tables(e, 4, q)
    assert all(np.array_equal(x, y) for x, y in zip(one[1:], two[1:])) and np.array_equal(one[0].key, two[0].key)
    assert not np.array_equal(S.tables(d, 4, q)[4], three[4])  # the same change is seen when these persons are in the counts
    print("small checks passed")


def whole(folder, kind):
    folder = Path(folder) / kind
    folder.mkdir(parents=True, exist_ok=True)
    d = world(5000, {"a": 17, "b": 18, "c": 19}[kind], 1.0 if kind == "a" else 0.0, 120, 12, 60.0, kind == "c")
    for k in range(S.FOLDS):
        S.fold(d, folder, k)
    S.engine(d, folder, 0)
    S.engine(d, folder, 7)
    S.SHUFFLES = 60
    for year in S.GOALS:
        S.shuffle(d, folder, year)
    S.look(d, folder, folder / "result.json")
    r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert "holds" not in r["1982"]["claims"]["N1"]
    r = r["1979"]["claims"]
    if kind == "a":
        assert r["N1"]["holds"] and r["N2"]["holds"] and r["N3"]["holds"] and r["N5"]["holds"], r
    else:
        assert not r["N2"]["holds"] and not r["N5"]["holds"] and r["N4"]["low"] <= 0 and r["N2"]["p"] > 0.02 and r["N5"]["p"] > 0.02, r
    print("whole program on made-up persons", kind, "passed")


if __name__ == "__main__":
    small() if sys.argv[1] == "small" else whole(sys.argv[2], sys.argv[3])

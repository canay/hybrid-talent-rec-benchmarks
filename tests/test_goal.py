# -*- coding: utf-8 -*-
"""Tests of the goal study on made-up careers. Every fast piece is compared with slow counting or with code written earlier by somebody else.

pytest tests/test_goal.py     (needs numba, so it runs on the machine that prepares the arrays)
"""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
import goal_lists as L  # noqa: E402
import goal_models as M  # noqa: E402
import goal_prep as P  # noqa: E402
import goal_run as R  # noqa: E402
import hcf_counts as C  # noqa: E402
import hcf_neural as N  # noqa: E402

CPU = torch.device("cpu")
K = 13
CODES = ["1111.1", "1111.2", "1112.1", "1211.1", "1211.2", "2111.1", "2111.2", "2112.1", "2211.1", "2212.1", "2212.2", "3111.1", "3112.1"]
LABELS = ["chief of data", "software developer", "manager", "baker", "nurse", "engineer", "analyst", "scientist", "teacher", "cook", "driver", "technician", "clerk"]


def make(n, seed, longest=9):
    """Careers with stays, moves and returns."""
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.full(K, 0.3), K)
    seq, ptr = [], [0]
    for _ in range(n):
        x = [int(rng.integers(K))]
        for _ in range(int(rng.integers(1, longest))):
            u = rng.random()
            x.append(x[-1] if u < 0.2 else int(rng.choice(x)) if u < 0.35 else int(rng.choice(K, p=T[x[-1]])))
        seq += x
        ptr.append(len(seq))
    return np.array(seq, np.int32), np.array(ptr, np.int64)


@pytest.fixture(scope="module")
def world():
    """Small tables in the form of goal_prep.py, small random networks, one engine."""
    from hcf_data import isco_groups

    torch.manual_seed(1)
    groups = isco_groups(CODES)
    tq, tp = make(400, 1)
    vq, vp = make(60, 2)
    Mo = C.Models(C.Counts(tq, tp, K, groups))
    sr, Q, _ = Mo.first(3)
    tr = Mo.returns(3)
    rng = np.random.default_rng(4)
    A = rng.random((K, 40)) < 0.25
    A[3] = False
    titles = [[f"skill {j} data" if j % 3 else f"skill {j}" for j in np.flatnonzero(A[i])] for i in range(K)]
    nt, nv = P.first_held(tq, tp), P.first_held(vq, vp)
    keep = np.ones(len(vp) - 1, bool)
    keep[5] = False
    pos, person, goals = P.steps_of(vq, vp, nv, keep, int(np.diff(vp).max()) - 2)
    s, r, hx, hw = P.rule_parts(vq, vp[person], pos, sr, tr, 3.0, 10.0, 0.7, int(np.diff(vp).max()))
    day = np.cumsum(rng.integers(20, 900, len(vq))).astype(np.int32)
    ev = {f"E{k}": P.evidence(tq, tp, K, groups, 3, float(k))[1].astype(np.float32) for k in P.KAPPA}
    mv = np.flatnonzero(np.append(False, tq[1:] != tq[:-1]) & ~np.isin(np.arange(len(tq)), tp[:-1]))
    arrived, held, moves = P.returns_after(tq, tp, nt, K)
    fit = {"K": K, "arrived": arrived.astype(np.float32), "open": (moves[:, None] - held).astype(np.float32), "isco": groups, "on": P.goes_on(tq, tp, K, groups, 3), "Qnew": P.evidence(tq, tp, K, groups, 3, 3.0)[0].astype(np.float32), **ev, "left": np.bincount(tq[mv - 1], minlength=K).astype(np.float32), "tq": tq, "tp": tp, "nt": nt, "vq": vq, "vp": vp, "nv": nv, "vkeep": keep, "pos": pos, "person": person, "goals": goals, "s": s, "r": r, "hx": hx, "hw": hw, "key": Mo.c.key, "Q": Q.astype(np.float32),
           "skills": np.packbits(A, axis=1), "nskills": A.shape[1], "vday": day, "later": P.later_goals(tq, tp, nt, K), **P.submitted_parts("karrierewege", tq, tp, K, groups, LABELS, titles, [""] * K)}
    nets = {"CF": M.Recurrent(K, 8, 0.0), "ARRIVAL": M.Arrival(K, 8, 0.0), "GCSL": M.GoalNet(K, 8, 0.0, True), "IRN": M.Attention(K, 8, 0.0, 2, True), "SASREC": M.Attention(K, 8, 0.0, 2, False)}
    nets["ARRIVAL"].W.data.mul_(60)
    nets["ARRIVAL"].b.data.sub_(2)
    nets["OVER"] = M.GoalNet(K, 8, 0.0, False, nets["CF"])
    nets["OVER"].out.weight.data.normal_()
    nets = {k: v.eval() for k, v in nets.items()}
    st = N.step_class()(input_size=6, hidden_size=8, output_size=6).eval()
    nets["STEP"] = (st, torch.randn(K, 6), torch.randn(K, 6), True)
    sub = L.Submitted(fit, CPU, 0.5, 0.4, 0.3)
    e = L.Engine(fit, fit, nets, CPU, 0.3, sub)
    e.evidence = (10, 0.75, 0.5)
    return {"fit": fit, "nets": nets, "e": e, "Mo": Mo, "A": A, "groups": groups, "titles": titles}


def cases(w):
    """All instances by slow search, person, place of the step, distance."""
    f = w["fit"]
    out = []
    for p in range(len(f["vp"]) - 1):
        c = f["vq"][f["vp"][p]:f["vp"][p + 1]].tolist()
        if f["vkeep"][p]:
            out += [(p, t, h, c) for t in range(1, len(c)) if c[t] != c[t - 1] for h in range(1, len(c) - t) if c[t + h] not in c[:t + h]]
    return out


# ---------------------------------------------------------------- networks and losses


def test_arrivals_and_loss():
    seq, ptr = make(60, 3)
    c = M.Careers(seq, ptr, P.first_held(seq, ptr), None, K, CPU)
    careers = [seq[a:b].tolist() for a, b in zip(ptr[:-1], ptr[1:])]
    b, u, k, y = (v.tolist() for v in M.arrivals(c.X, c.NEW))
    want = [(p, i, min(j - i, M.H) - 1, x[j]) for p, x in enumerate(careers) for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] not in x[:j]]
    assert sorted(zip(b, u, k, y)) == sorted(want)
    net = M.Arrival(K, 8, 0.0).double().eval()
    got, m = M.arrival_loss(net, c.X, c.NEW, c.LEN)
    slow = 0.0
    for x in careers:
        st = net.states(torch.tensor([x]))[0].detach()
        for i in range(len(x)):
            for z in range(M.H):
                s = net.logits(st[i][None], z)[0].detach()
                slow += float(torch.exp(s).sum()) - sum(float(s[x[j]]) for j in range(i + 1, len(x)) if x[j] not in x[:j] and min(j - i, M.H) - 1 == z)
    assert m == len(seq) and abs(float(got.detach()) - slow) < 1e-9 * abs(slow)
    base = M.arrival_base(c)
    n0 = sum(1 for _, _, z, y_ in want if z == 0 and y_ == 2)
    assert abs(float(base[0, 2]) - np.log((n0 + 0.5) / len(seq))) < 1e-6


def test_next_loss():
    seq, ptr = make(40, 5)
    c = M.Careers(seq, ptr, P.first_held(seq, ptr), None, K, CPU)
    for net in (M.Recurrent(K, 8, 0.0).double().eval(), M.Attention(K, 8, 0.0, 2, False).double().eval()):
        got, n, s, y = M.next_loss(net, c, torch.arange(len(ptr) - 1))
        slow = 0.0
        for a, b in zip(ptr[:-1], ptr[1:]):
            x = seq[a:b].tolist()
            for t in range(1, len(x)):
                h = net.states(torch.tensor([x[:t]]))[0, -1].detach()
                slow -= float(torch.log_softmax(net.logits(h[None]), 1)[0, x[t]].detach())
        assert n == len(seq) - len(ptr) + 1 and abs(float(got.detach()) - slow) < 1e-9 * slow


def test_warm_start():
    """Before the first update the goal network that starts from the CF network gives its scores for every goal, afterwards it does not."""
    seq, ptr = make(200, 9)
    tr = M.Careers(seq, ptr, P.first_held(seq, ptr), None, K, CPU)
    cf = M.Recurrent(K, 8, 0.0).eval()
    net = M.start_from(M.GoalNet(K, 8, 0.0, True), cf).eval()
    x = torch.tensor([[1, 4, 6]])
    want = cf.logits(cf.states(x)[:, -1])
    for g in (torch.tensor([2]), torch.tensor([9])):
        assert torch.allclose(net.logits(net.states(x, g)[:, -1], g), want, atol=1e-6)
    before = [p.clone() for p in cf.parameters()]
    net, rec = M.train_goal(net, tr, tr, 0.01, 4, 4, lambda r: None)
    a, b = (net.logits(net.states(x, g)[:, -1], g) for g in (torch.tensor([2]), torch.tensor([9])))
    assert not torch.allclose(a, b) and rec[-1]["train"] < rec[0]["train"] and all(torch.equal(p, q) for p, q in zip(before, cf.parameters()))


@pytest.mark.parametrize("kind", ["both", "input", "irn", "over"])
def test_goal_scores(kind):
    seq, ptr = make(50, 6)
    c = M.Careers(seq, ptr, P.first_held(seq, ptr), None, K, CPU)
    cf = M.Recurrent(K, 8, 0.0).double().eval()
    net = {"both": lambda: M.GoalNet(K, 8, 0.0, True), "input": lambda: M.GoalNet(K, 8, 0.0, False), "irn": lambda: M.Attention(K, 8, 0.0, 2, True), "over": lambda: M.GoalNet(K, 8, 0.0, True, cf)}[kind]().double().eval()
    if kind == "over":
        net.out.weight.data.normal_()
    if kind == "irn":
        net.weight.data.fill_(0.7)
    p, t = M.goal_places(c, False)
    s, y = M.goal_scores(net, c.X, p, t)
    got = {}
    want = []
    for q in range(len(ptr) - 1):
        x = seq[ptr[q]:ptr[q + 1]].tolist()
        for k in range(1, len(x)):
            if x[k] != x[k - 1]:
                for h in range(1, len(x) - k):
                    if x[k + h] not in x[:k + h]:
                        g = torch.tensor([x[k + h]])
                        st = net.states(torch.tensor([x[:k]]), g)[0, -1].detach()
                        z = net.logits(st[None], g)[0].detach().clone()
                        if kind == "over":
                            z = z + torch.log_softmax(cf.logits(cf.states(torch.tensor([x[:k]]))[0, -1:]), 1)[0].detach()
                        z[x[k - 1]] = z[x[k + h]] = M.NO
                        want.append((x[k], z))
    assert len(want) == len(y)
    a = torch.stack([z for _, z in want])
    # same rows in another order
    key = lambda m, v: sorted((int(j), [round(float(q), 7) for q in r]) for j, r in zip(v, m))
    assert key(a, [j for j, _ in want]) == key(s.detach(), y)


def test_every_network_learns():
    """One short training of each form lowers its loss, moves its weights and leaves the frozen network alone."""
    seq, ptr = make(300, 8)
    tr = M.Careers(seq, ptr, P.first_held(seq, ptr), None, K, CPU)
    cf = M.Recurrent(K, 8, 0.0).eval()
    frozen = [p.clone() for p in cf.parameters()]
    for net, work in ((M.Recurrent(K, 8, 0.1), M.train_next), (M.Attention(K, 8, 0.1, 1, False), M.train_next), (M.Arrival(K, 8, 0.1, M.arrival_base(tr)), M.train_arrival), (M.GoalNet(K, 8, 0.1, True), M.train_goal),
                      (M.GoalNet(K, 8, 0.1, False), M.train_goal), (M.Attention(K, 8, 0.1, 1, True), M.train_goal), (M.GoalNet(K, 8, 0.1, True, cf), M.train_goal)):
        before = {k: v.clone() for k, v in net.state_dict().items()}
        net, rec = work(net, tr, tr, 0.01, 6, 6, lambda x: None)
        assert rec[-1]["train"] < rec[0]["train"] - 1e-3, (type(net), rec)
        same = [k for k, v in net.state_dict().items() if torch.equal(v, before[k])]
        assert not same, (type(net), same)
    assert all(torch.equal(a, b) for a, b in zip(frozen, cf.parameters()))


def test_attention_sees_no_later_record():
    for net, g in ((M.Attention(K, 8, 0.0, 2, True).eval(), torch.tensor([4])), (M.Attention(K, 8, 0.0, 2, False).eval(), None)):
        x = torch.randint(0, K, (1, 7))
        z = x.clone()
        z[0, 5:] = (z[0, 5:] + 1) % K
        a, b = (net.states(v, g) if g is not None else net.states(v) for v in (x, z))
        assert torch.allclose(a[0, :5], b[0, :5], atol=1e-6) and not torch.allclose(a[0, 5:], b[0, 5:])
    a = net  # the objective reaches every record
    net = M.Attention(K, 8, 0.0, 1, True).eval()
    assert not torch.allclose(net.states(x, torch.tensor([1]))[0, 0], net.states(x, torch.tensor([2]))[0, 0])


# ---------------------------------------------------------------- engine


def test_returns_after(world):
    """Later first arrivals and open goals of every real move, by plain loops."""
    f = world["fit"]
    a, n = np.zeros((K, K)), np.zeros((K, K))
    for p, q in zip(f["tp"][:-1], f["tp"][1:]):
        c = f["tq"][p:q].tolist()
        for t in range(1, len(c)):
            if c[t] != c[t - 1]:
                for g in range(K):
                    if g not in c[:t + 1]:
                        n[c[t], g] += 1
                        a[c[t], g] += g in c[t + 1:]
    assert (f["arrived"] == a).all() and (f["open"] == n).all() and a.sum() > 100 and (a <= n).all()


def slow_evidence(w):
    """Evidence table and rows of first moves by plain loops over the training careers."""
    f = w["fit"]
    N_, A_, O_ = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K))
    for a, b in zip(f["tp"][:-1], f["tp"][1:]):
        c = f["tq"][a:b].tolist()
        for t in range(1, len(c)):
            if c[t] != c[t - 1] and c[t] not in c[:t]:
                N_[c[t - 1], c[t]] += 1
                for x in set(c[:t - 1]) - {c[t - 1]}:
                    A_[x, c[t - 1]] += 1
                    O_[x, c[t]] += 1
    return N_, A_, O_


def test_evidence_tables(world):
    f, g = world["fit"], world["groups"]
    N_, A_, O_ = P.first_moves(f["tq"], f["tp"], K)
    a, b, c = slow_evidence(world)
    assert (N_ == a).all() and (A_ == b).all() and (O_ == c).all()
    Q, T = P.evidence(f["tq"], f["tp"], K, g, 3, 10.0)
    assert np.allclose(Q.sum(1), 1)
    X = A_ @ Q
    up = np.ones((K, K))
    for lev in (3, 2, 1, 0):
        new = np.empty((K, K))
        for e in range(K):
            for j in range(K):
                m = np.ix_(g[:, lev] == g[e, lev], g[:, lev] == g[j, lev])
                new[e, j] = (O_[m].sum() + 10 * up[e, j]) / (X[m].sum() + 10)
        up = new
    assert np.allclose(T, np.log((O_ + 10 * up) / (X + 10)))
    # chance that another real move follows, without smoothing it is the plain share
    on = P.goes_on(f["tq"], f["tp"], K, g, 1e-9)
    num, den = np.zeros(K), np.zeros(K)
    for a, b in zip(f["tp"][:-1], f["tp"][1:]):
        c = f["tq"][a:b].tolist()
        at = [t for t in range(1, len(c)) if c[t] != c[t - 1]]
        for t in at:
            den[c[t]] += 1
            num[c[t]] += t != at[-1]
    assert np.allclose(on[den > 0], (num / np.maximum(den, 1))[den > 0], atol=1e-6) and ((world["fit"]["on"] > 0) & (world["fit"]["on"] < 1)).all()


def test_engine_against_slow_code(world):
    w, e, f, nets = world, world["e"], world["fit"], world["nets"]
    e.strengths(3, 30)
    names = ["p:CF", "p:COUNT", "p:RULE", "p:GRU", "p:CHAIN", "p:POP", "p:SASREC", "p:STEP", "p:SUB", "x:COUNT:cs:1.0", "x:COUNT:cu:0.75", "x:COUNT:p2:0.5", "x:COUNT:p3:0.35", "x:COUNT:mc:0.5", "x:COUNT:on:1.0", "x:COUNT:sum:0.5", "x:COUNT:p1:0.5", "x:COUNT:c1:0.5", "x:COUNT:path:0.75", "x:COUNT:g1:0.75", "x:CF:z:1.0", "x:CF:n1:1.0", "x:CF:b1:0.75", "x:CF:an:1.0",
             "x:CF:ms:1.0", "x:SASREC:cs:0.75", "s:COUNT:2", "r:6", "n:GCSL", "n:IRN", "n:OVER", "n:OVERMIX", "t:COUNT:cs:0.5:0.1:2", "t:COUNT:cs:0.571:0.2:1", "t:CF:ms:0.667:0.1:2"]
    got = e.run(names, props=["t:COUNT:cs:0.5:0.1:2", "p:COUNT"], size=7, ties="p:COUNT")
    want = cases(w)
    where = {(int(f["person"][r]), int(f["pos"][r] - f["vp"][f["person"][r]]), int(d)): i for i, (r, d) in enumerate(zip(got["row"], got["dist"]))}
    assert len(where) == len(want) == len(got["row"])
    A, sizes = w["A"].astype(float), np.maximum(w["A"].sum(1), 1)
    cf, ar = nets["CF"], nets["ARRIVAL"]
    Pm = f["Q"].astype(float).copy()
    np.fill_diagonal(Pm, 0)
    Pm /= Pm.sum(1, keepdims=True)
    P1 = f["on"][:, None] * Pm
    val = np.zeros((K, K))
    for g in range(K):  # the linear equation of the recursion, solved exactly
        T = P1.copy()
        T[:, g] = 0
        val[:, g] = np.linalg.solve(np.eye(K) - T, P1[:, g])
    assert (val < 1).all() and (val > 0).all()
    plain, off = val, 1 - np.eye(K)
    two = P1 + P1 @ (P1 * off)
    three = P1 + P1 @ (two * off)
    # the correction by observed arrivals, group by group
    O_, N_, gr = f["arrived"].astype(float), f["open"].astype(float), f["isco"]

    def ratio(X, s):
        up = np.ones((K, K))
        for lev in (3, 2, 1, 0):
            up = np.array([[(O_[np.ix_(gr[:, lev] == gr[i, lev], gr[:, lev] == gr[j, lev])].sum() + s * up[i, j]) / (X[np.ix_(gr[:, lev] == gr[i, lev], gr[:, lev] == gr[j, lev])].sum() + s) for j in range(K)] for i in range(K)])
        return (O_ + s * up) / (X + s)

    val = np.minimum(1, plain * ratio(plain * N_, 3))
    freq = O_.sum(0) / N_.sum(0)
    direct = np.minimum(1, freq * ratio(freq * N_, 30))
    assert np.allclose(e.cu.numpy(), plain, atol=1e-6) and np.allclose(e.cs.numpy(), val, atol=1e-6) and np.allclose(e.mc.numpy(), direct, atol=1e-6) and np.abs(val - plain).max() > 0.02
    way = P1.copy()
    for _ in range(4):
        way = np.maximum(way, (P1[:, :, None] * way[None]).max(1))
    lnp = lambda net, h: torch.log_softmax(net.logits(net.states(torch.tensor([h]))[0, -1:]), 1)[0].detach().double().numpy()
    ln = lambda v: np.log(np.maximum(v, 1e-9))  # a chance below one in a billion counts as one in a billion
    clip = lambda v: np.clip((ln(v) + np.log(1e6)) / np.log(1e6), 0, 1)
    for p, t, d, c in want[::3]:
        h, g, y, i = c[:t], c[t + d], c[t], where[(p, t, d)]
        rule = w["Mo"].distribution("T7", h, m=3, a=3, d=10, b=0.7)
        # the counted branch, evidence of earlier occupations by hand, latest first
        past = [x for k, x in enumerate(h[:-1][::-1]) if x != h[-1] and x not in h[:-1][::-1][:k]]
        new = [j for j in range(K) if j not in h]
        row = np.array([f["Qnew"][h[-1], j] * np.exp(sum(0.75 * 0.5 ** k * f["E10"][x, j] for k, x in enumerate(past))) if j in new else 0.0 for j in range(K)])
        count = rule.copy()
        if new:
            count[new] = row[new] / row.sum() * rule[new].sum()
        gru = np.exp(lnp(cf, h))
        # every likelihood is given that the person moves
        rule, count, gru = (v / (1 - v[h[-1]]) for v in (rule, count, gru))
        mix = 0.3 * count + 0.7 * gru
        z, g1, n1, an = (np.zeros(K) for _ in range(4))
        for j in range(K):
            g1[j] = np.exp(lnp(cf, h + [j])[g])
            st = ar.states(torch.tensor([h + [j]]))[0, -1:]
            r = [float(torch.exp(ar.logits(st, q))[0, g].detach()) for q in range(4)]
            z[j], n1[j], an[j] = g1[j] + sum(r[1:]), r[0], sum(r)
        S = np.array([(A[j] * A[g]).sum() / sizes[g] for j in range(K)])
        gt, ht = torch.tensor([g]), torch.tensor([h])
        near = torch.nn.functional.normalize(cf.emb.weight[:K], dim=1).detach().numpy()
        near = near @ near[g]
        free = [j for j in range(K) if j not in (g, h[-1])]
        re = ln(mix).copy()
        for j in sorted(free, key=lambda j: -mix[j])[:6]:
            re[j] = 1e3 + near[j]

        def top(w1, w3, order_, lik, v_):
            q = np.array([(1 - w3) * w1, (1 - w3) * (1 - w1), w3])[:, None]
            v = q * np.stack([clip(lik), clip(v_), S])
            u = q - v
            return v.sum(0) if order_ == 1 else np.sqrt((v ** 2).sum(0)) / (np.sqrt((v ** 2).sum(0)) + np.sqrt((u ** 2).sum(0)))

        sas = np.exp(lnp(nets["SASREC"], h))
        sas = sas / (1 - sas[h[-1]])
        chain = f["Q"][h[-1]].astype(float) / (1 - f["Q"][h[-1], h[-1]])
        ms = np.sqrt(np.maximum(val[:, g], 1e-9) * np.maximum(z, 1e-9))
        slow = {"x:COUNT:cu:0.75": ln(count) + 0.75 * ln(plain[:, g]), "x:COUNT:p2:0.5": ln(count) + 0.5 * ln(two[:, g]), "x:COUNT:p3:0.35": ln(count) + 0.35 * ln(three[:, g]), "x:COUNT:mc:0.5": ln(count) + 0.5 * ln(direct[:, g]),
                "x:COUNT:on:1.0": ln(count) + ln(f["on"]), "x:COUNT:sum:0.5": ln(count) + 0.5 * ln(val.sum(1)), "p:CF": ln(mix), "p:COUNT": ln(count), "p:RULE": ln(rule), "p:GRU": ln(gru), "p:CHAIN": ln(chain), "p:POP": -f["key"].astype(float), "p:SASREC": ln(sas), "x:COUNT:cs:1.0": ln(count) + ln(val[:, g]),
                "x:COUNT:p1:0.5": ln(count) + 0.5 * ln(P1[:, g]), "x:COUNT:c1:0.5": ln(count) + 0.5 * ln(Pm[:, g]), "x:COUNT:path:0.75": ln(count) + 0.75 * ln(way[:, g]), "x:COUNT:g1:0.75": ln(count) + 0.75 * ln(g1), "x:CF:z:1.0": ln(mix) + ln(z),
                "x:CF:n1:1.0": ln(mix) + ln(n1), "x:CF:b1:0.75": ln(mix) + 0.75 * ln(0.5 * (g1 + n1)), "x:CF:an:1.0": ln(mix) + ln(an), "x:CF:ms:1.0": ln(mix) + ln(ms), "x:SASREC:cs:0.75": ln(sas) + 0.75 * ln(val[:, g]), "s:COUNT:2": ln(count) + 2 * S,
                "r:6": re, "n:GCSL": nets["GCSL"].logits(nets["GCSL"].states(ht, gt)[:, -1], gt)[0].detach().double().numpy(), "n:IRN": nets["IRN"].logits(nets["IRN"].states(ht, gt)[:, -1], gt)[0].detach().double().numpy(),
                "t:COUNT:cs:0.5:0.1:2": top(0.5, 0.1, 2, count, val[:, g]), "t:COUNT:cs:0.571:0.2:1": top(0.571, 0.2, 1, count, val[:, g]), "t:CF:ms:0.667:0.1:2": top(0.667, 0.1, 2, mix, ms)}
        slow["n:OVER"] = nets["OVER"].logits(nets["OVER"].states(ht, gt)[:, -1], gt)[0].detach().double().numpy() + ln(gru)
        slow["n:OVERMIX"] = slow["n:OVER"] - ln(gru) + ln(mix)
        for n, s in slow.items():
            lo = 1 + sum(s[j] > s[y] + 1e-5 * max(1, abs(s[y])) for j in free)
            hi = 1 + sum(s[j] > s[y] - 1e-5 * max(1, abs(s[y])) for j in free if j != y)
            r = int(got["ranks"][names.index(n), i])
            assert lo <= r <= hi, (n, p, t, d, r, lo, hi)
        for n in got["loglik_names"].tolist():
            if n in slow:
                q = slow[n][y] - np.log(np.exp(slow[n][free]).sum())
                assert abs(q - got["loglik"][got["loglik_names"].tolist().index(n), i]) < 2e-3, (n, q)
        s = slow["p:COUNT"]
        assert got["ties"][0, i] <= got["ranks"][names.index("p:COUNT"), i] <= got["ties"][0, i] + got["ties"][1, i]
        assert got["ties"][1, i] <= sum(abs(s[j] - s[y]) < 1e-5 * max(1, abs(s[y])) for j in free if j != y)
        five = sorted(free, key=lambda j: -slow["t:COUNT:cs:0.5:0.1:2"][j])[:5]
        k = got["skill_names"].tolist().index("t:COUNT:cs:0.5:0.1:2")
        assert abs(S[five].mean() - got["skills_step"][k, i]) < 1e-5
        assert abs((A[five].max(0) * A[g]).sum() / sizes[g] - got["skills"][k, i]) < 1e-5  # what the five steps cover together


def test_forecast_against_slow_code(world):
    """Log score, expected and observed arrivals after every real move, for the occupations not held up to the step."""
    e, f = world["e"], world["fit"]
    e.strengths(10, 10)
    usual = e.frequency()
    score, bins, seen = e.forecast({"cs": (e.cs, "step"), "usual": (usual, "left"), "one": (e.one_move_scaled(), "step")}, size=17)
    N_, want = f["later"].astype(float), {"cs": [], "usual": []}
    us = (N_ + 20 * N_.sum(0) / N_.sum()) / (N_.sum(1, keepdims=True) + 20) * N_.sum(1, keepdims=True) / np.maximum(f["left"], 1)[:, None]
    assert np.allclose(usual.numpy(), us, atol=1e-6)
    ex = ob = 0.0
    for r in range(len(e.pos)):
        a, b, t = f["vp"][f["person"][r]], f["vp"][f["person"][r] + 1], f["pos"][r]
        c = f["vq"]
        past, later = set(c[a:t + 1].tolist()), set(c[t + 1:b].tolist())
        for k, row in (("cs", e.cs.numpy()[c[t]]), ("usual", us[c[t - 1]])):
            v = np.clip(row.astype(float), 1e-9, 1 - 1e-6)
            want[k].append(sum(np.log(v[g]) if g in later else np.log1p(-v[g]) for g in range(K) if g not in past))
        ex, ob = ex + sum(float(e.cs[c[t], g]) for g in range(K) if g not in past), ob + len(later - past)
    for k, v in want.items():
        assert np.allclose(score[k], v, atol=2e-4), k
    assert abs(bins["cs"][1].sum() - ex) < 1e-3 * ex and bins["cs"][2].sum() == ob == seen.sum() and bins["cs"][0].sum() == bins["usual"][0].sum()
    O_, T_ = f["arrived"].sum(), float((e.one_move_scaled().double() * e.N).sum())
    assert abs(O_ - T_) < 1e-3 * O_  # the scaled look gives the training careers their number of arrivals


def test_mixture_weight(world):
    """The weight found by the engine is the maximum of the likelihood of the real moves."""
    e, f, w = world["e"], world["fit"], world
    got = R.mixture(e)
    a, b = [], []
    for r in range(len(e.pos)):
        x = f["vq"][f["vp"][f["person"][r]]: f["pos"][r]].tolist()
        y = int(f["vq"][f["pos"][r]])
        c = e.rule(torch.tensor([r]), torch.tensor([x[-1]]), e.evidence)[0]
        g = torch.softmax(w["nets"]["CF"].logits(w["nets"]["CF"].states(torch.tensor([x]))[0, -1:]), 1)[0].detach()
        a.append(float(c[y] / (1 - c[x[-1]])))
        b.append(float(g[y] / (1 - g[x[-1]])))
    a, b = np.array(a), np.array(b)
    grid = np.linspace(0, 1, 1001)
    best = grid[np.argmax([np.log(np.maximum(c * a + (1 - c) * b, 1e-300)).sum() for c in grid])]
    assert abs(got - best) < 2e-3


def test_step_reads_the_same_history_as_its_training(world):
    e, f, nets = world["e"], world["fit"], world["nets"]
    net, hist, cand, _ = nets["STEP"]
    import types

    src = types.SimpleNamespace(seq=lambda s: (f["vq"], f["vp"]), a={"val_day": f["vday"], "val_edu": np.zeros(len(f["vp"]) - 1, np.int8)})
    data = N.StepData(src, "val", "equation3", False)
    at = {int(p): i for i, p in enumerate(data.pos)}
    rows = torch.arange(len(e.pos))
    got = e.step_model(rows)
    ix = np.array([at[int(p)] for p in e.pos])
    job, t, mask, edu, _ = data.batch(ix)
    want = torch.log_softmax(net.compute_similarity_logits(net(hist[job] * mask[..., None], timespans=t, mask=mask, degree=edu), cand), 1)
    assert torch.allclose(got, want, atol=1e-5)


def test_best_path_of_the_network(world):
    e, nets = world["e"], world["nets"]
    cf = nets["CF"]
    h, items, goals = [1, 4], torch.arange(K)[None], torch.tensor([[2, 7]])
    s = cf.states(torch.tensor([h]))[:, -1]
    got = e.beam(s, items, goals, width=K, hops=2)[0].detach()
    lnp = lambda x: torch.log_softmax(cf.logits(cf.states(torch.tensor([x]))[0, -1:]), 1)[0].detach()
    for j in range(K):
        for a, g in enumerate((2, 7)):
            best = max([float(lnp(h + [j])[g])] + [float(lnp(h + [j])[m] + lnp(h + [j, m])[g]) for m in range(K)])
            assert abs(best - float(got[j, a])) < 1e-4
    # three hops with a beam of four, the same beam by hand
    got = e.beam(s, items, goals, width=4, hops=3)[0].detach()
    for j in (0, 5, 12):
        p = lnp(h + [j])
        first = sorted(range(K), key=lambda m: -float(p[m]))[:4]
        two = [(float(p[m] + lnp(h + [j, m])[q]), [m, q]) for m in first for q in range(K)]
        for a, g in enumerate((2, 7)):
            best = max([float(p[g])] + [float(p[m] + lnp(h + [j, m])[g]) for m in first] + [v + float(lnp(h + [j] + q)[g]) for v, q in sorted(two, key=lambda x: -x[0])[:4]])
            assert abs(best - float(got[j, a])) < 1e-4


def test_ties_and_masks(world):
    e = world["e"]
    o = {"mask": torch.zeros(2, K, dtype=torch.bool), "y": torch.tensor([3, 3])}
    o["mask"][:, 5] = True
    s = torch.zeros(2, K)
    s[1, 5] = 9.0
    before = int((e.key < e.key[3]).sum())
    allowed = before - int(e.key[5] < e.key[3])
    assert e.ranks(s, o).tolist() == [1 + allowed, 1 + allowed]


# ---------------------------------------------------------------- control reading


def test_product_is_the_law_of_careers_that_arrive():
    """A chain that ends by chance. The share of a step among all pairs of a real step and a later new occupation g equals p z, and z solves the linear equation."""
    rng = np.random.default_rng(3)
    n = 5
    T = rng.dirichlet(np.ones(n), n)
    np.fill_diagonal(T, 0)
    T = 0.85 * T / T.sum(1, keepdims=True)  # the rest is the end of the record
    z = np.zeros((n, n))
    for g in range(n):
        off = [i for i in range(n) if i != g]
        z[off, g] = np.linalg.solve(np.eye(n - 1) - T[np.ix_(off, off)], T[off, g])
    cnt = np.zeros((n, n, n))
    for _ in range(60000):
        x = [int(rng.integers(n))]
        while True:
            u = rng.random()
            c = np.cumsum(T[x[-1]])
            if u >= c[-1]:
                break
            x.append(int(np.searchsorted(c, u, side="right")))
        # first step of the career only, so that the state is the occupation held
        if len(x) > 2:
            for h in range(2, len(x)):
                if x[h] not in x[:h]:
                    cnt[x[0], x[1], x[h]] += 1
    for i, g in itertools.permutations(range(n), 2):
        js = [j for j in range(n) if j not in (i, g)]
        want = np.array([T[i, j] * z[j, g] for j in js])
        got = cnt[i, js, g]
        se = np.sqrt(want / want.sum() * (1 - want / want.sum()) / got.sum())
        assert (np.abs(got / got.sum() - want / want.sum()) < 4.5 * se).all(), (i, g)


# ---------------------------------------------------------------- the submitted model


def test_submitted_model_against_its_own_code(world):
    f = world["fit"]
    spec = importlib.util.spec_from_file_location("old", ROOT / "earlier_form/src/train_eval_talent_hybrid.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules["old"] = old
    spec.loader.exec_module(old)
    ids = list(range(K))
    at = {i: i for i in ids}
    train = {f"t{p}": f["tq"][a:b].tolist() for p, (a, b) in enumerate(zip(f["tp"][:-1], f["tp"][1:]))}
    pop = old.build_popularity(train, ids, at)
    sub = L.Submitted(f, CPU, 0.5, 0.4, 0.3)
    assert np.allclose(sub.pop.numpy(), pop, atol=1e-6)
    some = {k: v for k, v in list(train.items())[:40]}
    x = torch.full((40, max(len(v) for v in some.values())), K)
    for i, v in enumerate(some.values()):
        x[i, :len(v)] = torch.tensor(v)
    last = torch.tensor([len(v) - 1 for v in some.values()])
    held = x[torch.arange(40), last]
    cf, rl, u = sub.branches(x, last, held)
    # transition branch, all careers build the table, forty are scored
    want = old.transition_cf_scores(train, list(some), ids, at, pop)
    assert np.allclose(cf.numpy(), np.stack([want[k] for k in some]), atol=2e-4)
    X = f["sub_criteria"]
    F = np.stack([old.normalize_array(X[:, c]) for c in range(6)], 1)
    assert np.allclose(sub.crit.numpy(), F, atol=1e-6)
    wu, wg = old.build_user_topsis_weights(some, list(some), at, F), old.compute_entropy_weights(F)
    assert np.allclose(u.numpy(), np.stack([wu[k] for k in some]), atol=1e-4) and np.allclose(sub.wg.numpy(), wg, atol=1e-5)
    t = old.normalize_score_map(old.topsis_scores(F, list(some), wu, wg, 0.5))
    assert np.allclose(sub.closeness(u, 0.5).numpy(), np.stack([t[k] for k in some]), atol=2e-3)
    # family branch with the table of our own run of the bandit
    Q = f["sub_Q"]
    Q = (Q - Q.min(1, keepdims=True)) / (Q.max(1, keepdims=True) - Q.min(1, keepdims=True) + 1e-12)
    fam = f["sub_family"]
    for i, v in enumerate(some.values()):
        r = np.arange(1, len(v) + 1) / np.arange(1, len(v) + 1).sum()
        bias = np.zeros(len(Q))
        for a, b in zip(r, v):
            bias[fam[b]] += a
        fv = 0.7 * Q[fam[v[-1]]] + 0.3 * old.normalize_array(bias)
        assert np.allclose(rl[i].numpy(), old.normalize_array(0.75 * fv[fam] + 0.25 * pop), atol=1e-4)


def script(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, ROOT / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_word_proxies_against_the_submitted_scripts():
    """Breadth, density, innovation and level for both sources, with the functions of the submitted code."""
    texts = ["Data analysts import, inspect and clean collections of data with software for the cloud.", "Bakers make bread. They work with ovens from early in the morning.", "", "Chief ICT security officers protect company networks and mobile systems."]
    labels = ["data analyst", "baker", "lead architect", "chief ICT security officer"]
    skills_ = [["use databases", "statistics", "cloud technologies"], ["bake goods"], [], ["cyber security", "lead a team", "robotics"]]
    j, k = script("earlier_form/src/prepare_jobhop_benchmark.py"), script("data/get_karrierewege.py")
    a, b = P.word_proxies("jobhop", labels, skills_, texts), P.word_proxies("karrierewege", labels, skills_, texts)
    for i, (lab, s, d) in enumerate(zip(labels, skills_, texts)):
        assert np.allclose(a[i], [j.proxy_skill_count(d), j.digital_skill_density(lab, d), j.innovation_score(lab, d), j.role_level_score(lab)]), lab
        assert np.allclose(b[i], [len(s), k.digital_skill_density(s), k.innovation_score(lab, s), k.role_level_score(lab)]), lab


def test_family_bandit_follows_the_rates():
    """The table of the submitted bandit moves toward one for a family that always follows and toward the negative reward for one that never does."""
    seq = np.array([0, 1] * 50, np.int32)
    ptr = np.arange(0, 101, 2).astype(np.int64)
    Q = P.family_bandit(seq, ptr, np.array([0, 1, 2, 3], np.int32), 4, 0.2, -0.2, 2, 30, 1)
    assert Q[0, 1] > 0.99 and abs(Q[0, 2] + 0.2) < 1e-6 and (Q[1:] == 0).all()


# ---------------------------------------------------------------- placebo, choice, look forward


def test_foreign_goals(world):
    e, f = world["e"], world["fit"]
    g, wide = R.foreign_goals(f, f["goals"], e.X.numpy(), f["person"], e.t.numpy())
    assert ((g >= 0) == (f["goals"] >= 0)).all()
    freq = f["later"].sum(0)
    r, c = np.nonzero(g >= 0)
    cut = np.quantile(freq[f["goals"][r, c]], np.arange(0.1, 1, 0.1))
    assert (np.digitize(freq[g[r, c]], cut) != np.digitize(freq[f["goals"][r, c]], cut)).sum() <= wide < len(r)  # a tenth holds one or two occupations in this small world
    for i, j in zip(r, c):
        past = f["vq"][f["vp"][f["person"][i]]: f["pos"][i] + 1].tolist()
        assert g[i, j] not in past and g[i, j] not in f["goals"][i].tolist()


def test_near_goals(world):
    """Goals of the second placebo come from careers that left the same occupation, are never held before and never true, and follow the counts."""
    e, f = world["e"], world["fit"]
    X, t = e.X.numpy(), e.t.numpy()
    drawn = [R.near_goals(f, f["goals"], X, f["person"], t, seed=s) for s in range(40)]
    r, c = np.nonzero(f["goals"] >= 0)
    for g, wide in drawn:
        assert ((g >= 0) == (f["goals"] >= 0)).all() and 0 <= wide < 0.2 * len(r)
    g = drawn[0][0]
    for i, j in zip(r, c):
        past = f["vq"][f["vp"][f["person"][i]]: f["pos"][i] + 1].tolist()
        assert g[i, j] not in past and g[i, j] not in f["goals"][i].tolist()
    i, j = r[0], c[0]
    w = f["later"][X[f["person"][i], t[i] - 1]].astype(float)
    w[X[f["person"][i], : t[i] + 1]] = 0
    w[f["goals"][i][f["goals"][i] >= 0]] = 0
    many = np.bincount([R.near_goals(f, f["goals"], X, f["person"], t, seed=1000 + s)[0][i, j] for s in range(60)], minlength=K)
    assert w.sum() > 0 and many[w == 0].sum() == 0 and abs(many / 60 - w / w.sum()).max() < 0.35


def test_look_forward_agrees_with_the_engine(world):
    """For goals that were reached, the list of the look forward holds the step exactly when the engine ranks it among the first five."""
    e, f = world["e"], world["fit"]
    q = {"method": "t:COUNT:cs:0.5:0.1:2", "method_one_move": "t:COUNT:p1:0.571:0.1:2", "product_one_move": "x:COUNT:c1:0.75", "product": "x:COUNT:cs:1.0"}

    class Quiet:
        say = staticmethod(lambda *a: None)

    meta, out = R.forward_look(e, f, f, q, Quiet, number=10 ** 6)
    rk = e.run(["p:COUNT" if n == "blind" else n for n in meta["names"]])
    N_ = f["later"]
    q0 = N_.sum(0) / N_.sum()
    us = (N_ + 20 * q0) / (N_.sum(1, keepdims=True) + 20)
    base = np.zeros(len(e.pos))
    arr = np.zeros((len(e.pos), 5))
    for r, d, k in zip(rk["row"], rk["dist"], rk["ranks"].T):
        past = f["vq"][f["vp"][f["person"][r]]: f["pos"][r]]
        w = us[f["vq"][f["pos"][r] - 1]].copy()
        w[np.unique(past)] = 0
        w[f["vq"][f["pos"][r]]] = 0
        w /= w.sum()
        g = f["goals"][r, d - 1]
        base[r] += w[g]
        arr[r] += w[g] * (k <= 5)
    assert np.allclose(out["base"], base, atol=1e-5)
    assert np.allclose(out["arrive"], arr, atol=1e-5)
    assert (out["follow"] <= 1 + 1e-6).all() and (out["follow"] >= out["arrive"] - 1e-6).all()
    reached = sum(len(set(f["goals"][r][f["goals"][r] >= 0])) for r in range(len(e.pos)))
    assert e.forecast({"cs": (e.cs, "step")})[2].sum() == reached


def test_choices(tmp_path, monkeypatch):
    """One rule for all choices. The largest skill weight that costs at most 0.3 point against the product on both sources, the best exponent for each value."""
    monkeypatch.setattr(R, "OUT", tmp_path)
    loss = {"jobhop": {"2": {0.08: 0.2, 0.1: 0.24, 0.12: 0.9, 0.16: 0.1}, "1": {0.08: 0.31, 0.1: 0.5}}, "karrierewege": {"2": {0.08: 0.29, 0.1: 0.4, 0.12: 0.2, 0.14: 0.5, 0.16: 0.5}, "1": {0.06: 0.29, 0.08: 0.1, 0.1: 0.5}}}
    for s in R.SOURCES:
        n = 20000
        ranks = np.full((len(R.LOOK), n), 9, np.int16)
        for i, w in enumerate(R.LOOK):
            k = w.split(":")
            hr = 20.0
            if w.startswith("x:COUNT:cs"):
                hr = {"0.25": 20.5, "0.35": 20.7, "0.5": 21.0, "0.75": 22.0, "1.0": 21.5}[k[3]]
            if w.startswith("t:COUNT:cs"):
                hr = 22.0 - loss[s][k[5]].get(float(k[4]), 0.0) - (0.0 if k[3] == "0.571" else 0.2)
            if w == "n:OVER":
                hr = 23.0
            if w == "x:COUNT:on:0.35":
                hr = 20.3
            if w == "x:COUNT:c1:0.5":
                hr = 21.2
            ranks[i, : int(round(n * hr / 100))] = 1
        prob = [w for w in R.LOOK if L.Engine._prob(w)]
        N.write_unit(tmp_path / f"look/{s}.npz", {"mix": 0.2, "evidence": [10, 0.75, 0.5], "strength": [10, 30], "forecast": {}, "submitted": [0.5, 0.4, 0.3], "settings": {}}, names=np.array(R.LOOK), ranks=ranks, loglik_names=np.array(prob), loglik=np.zeros((len(prob), 3)),
                     skill_names=np.array(["p:COUNT"]), skill_mean=np.array([0.1]))
    c = R.do_choose(None, None)
    q = c["sources"]["jobhop"]
    assert c["skill_weight"]["topsis"] == 0.08 and q["method"] == "t:COUNT:cs:0.571:0.08:2" and q["product"] == "x:COUNT:cs:0.75" and q["product_one_move"] == "x:COUNT:c1:0.5"
    assert c["skill_weight"]["sum"] == 0.06 and q["sum"] == "t:COUNT:cs:0.571:0.06:1" and q["best_network"] == "n:OVER" and q["goal_free"] == "x:COUNT:on:0.35" and q["strength"] == [10, 30]
    lists = R.test_lists(q)
    assert len(lists) == len(set(lists)) and "p:SUB" in lists and q["method_one_move"] in lists and q["network_beam"] in lists
    assert c["skill_weight_rule_met"] == {"COUNT:cs:2": True, "COUNT:cs:1": True, "CF:ms:2": True}
    assert not L.Engine._prob("x:CF:beam:1.0") and L.Engine._prob("x:CF:ms:1.0")

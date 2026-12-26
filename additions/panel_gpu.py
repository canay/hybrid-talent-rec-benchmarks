# -*- coding: utf-8 -*-
"""Estimates that were added after the test, the part that works on every candidate. Counted lists only, no network. Estimates, no test.

python panel_gpu.py choose <arrays> <choose.json> <chosen.json>                       validation careers, what the new lists have to choose
python panel_gpu.py lists <arrays> <choose.json> <chosen.json> <source> <out.npz>     test careers, ranks and what the five steps rest on, forecast split by evidence
python panel_gpu.py balance <arrays> <choose.json> <source> <out.npz> [moves]         test careers, second look over the balance of both chances
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import goal_lists as L  # noqa: E402

SOURCES = ("jobhop", "karrierewege")
POWER, SHARE = (0.25, 0.35, 0.5, 0.75, 1.0), {0.25: 0.8, 0.35: 0.741, 0.5: 0.667, 0.75: 0.571, 1.0: 0.5}
W3, TOLERANCE = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16), 0.3
CURVE = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
OTHER = {"mc": "model, G9 in the place of z", "cu": "model, v in the place of z", "p2": "model, two moves ahead", "p3": "model, three moves ahead"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def arrays(data, name):
    z = np.load(data / f"{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def engines(data, s, q, test):
    """The engine of the study and a second one whose counted tables come from the careers read backward."""
    f = arrays(data, f"{s}_fit")
    d = arrays(data, f"{s}_test") if test else {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals", "s", "r", "hx", "hw")}
    e = L.Engine(f, d, {}, DEV, q["mix"])
    e.evidence = tuple(q["evidence"])
    e.strengths(*q["strength"])
    b = arrays(data, f"{s}_back")
    t = lambda a, k=np.float32: torch.from_numpy(a.astype(k)).to(DEV)
    Pm = t(b["Q"]).fill_diagonal_(0)
    cu = L.counted(t(b["on"])[:, None] * (Pm / Pm.sum(1, keepdim=True)))
    O, N = t(b["arrived"], np.float64), t(b["open"], np.float64)
    e.back = (cu * L.shrunk(O, cu.double() * N, e.groups, float(q["strength"][0]))).clamp(max=1.0).float()
    return f, d, e


def batches(e, size=64):
    """What the counted lists need for the instances of a batch of moves."""
    A = e.A
    for rows in torch.nonzero((e.goals >= 0).any(1))[:, 0].split(size):
        B = len(rows)
        b = torch.arange(B, device=DEV)
        x, last = e.history(rows)
        held, step = x[b, last], e.X[e.who[rows], e.t[rows]]
        gi, slot = torch.nonzero(e.goals[rows] >= 0, as_tuple=True)
        g = e.goals[rows][gi, slot]
        n = len(g)
        i = torch.arange(n, device=DEV)
        mask = torch.zeros(n, e.K, dtype=torch.bool, device=DEV)
        mask[i, g] = True
        mask[i, held[gi]] = True
        ct = e.rule(rows, held, e.evidence)
        lp = torch.log((ct / (1 - ct[b, held]).clamp(min=1e-6)[:, None]).clamp(min=L.FLOOR))
        H = torch.zeros(B, e.K + 1, device=DEV).scatter_(1, x, 1.0)[:, :e.K]  # occupations of the career so far
        want = A[g]
        miss = want * (1 - (H @ A).clamp(max=1.0))[gi]  # skills of the goal that no occupation so far lists
        yield {"row": rows[gi], "dist": slot + 1, "g": g, "y": step[gi], "held": held[gi], "H": H[gi], "mask": mask, "lp": lp[gi], "want": want, "miss": miss, "S": (want @ A.T) / e.size[g][:, None], "M": (miss @ A.T) / miss.sum(1).clamp(min=1)[:, None]}


SCALE = lambda v: ((v - np.log(L.LOW)) / -np.log(L.LOW)).clamp(0, 1)


def closeness(zl, zv, S, w1, w3):
    w = ((1 - w3) * w1, (1 - w3) * (1 - w1), w3)
    up = torch.sqrt((w[0] * zl) ** 2 + (w[1] * zv) ** 2 + (w[2] * S) ** 2)
    dn = torch.sqrt((w[0] * (1 - zl)) ** 2 + (w[1] * (1 - zv)) ** 2 + (w[2] * (1 - S)) ** 2)
    return up / (up + dn)


def score(name, e, o):
    """x:<value>:<power>, t:<value>:<share>:<w3>:<S or M>, p"""
    k, *a = name.split(":")
    if k == "p":
        return o["lp"]
    lv = torch.log({"cs": e.cs, "mc": e.mc, "back": e.back, "p1": e.P1, "c1": e.Pm, "cu": e.cu, "p2": e.P2, "p3": e.P3}[a[0]][:, o["g"]].T.clamp(min=L.FLOOR))
    return o["lp"] + float(a[1]) * lv if k == "x" else closeness(SCALE(o["lp"]), SCALE(lv), o[a[3]], float(a[1]), float(a[2]))


def locked(name):
    """Name of a counted list of goal_run.py in the words of this program."""
    p = name.split(":")
    return "p" if p[0] == "p" else f"x:{p[2]}:{p[3]}" if p[0] == "x" else f"t:{p[2]}:{p[3]}:{p[4]}:S"


@torch.no_grad()
def choose(data, ch, to):
    hr = {}
    for s in SOURCES:
        q = ch["sources"][s]
        _, _, e = engines(data, s, q, False)
        w3 = q["method"].split(":")[4]
        names = ["p", locked(q["product"]), locked(q["method"])] + [f"x:back:{l}" for l in POWER] + [f"t:{v}:{a}:{w3}:S" for v in OTHER for a in SHARE.values()] + [f"t:cs:{a}:{w}:M" for a in SHARE.values() for w in W3]
        hit, n = np.zeros(len(names)), 0
        for o in batches(e):
            hit += [int((e.ranks(score(k, e, o), o) <= 5).sum()) for k in names]
            n += len(o["g"])
        hr[s] = {k: float(100 * h / n) for k, h in zip(names, hit)}
        old = q["validation"]
        for a, b in (("p", "p:COUNT"), (locked(q["product"]), q["product"]), (locked(q["method"]), q["method"])):
            assert abs(hr[s][a] - old[b]) < 0.002, (s, a, hr[s][a], old[b])
        print(s, "instances", n, {k: round(hr[s][k], 3) for k in names[:28]}, flush=True)
    top = lambda s, names: max(names, key=lambda k: hr[s][k])
    m = lambda s, w: top(s, [f"t:cs:{a}:{w}:M" for a in SHARE.values()])
    ok = [w for w in W3 if all(hr[s][m(s, w)] >= hr[s][locked(ch["sources"][s]["product"])] - TOLERANCE for s in SOURCES)]
    w = max(ok) if ok else min(W3)
    r = {"validation": hr, "weight of the missing skills": w, "rule met": bool(ok), "sources": {}}
    for s in SOURCES:
        q = ch["sources"][s]
        r["sources"][s] = {"CF branch": "p", "product": locked(q["product"]), "model": locked(q["method"]), "product, G9": locked(q["product_count"]), "product, backward value": top(s, [f"x:back:{l}" for l in POWER]), **{lab: top(s, [f"t:{v}:{a}:{q['method'].split(':')[4]}:S" for a in SHARE.values()]) for v, lab in OTHER.items()}, "model, missing skills": m(s, w)}
    Path(to).write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(r["sources"], indent=1), w, bool(ok))


@torch.no_grad()
def lists(data, ch, chosen, s, to):
    q, names = ch["sources"][s], json.loads(Path(chosen).read_text(encoding="utf-8"))["sources"][s]
    f, d, e = engines(data, s, q, True)
    K = e.K
    tq, tp = f["tq"].astype(np.int64), f["tp"]
    first = np.zeros(len(tq), bool)
    first[tp[:-1]] = True
    at = np.flatnonzero(~first)
    at = at[tq[at] != tq[at - 1]]
    T = torch.from_numpy(np.bincount(tq[at - 1] * K + tq[at], minlength=K * K).reshape(K, K).astype(np.float32)).to(DEV)
    own = e.cu.double() * e.N
    own = (own / (own + float(q["strength"][0]))).float()
    R, C, SUP, meta = [], [], [], []
    five_of = ("CF branch", "product", "model", "model, missing skills", "model, G9 in the place of z")
    for o in batches(e):
        n = len(o["g"])
        i = torch.arange(n, device=DEV)[:, None]
        meta.append(torch.stack([o["row"], o["dist"]], 1).cpu())
        rk, cov, sup = [], [], []
        for lab, k in names.items():
            v = score(k, e, o)
            rk.append(e.ranks(v, o).clamp(max=30000).to(torch.int16))
            if lab in five_of:
                # five steps in the order of the locked ranks, equal scores go to the more popular occupation
                u = v.masked_fill(o["mask"], L.NO)
                five = order(u, e.key)[:, :5]
                assert bool(((five == o["y"][:, None]).any(1) == (rk[-1].to(DEV) <= 5)).all()), "the five steps and the ranks do not agree"
                a = e.A[five].amax(1)
                cov.append(torch.stack([(a * o["want"]).sum(1) / e.size[o["g"]], torch.where(o["miss"].sum(1) > 0, (a * o["miss"]).sum(1) / o["miss"].sum(1).clamp(min=1), torch.full((n,), float("nan"), device=DEV))]))
                g = o["g"][:, None]
                sup.append(torch.stack([T[o["held"][:, None], five], o["H"][i, five], e.O[five, g].float(), e.N[five, g].float(), own[five, g]]))
        R.append(torch.stack(rk).cpu())
        C.append(torch.stack(cov).cpu())
        SUP.append(torch.stack(sup).cpu())
    meta = torch.cat(meta).numpy()
    # forecast split into pairs with and without an arrival in the training careers
    tables = {"cs": e.cs, "mc": e.mc, "one": e.one_move_scaled()}
    seen, fc, ex, ob = e.O > 0, {k: [] for k in tables}, {k: np.zeros(2) for k in tables}, np.zeros(2)
    for ix in torch.arange(len(e.pos), device=DEV).split(256):
        x, t = e.X[e.who[ix]], e.t[ix]
        b, col = torch.arange(len(ix), device=DEV), torch.arange(x.shape[1], device=DEV)[None]
        before = torch.zeros(len(ix), K + 1, dtype=torch.bool, device=DEV).scatter_(1, torch.where(col <= t[:, None], x, K), True)[:, :K]
        y = torch.zeros(len(ix), K + 1, device=DEV).scatter_(1, torch.where(col > t[:, None], x, K), 1.0)[:, :K] * ~before
        j = x[b, t]
        part = [~before & ~seen[j], ~before & seen[j]]
        ob += [float((y * m).sum()) for m in part]
        for k, table in tables.items():
            v = table[j].clamp(L.FLOOR, 1 - 1e-6)
            l = y * torch.log(v) + (1 - y) * torch.log1p(-v)
            fc[k].append(torch.stack([(l * m).sum(1) for m in part]).cpu())
            ex[k] += [float((v * m).sum()) for m in part]
    np.savez_compressed(to, row=meta[:, 0].astype(np.int32), dist=meta[:, 1].astype(np.int8), names=np.array(list(names)), ranks=torch.cat(R, 1).numpy(), five_of=np.array(five_of), cover=torch.cat(C, 2).numpy().astype(np.float32), support=torch.cat(SUP, 2).numpy().astype(np.float32),
                        fc_names=np.array(list(tables)), fc=np.stack([torch.cat(fc[k], 1).numpy() for k in tables]), fc_expected=np.stack([ex[k] for k in tables]), fc_observed=ob, fc_person=d["person"])
    print(s, "instances", len(meta), {k: round(float((r <= 5).float().mean()) * 100, 3) for k, r in zip(names, torch.cat(R, 1))}, flush=True)


def order(u, key):
    """Candidates by score, equal scores by popularity, as in the ranks of goal_run.py."""
    by_key = torch.argsort(key)
    return by_key[torch.sort(u[:, by_key], dim=1, descending=True, stable=True)[1]]


@torch.no_grad()
def balance(data, ch, s, to, number):
    q = ch["sources"][s]
    f, d, e = engines(data, s, q, True)
    K = e.K
    steps = np.sort(np.random.default_rng(7).choice(len(d["pos"]), min(20000, len(d["pos"])), replace=False))[:number]
    N = f["later"]
    q0 = N.sum(0) / N.sum()
    usual = torch.from_numpy(((N + 20 * q0[None]) / (N.sum(1, keepdims=True) + 20)).astype(np.float32)).to(DEV)
    S = (e.A @ e.A.T / e.size[:, None]).T  # step by goal
    ln = {k: torch.log(v.clamp(min=1e-9)) for k, v in {"cs": e.cs, "mc": e.mc, "p1": e.P1, "c1": e.Pm}.items()}
    sc = {k: SCALE(v) for k, v in ln.items() if k in ("cs", "p1", "c1")}
    w3 = q["method"].split(":")[4]
    names = ["p"] + [locked(q[k]) for k in ("product_one_move", "product", "method_one_move", "method")]
    names += [f"x:{v}:{l}" for v in ("cs", "mc", "p1") for l in (*CURVE, "alone")] + [f"t:cs:{1 / (1 + l):.6f}:{w3}:S" for l in CURVE]
    names = list(dict.fromkeys(names))
    r_, c_ = np.nonzero(f["goals"] >= 0)
    cut = np.quantile(usual.cpu().numpy()[f["vq"][f["pos"][r_] - 1], f["goals"][r_, c_]], [1 / 3, 2 / 3])  # the cut points of the locked tables, from the validation careers
    third = torch.bucketize(usual, torch.tensor(cut, dtype=torch.float32, device=DEV), right=True)
    pairs = [(locked(q["method"]), "p"), (locked(q["product"]), "p"), (locked(q["method"]), locked(q["method_one_move"])), (locked(q["product"]), locked(q["product_one_move"])), (locked(q["product"]), locked(q["product_count"]))]
    assert all(x in names for p in pairs for x in p)
    at = {n: i for i, n in enumerate(names)}
    F, R, base, t0 = np.zeros((len(steps), len(names), 4), np.float32), np.zeros((len(steps), len(names), 4), np.float32), np.zeros((len(steps), 4)), time.time()  # last axis, all goals and the three thirds
    PF, PR = np.zeros((len(steps), len(pairs), 2), np.float32), np.zeros((len(steps), len(pairs), 2), np.float32)  # only on the first list, only on the second one
    seq, ptr = d["vq"].astype(np.int64), d["vp"]
    diag = torch.arange(K, device=DEV)
    for k, m in enumerate(steps):
        row = torch.tensor([int(m)], device=DEV)
        x, last = e.history(row)
        held, step = int(x[0, last[0]]), int(e.X[e.who[row], e.t[row]][0])
        p_ = e.rule(row, torch.tensor([held], device=DEV), e.evidence)[0]
        lp = torch.log((p_ / (1 - p_[held])).clamp(min=1e-9))
        free = torch.ones(K, dtype=torch.bool, device=DEV)
        free[torch.unique(x[0])] = False
        free[step] = False
        w = usual[held] * free
        w = w / w.sum()
        y = torch.zeros(K, device=DEV)
        later = seq[d["pos"][m] + 1: ptr[d["person"][m] + 1]]
        if len(later):
            y[torch.from_numpy(later).to(DEV)] = 1
        y = y * free
        W = torch.stack([w, *(w * (third[held] == x) for x in range(3))], 1)  # occupation by group of goals
        base[k] = (W * y[:, None]).sum(0).cpu().numpy()
        less = (e.key < e.key[step])[:, None]
        got = []
        for n in names:
            p = n.split(":")
            if n == "p":
                v = lp[:, None].expand(K, K).clone()
            elif p[0] == "x":
                v = ln[p[1]].clone() if p[2] == "alone" else lp[:, None] + float(p[2]) * ln[p[1]]
            else:
                v = closeness(SCALE(lp)[:, None], sc[p[1]], S, float(p[2]), float(p[3]))
            v[held] = -1e9
            v[diag, diag] = -1e9
            r = v[step][None]
            got.append(((v > r) | ((v == r) & less)).sum(0) < 5)
        on = torch.stack(got).float()
        F[k], R[k] = (on @ W).cpu().numpy(), ((on * y) @ W).cpu().numpy()
        for j, (a_, b_) in enumerate(pairs):
            only = torch.stack([on[at[a_]] * (1 - on[at[b_]]), on[at[b_]] * (1 - on[at[a_]])])
            PF[k, j], PR[k, j] = (only @ w).cpu().numpy(), ((only * y) @ w).cpu().numpy()
        if k % 1000 == 0:
            print(s, k, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(to, names=np.array(names), step=steps, person=d["person"][steps], follow=F, arrive=R, base=base, cut=cut, pairs=np.array(pairs), only_follow=PF, only_arrive=PR)
    print(s, "done", len(steps), round(time.time() - t0), "s", {n: (round(float(100 * F[:, i, 0].mean()), 2), round(float(100 * R[:, i, 0].sum() / F[:, i, 0].sum()), 3)) for i, n in enumerate(names)}, flush=True)


if __name__ == "__main__":
    mode, data, c = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    if mode == "choose":
        choose(data, c, sys.argv[4])
    elif mode == "lists":
        lists(data, c, sys.argv[4], sys.argv[5], sys.argv[6])
    else:
        balance(data, c, sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 20000)

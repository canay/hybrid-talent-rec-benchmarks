# -*- coding: utf-8 -*-
"""Stepping stones from the training careers and one career with two goals. Totals and titles only.

python panel_steps.py <arrays> <choose.json> <folder with example.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "src")]
from goal_lists import Engine  # noqa: E402
from upward_look import levels  # noqa: E402

LOW = 1e-6
SCALE = lambda v: ((torch.log(v.clamp(min=1e-9)) - np.log(LOW)) / -np.log(LOW)).clamp(0, 1)


def closeness(zl, zv, S, w1, w3):
    w = ((1 - w3) * w1, (1 - w3) * (1 - w1), w3)
    up = torch.sqrt((w[0] * zl) ** 2 + (w[1] * zv) ** 2 + (w[2] * S) ** 2)
    dn = torch.sqrt((w[0] * (1 - zl)) ** 2 + (w[1] * (1 - zv)) ** 2 + (w[2] * (1 - S)) ** 2)
    return up / (up + dn)


def moves(f):
    """Number of training moves by occupation left and taken."""
    q, p, K = f["tq"].astype(np.int64), f["tp"], int(f["K"])
    first = np.zeros(len(q), bool)
    first[p[:-1]] = True
    at = np.flatnonzero(~first)
    at = at[q[at] != q[at - 1]]
    return np.bincount(q[at - 1] * K + q[at], minlength=K * K).reshape(K, K)


def stones(f, t, e, T, s):
    """Steps that many careers take on the way to a goal."""
    lab, codes = [str(x) for x in f["labels"]], [str(x).lstrip("C") for x in f["codes"]]
    lv, major = levels(f["codes"]), np.array([c[0] for c in codes])
    row, h = np.nonzero(t["goals"] >= 0)
    goal, held = t["goals"][row, h], t["vq"][t["pos"][row] - 1]
    up = goal[(lv[goal] > lv[held]) & (lv[held] > 0)]
    n = np.bincount(up, minlength=len(lab))
    best = lambda ms: max((g for g in range(len(lab)) if major[g] in ms), key=lambda g: n[g])
    into = T.sum(0)
    z, A, N = e.cs.numpy(), e.O.numpy(), e.N.numpy()
    out = []
    for ms in ("1", "2", "3", "57"):
        g = best(ms)
        mean = float((into * z[:, g]).sum() / into.sum())
        ok = np.flatnonzero((into >= 200) & (A[:, g] >= 20) & (np.arange(len(lab)) != g))
        top = ok[np.argsort(-z[ok, g], kind="stable")][:5]
        out.append({"goal": lab[g], "code": codes[g], "test instances above the level": int(n[g]), "mean value over all moves, percent": 100 * mean, "steps that meet the rule": int(len(ok)),
                    "steps": [{"step": lab[j], "value, percent": 100 * float(z[j, g]), "times the mean": float(z[j, g] / mean), "arrivals": int(A[j, g]), "moves": int(N[j, g]), "all moves into the step": int(into[j]), "direct moves to the goal": int(T[j, g])} for j in top]})
    return out


def lists(f, t, e, q, example, T):
    """The career of the worked example with a second goal."""
    lab = [str(x) for x in f["labels"]]
    major = np.array([str(x).lstrip("C")[0] for x in f["codes"]])
    m = example["row"]
    row = torch.tensor([m])
    x, last = e.history(row)
    held, step, g1 = int(x[0, last[0]]), int(e.X[e.who[row], e.t[row]][0]), lab.index(example["goal"])
    past = set(x[0][: int(last[0]) + 1].tolist())
    later = f["later"][held].copy()
    later[[j for j in range(len(lab)) if major[j] == major[g1] or j in past or major[j] == "0"]] = -1
    g2 = int(np.argmax(later))
    ct = e.rule(row, torch.tensor([held]), e.evidence)[0]
    p = ct / (1 - ct[held])
    w = q["method"].split(":")
    five = lambda s, g: [int(j) for j in np.lexsort((e.key.numpy(), -s.masked_fill(torch.isin(torch.arange(len(lab)), torch.tensor([held] + ([g] if g is not None else []))), -9.0).numpy()))[:5]]
    own = lambda j, g: float(e.cu[j, g] * e.N[j, g] / (e.cu[j, g] * e.N[j, g] + e.strength[0]))
    out = {"held": lab[held], "earlier": [lab[j] for j in dict.fromkeys(x[0][: int(last[0]) + 1].tolist())], "step taken": lab[step], "lists": []}
    for name, g in ((f"goal {lab[g1]}", g1), ("no goal", None), (f"goal {lab[g2]}", g2)):
        if g is None:
            s, z, S = p, None, None
        else:
            z, S = e.cs[:, g], (e.A[g] @ e.A.T) / e.size[g]
            s = closeness(SCALE(p), SCALE(z), S, float(w[3]), float(w[4]))
        r = []
        for j in five(s, g):
            r.append({"step": lab[j], "probability, percent": 100 * float(p[j]), "same move in training": int(T[held, j]), "held before": j in past} | ({} if g is None else {"value, percent": 100 * float(z[j]), "moves": int(e.N[j, g]), "arrivals": int(e.O[j, g]), "evidence weight": own(j, g), "recursion, percent": 100 * float(e.cu[j, g]), "skills": f"{int((e.A[j] * e.A[g]).sum())} of {int(e.A[g].sum())}", "closeness": float(s[j])}))
        out["lists"].append({"list": name, "steps": r})
    out["second goal, careers that left the same occupation and reached it"] = int(later[g2])
    return out


if __name__ == "__main__":
    data, ch, draft, to = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["sources"], Path(sys.argv[3]), Path(sys.argv[4])
    torch.set_num_threads(3)
    sys.path.insert(0, str(draft))
    from make_example import pick
    res = {}
    for s in ("jobhop", "karrierewege"):
        f = {k: v for k, v in np.load(data / f"{s}_fit.npz", allow_pickle=False).items()}
        t = {k: v for k, v in np.load(data / f"{s}_test.npz", allow_pickle=False).items()}
        q = ch[s]
        e = Engine(f, t, {}, torch.device("cpu"), q["mix"])
        e.evidence = tuple(q["evidence"])
        e.strengths(*q["strength"])
        T = moves(f)
        res[s] = {"stepping stones": stones(f, t, e, T, s)}
        if s == "jobhop":
            m, k, _ = pick(t, [str(x) for x in f["labels"]], levels(f["codes"]))
            ex = json.loads((draft / "example.json").read_text(encoding="utf-8"))
            g = str(f["labels"][t["goals"][m, k]])
            assert g == ex["goal"], (g, ex["goal"])
            res[s]["one career, two goals"] = lists(f, t, e, q, {"row": m, "goal": g}, T)
            got = [x["step"] for x in res[s]["one career, two goals"]["lists"][0]["steps"]]
            assert got == [x["label"].replace(" (step taken)", "").replace("\\&", "&") for x in ex["rows"]], (got, ex["rows"])
        to.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        print(s, "written", flush=True)
        del e, T, f, t

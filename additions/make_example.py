# -*- coding: utf-8 -*-
"""The worked example of the results. One career drawn at random by a rule that was written before the test careers were prepared.

python make_example.py <fit.npz> <careers.npz or val> <choose.json> <source> <out.json>
Rule. JobHop v2, a clean career whose linked group holds no other career, at least two different occupations before the step, the goal two or more records after the step and above the skill level of the occupation held, every title at most 45 characters. The draw does not look at the lists.
Shown are titles only, no dates and no identifier.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

X = Path(__file__).resolve().parents[1] / "src"
sys.dont_write_bytecode = True
sys.path.insert(0, str(X))
from goal_lists import Engine
from goal_run import closeness
sys.path.insert(0, str(X.parent / "additions"))
from upward_look import levels

LOW, SEED = 1e-6, 20261226


def pick(d, labels, lv):
    q, p, unit = d["vq"].astype(int), d["vp"], d["unit"] if "unit" in d else np.arange(len(d["vp"]) - 1)
    alone = np.bincount(unit)[unit] == 1
    short = np.array([len(str(x)) <= 45 for x in labels])
    ok = []
    for m in range(len(d["pos"])):
        u = d["person"][m]
        c = q[p[u]:p[u + 1]]
        far = np.flatnonzero(d["goals"][m][1:] >= 0) + 1
        t = d["pos"][m] - p[u]
        if alone[u] and len(far) and len(set(c[:t].tolist())) >= 2 and short[c].all() and lv[c[t - 1]] > 0:
            ok += [(m, int(k)) for k in far if lv[d["goals"][m][k]] > lv[c[t - 1]]]
    m, k = ok[int(np.random.default_rng(SEED).integers(len(ok)))]
    return m, k, len(ok)


if __name__ == "__main__":
    fit, car, cho, s, out = sys.argv[1:6]
    torch.set_num_threads(4)
    f = {k: v for k, v in np.load(fit, allow_pickle=False).items()}
    d = {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals", "s", "r", "hx", "hw")} if car == "val" else {k: v for k, v in np.load(car, allow_pickle=False).items()}
    q = json.loads(Path(cho).read_text(encoding="utf-8"))["sources"][s]
    lab = [str(x) for x in f["labels"]]
    m, k, among = pick(d, lab, levels(f["codes"]))
    e = Engine(f, d, {}, torch.device("cpu"), q["mix"])
    e.evidence = tuple(q["evidence"])
    e.strengths(*q["strength"])
    row = torch.tensor([m])
    x, last = e.history(row)
    held, step, g = int(x[0, last[0]]), int(e.X[e.who[row], e.t[row]][0]), int(e.goals[m, k])
    ct = e.rule(row, torch.tensor([held]), e.evidence)[0]
    p, z = ct / (1 - ct[held]), e.cs[:, g]
    S = (e.A[g] @ e.A.T) / e.size[g]
    w = q["method"].split(":")
    scale = lambda v: ((torch.log(v.clamp(min=1e-9)) - np.log(LOW)) / -np.log(LOW)).clamp(0, 1)
    c = closeness(scale(p), scale(z), S, float(w[3]), float(w[4]))
    c[[held, g]] = -1
    order = np.lexsort((e.key.numpy(), -c.numpy()))
    five, rank = order[:5], int(np.flatnonzero(order == step)[0]) + 1
    tq, tp = f["tq"].astype(int), f["tp"]
    first = np.zeros(len(tq), bool)
    first[tp[:-1]] = True
    at = np.flatnonzero(~first)
    at = at[(tq[at - 1] == held) & (tq[at] != held)]
    same = np.bincount(tq[at], minlength=len(lab))  # training moves out of the occupation held, by the occupation taken
    shared = lambda j: int((e.A[j] * e.A[g]).sum())
    pc = lambda v: f"{100 * v:.2f}\\%" if v < 0.1 else f"{100 * v:.1f}\\%"
    rows = [{"rank": i + 1, "label": lab[j].replace("&", "\\&") + (" (step taken)" if j == step else ""), "p": pc(float(p[j])), "same": f"{int(same[j]):,}", "z": pc(float(z[j])), "moves": f"{int(e.N[j, g]):,}", "arrivals": f"{int(e.O[j, g]):,}", "skills": f"{shared(j)} of {int(e.A[g].sum())}", "closeness": f"{float(c[j]):.3f}"} for i, j in enumerate(five)]
    past = [lab[j] for i, j in enumerate(x[0][: int(last[0]) + 1].tolist()) if i == 0 or j != x[0][i - 1]]
    note = f"The person had been {', '.join(past[:-2])} and {past[-2]} and was now {past[-1]}. The goal {lab[g]} was reached {('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine')[k] if k < 9 else k + 1} records after the step. " + (f"The step taken has rank {rank}. " if rank <= 5 else f"The step taken was {lab[step]}, which has rank {rank}. ") + f"The column same move counts training moves out of {past[-1]} into the step, among {int(same.sum()):,} in all. The two columns after the chance of the goal count moves into the step by persons who had not held the goal before."
    r = {"caption": "Five recommended steps for one test career and its goal.", "note": note, "rows": rows, "drawn from": among, "rank of the step": rank, "blind rank": int(((lambda b: (b > b[step]).sum())(torch.where(torch.isin(torch.arange(len(p)), torch.tensor([held, g])), -1.0, p)))) + 1, "goal": lab[g], "step": lab[step]}
    Path(out).write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps(r, indent=1, ensure_ascii=False))

# -*- coding: utf-8 -*-
"""Share of the goal's essential skills that the five steps of the counted lists cover on the clean test careers, once with the tie rule of the hit rates and once with the opposite rule. Added after the test, decides nothing.

goal_lists.py takes these five steps by topk, which leaves the choice among equal scores open. The two rules show how much this can change.

python tie_cover.py <folder of the arrays> <choose.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import goal_lists as L  # noqa: E402
from goal_run import closeness  # noqa: E402

SOURCES = ("jobhop", "karrierewege")
LISTS = ("CF branch", "product", "model", "weighted sum")


def scale(lp):
    return (1 + lp / -np.log(L.LOW)).clamp(0, 1)


def five(score, mask, order):
    """The five allowed steps with the highest score. Among equal scores the one that comes first in the order wins, which matters only where the fifth and the sixth score are equal."""
    s = score.masked_fill(mask, -float("inf"))
    top, step = s.topk(6, 1)
    step, tie = step[:, :5].clone(), top[:, 4] == top[:, 5]
    if tie.any():
        step[tie] = order[s[tie][:, order].sort(dim=1, descending=True, stable=True).indices[:, :5]]
    return step


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    data, ch, res = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["sources"], {}
    for s in SOURCES:
        f, d = ({k: v for k, v in np.load(data / f"{s}_{part}.npz", allow_pickle=False).items()} for part in ("fit", "test"))
        q = ch[s]
        e = L.Engine(f, d, {}, torch.device("cpu"), q["mix"])
        e.evidence = tuple(q["evidence"])
        e.strengths(*q["strength"])
        lz, first = torch.log(e.cs.clamp(min=L.FLOOR)), torch.argsort(e.key)  # the most frequent occupation first
        power, w, u = float(q["product"].split(":")[3]), q["method"].split(":"), q["sum"].split(":")
        share = {k: ([], []) for k in LISTS}
        for rows in torch.nonzero((e.goals >= 0).any(1))[:, 0].split(64):
            b = torch.arange(len(rows))
            x, last = e.history(rows)
            held = x[b, last]
            gi, slot = torch.nonzero(e.goals[rows] >= 0, as_tuple=True)
            g, r = e.goals[rows][gi, slot], torch.arange(len(gi))
            ct = e.rule(rows, held, e.evidence)
            lp = torch.log((ct / (1 - ct[b, held]).clamp(min=1e-6)[:, None]).clamp(min=L.FLOOR))[gi]
            mask = torch.zeros(len(gi), e.K, dtype=torch.bool)
            mask[r, g] = mask[r, held[gi]] = True
            lv, S = lz[:, g].T, (e.A[g] @ e.A.T) / e.size[g][:, None]
            v3 = float(u[4])
            score = {"CF branch": lp, "product": lp + power * lv, "model": closeness(scale(lp), scale(lv), S, float(w[3]), float(w[4])),
                     "weighted sum": (1 - v3) * float(u[3]) * scale(lp) + (1 - v3) * (1 - float(u[3])) * scale(lv) + v3 * S}
            for k, v in score.items():
                for n, order in enumerate((first, first.flip(0))):
                    share[k][n].append((e.A[five(v, mask, order)].amax(1) * e.A[g]).sum(1) / e.size[g])
        res[s] = {"instances": sum(len(a) for a in share["model"][0]), "weighted sum list": q["sum"]}
        for k, (a, b) in share.items():
            a, b = torch.cat(a).double(), torch.cat(b).double()
            res[s][k] = {"rule of the hits": round(100 * float(a.mean()), 4), "opposite rule": round(100 * float(b.mean()), 4), "instances whose share differs between the rules, percent": round(100 * float((a != b).double().mean()), 4)}
        print(s, res[s], flush=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1), encoding="utf-8")

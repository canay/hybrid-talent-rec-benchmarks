# -*- coding: utf-8 -*-
"""How far the five steps change when the goal is named, on clean validation careers. Describes, decides nothing.

python list_change.py <folder of the arrays> <choose.json> <out.json>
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


def scale(lp):
    return (1 + lp / -np.log(L.LOW)).clamp(0, 1)


def five(score, mask, key):
    """The five allowed steps with the highest score, ties by frequency in training. Returned in the order of the occupation number, so that sets can be compared."""
    s = score.double().masked_fill(mask, -float("inf"))
    s = s - 1e-13 * key.double()[None]  # key is the place by frequency, far below any real difference of the scores
    return s.topk(5, 1).indices.sort(1).values


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    data, ch, res = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["sources"], {}
    for s in SOURCES:
        f = {k: v for k, v in np.load(data / f"{s}_fit.npz", allow_pickle=False).items()}
        q = ch[s]
        e = L.Engine(f, {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals", "s", "r", "hx", "hw")}, {}, torch.device("cpu"), q["mix"])
        e.evidence = tuple(q["evidence"])
        e.strengths(*q["strength"])
        lz, K = torch.log(e.cs.clamp(min=L.FLOOR)), e.K
        power, w = float(q["product"].split(":")[3]), q["method"].split(":")
        new, same, hits, n = {"method": 0, "product": 0}, {"method": 0, "product": 0}, {"CF": 0, "product": 0, "method": 0}, 0
        for rows in torch.nonzero((e.goals >= 0).any(1))[:, 0].split(96):
            b = torch.arange(len(rows))
            x, last = e.history(rows)
            held, step = x[b, last], e.X[e.who[rows], e.t[rows]]
            gi, slot = torch.nonzero(e.goals[rows] >= 0, as_tuple=True)
            g, i, r = e.goals[rows][gi, slot], held[gi], torch.arange(len(gi))
            ct = e.rule(rows, held, e.evidence)
            lp = torch.log((ct / (1 - ct[b, held]).clamp(min=1e-6)[:, None]).clamp(min=L.FLOOR))[gi]
            mask = torch.zeros(len(gi), K, dtype=torch.bool)
            mask[r, g] = mask[r, i] = True
            lv = lz[:, g].T
            S = (e.A[g] @ e.A.T) / e.size[g][:, None]
            top = {"CF": five(lp, mask, e.key), "product": five(lp + power * lv, mask, e.key), "method": five(closeness(scale(lp), scale(lv), S, float(w[3]), float(w[4])), mask, e.key)}
            for k in hits:
                hits[k] += int((top[k] == step[gi][:, None]).any(1).sum())
            for k in new:
                shared = (top[k][:, :, None] == top["CF"][:, None, :]).any(2).sum(1)
                new[k] += int((5 - shared).sum())
                same[k] += int((shared == 5).sum())
            n += len(gi)
        h = {k: 100 * v / n for k, v in hits.items()}
        want = {"CF": q["validation"]["p:COUNT"], "product": q["validation"][q["product"]], "method": q["validation"][q["method"]]}
        res[s] = {"instances": n, "HR@5": h, "HR@5 in choose.json": want, "steps of the list that the CF branch does not list": {k: v / n for k, v in new.items()}, "percent of instances with the same five": {k: 100 * v / n for k, v in same.items()}}
        assert all(abs(h[k] - want[k]) < 0.02 for k in h), (h, want)
        print(s, json.dumps(res[s]), flush=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")

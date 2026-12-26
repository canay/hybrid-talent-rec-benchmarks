# -*- coding: utf-8 -*-
"""The count of the pair (G11). The steps of those who left the same occupation and reached the same goal, counted directly. Describes, decides nothing.

T(i, j, g) counts the real moves from i to j in the training careers after which g was held for the first time later.
pair      T(i, j, g) + k p(j | h), shrunk toward the CF branch that knows nothing of the goal
pair on z T(i, j, g) + k u(j | h, g), u the plain product of the model scaled to one, shrunk toward the product
k from 3, 10, 30, 100, 300, 1000 by HR@5 on all instances of the clean validation careers.

python pair_count.py choose <folder of the arrays> <choose.json> <chosen.json>
python pair_count.py test <folder of the arrays> <folder with choose.json and test/> <chosen.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import goal_lists as L  # noqa: E402

SOURCES, KA = ("jobhop", "karrierewege"), (3, 10, 30, 100, 300, 1000)


def triples(f):
    """Occupation left, step and later goal of every real move of the training careers, counted. Sorted by the pair of occupation left and goal."""
    K, q, n = int(f["K"]), f["tq"].astype(np.int64), np.diff(f["tp"])
    person = np.repeat(np.arange(len(n)), n)
    at = np.flatnonzero(np.append(False, (q[1:] != q[:-1]) & (person[1:] == person[:-1])))
    out = []
    for h in range(1, int(n.max())):
        a = at[at + h < len(q)]
        a = a[(person[a + h] == person[a]) & f["nt"][a + h]]
        out.append((q[a - 1] * K + q[a + h]) * K + q[a])
    key, c = np.unique(np.concatenate(out), return_counts=True)
    assert c.sum() == f["arrived"].astype(float).sum(), "the triples do not add up to the arrivals of the arrays"
    return key // K, torch.from_numpy(key % K), torch.from_numpy(c.astype(np.float32))


def ranks(f, d, q):
    """Ranks of the CF branch and of all pair lists for every instance, in the order of the rank files."""
    K, (pair, at, n) = int(f["K"]), triples(f)
    e = L.Engine(f, d, {}, torch.device("cpu"), q["mix"])
    e.evidence = tuple(q["evidence"])
    e.strengths(*q["strength"])
    power, lz = float(q["product"].split(":")[3]), torch.log(e.cs.clamp(min=L.FLOOR))
    out = {}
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
        o = {"mask": mask, "y": step[gi]}
        want = (i * K + g).numpy()
        lo, hi = np.searchsorted(pair, want, "left"), np.searchsorted(pair, want, "right")
        m = hi - lo
        ix = torch.from_numpy(np.repeat(lo - np.append(0, np.cumsum(m)[:-1]), m) + np.arange(m.sum()))
        T = torch.zeros(len(gi), K)
        T[torch.from_numpy(np.repeat(np.arange(len(gi)), m)), at[ix]] = n[ix]
        pt = torch.softmax(lp.masked_fill(mask, L.NO), 1)
        u = torch.softmax((lp + power * lz[:, g].T).masked_fill(mask, L.NO), 1)
        add = lambda k, s: out.setdefault(k, []).append(e.ranks(s, o).numpy())
        add("CF", lp)
        add("product", lp + power * lz[:, g].T)
        for k in KA:
            add(f"pair {k}", T + k * pt)
            add(f"pair on z {k}", T + k * u)
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    torch.set_num_threads(6)
    mode, data = sys.argv[1], Path(sys.argv[2])
    if mode == "choose":
        ch, res = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["sources"], {}
        for s in SOURCES:
            f = {k: v for k, v in np.load(data / f"{s}_fit.npz", allow_pickle=False).items()}
            r = ranks(f, {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals", "s", "r", "hx", "hw")}, ch[s])
            h = {k: float(100 * (v <= 5).mean()) for k, v in r.items()}
            res[s] = {"validation": h, **{n: max(KA, key=lambda k: h[f"{n} {k}"]) for n in ("pair", "pair on z")}}
            print(s, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in {**h, "chosen pair": res[s]["pair"], "chosen pair on z": res[s]["pair on z"]}.items()}), flush=True)
        Path(sys.argv[4]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    else:
        from goal_tables import Draws, load
        out, chosen, res = Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")), {}
        ch = json.loads((out / "choose.json").read_text(encoding="utf-8"))["sources"]
        for s in SOURCES:
            f = {k: v for k, v in np.load(data / f"{s}_fit.npz", allow_pickle=False).items()}
            r = ranks(f, {k: v for k, v in np.load(data / f"{s}_test.npz", allow_pickle=False).items()}, ch[s])
            d, q = load(out, data, s), ch[s]
            old = lambda n: d["ranks"][0, d["names"].index(n)]
            same = {k: float((np.minimum(r[k], 30000) == old(n)).mean()) for k, n in (("CF", "p:COUNT"), ("product", q["product"]))}
            B, hit = Draws(d["unit"]), lambda v: 100.0 * (v <= 5)
            a = {n: r[f"{n} {chosen[s][n]}"] for n in ("pair", "pair on z")}
            res[s] = {"ranks equal to the rank file": same, "strength": {n: chosen[s][n] for n in a}, "HR@5": {n: B.mean(hit(v)) for n, v in a.items()},
                      "persons": {n: float((np.bincount(d["person"], hit(v)) / np.bincount(d["person"])).mean()) for n, v in a.items()}, "NDCG@5": {n: float(100 * np.where(v <= 5, 1 / np.log2(v + 1.0), 0).mean()) for n, v in a.items()},
                      "product minus pair": B.mean(hit(r["product"]) - hit(a["pair"])), "model minus pair": B.mean(hit(old(q["method"])) - hit(a["pair"])), "pair on z minus product": B.mean(hit(a["pair on z"]) - hit(r["product"]))}
            print(s, json.dumps({k: (v if "est" not in v else f"{v['est']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]") for k, v in res[s].items() if isinstance(v, dict) and k not in ("HR@5", "persons", "NDCG@5")}), {n: round(v["est"], 2) for n, v in res[s]["HR@5"].items()}, flush=True)
        Path(sys.argv[5]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")

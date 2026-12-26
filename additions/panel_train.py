# -*- coding: utf-8 -*-
"""The counted model fitted to other parts of the training careers, and wider grids of its CF branch. Counted lists only. Estimates, no test.

python panel_train.py part <arrays> <choose.json> <source> <out folder> <k>    fit without tenth k of the training careers, k = -1 is the whole file and checks the program
python panel_train.py grid <arrays> <choose.json> <source> <out folder>        wider grids, choice on the validation careers, then the test careers
"""
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "src")]
import goal_lists as L  # noqa: E402
import goal_prep as P  # noqa: E402
import hcf_counts as C  # noqa: E402
from panel_gpu import DEV, arrays, batches, locked, score  # noqa: E402

RULE = json.loads((HERE.parents[0] / "src/rule_settings.json").read_text(encoding="utf-8"))
T0 = time.time()


@contextmanager
def card(folder):
    """One process at a time on the card."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(folder / ".card", "w") as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        yield
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


def once(f):
    """The loops over the careers run once for the same arrays."""
    store = {}

    def g(seq, ptr, *a):
        k = (id(seq), id(ptr))
        if k not in store:
            store[k] = f(seq, ptr, *a)
        return store[k]
    return g


def fitted(f, q, p, g7, kappa):
    """Everything that the counted lists take from the training careers (q, p), made by the functions of goal_prep.py."""
    K, groups = int(f["K"]), f["isco"]
    M = C.Models(C.Counts(q, p, K, groups))
    sr, Q, _ = M.first(g7["m"])
    tr = M.returns(g7["m"])
    arrived, held, moves = P.returns_after(q, p, P.first_held(q, p), K)
    Qnew, E = P.evidence(q, p, K, groups, g7["m"], float(kappa))
    out = {"K": K, "Q": Q.astype(np.float32), "on": P.goes_on(q, p, K, groups, g7["m"]), "arrived": arrived.astype(np.float32), "open": (moves[:, None] - held).astype(np.float32), "Qnew": Qnew.astype(np.float32), f"E{kappa}": E.astype(np.float32),
           "key": M.c.key, "skills": f["skills"], "nskills": f["nskills"], "isco": groups}
    return out, sr, tr


def careers(d, sr, tr, g7):
    """The careers of a split with the parts of T7 for these training careers."""
    person, pos = d["person"].astype(np.int64), d["pos"].astype(np.int64)
    s, r, hx, hw = P.rule_parts(d["vq"], d["vp"][person], pos, sr, tr, float(g7["a"]), float(g7["d"]), float(g7["b"]), int(np.diff(d["vp"]).max()))
    return {**d, "s": s, "r": r, "hx": hx, "hw": hw}


@torch.no_grad()
def ranks(fit, d, q, ev, strength, names):
    e = L.Engine(fit, d, {}, DEV, q["mix"])
    e.evidence = tuple(ev)
    e.strengths(*strength)
    e.back = None
    out = {n: [] for n in names}
    for o in batches(e):
        for n in names:
            out[n].append(e.ranks(score(n, e, o), o).cpu().numpy())
    return {n: np.concatenate(v) for n, v in out.items()}


def say(*a):
    print(*a, round(time.time() - T0), "s", flush=True)


if __name__ == "__main__":
    mode, data, s, to = sys.argv[1], Path(sys.argv[2]), sys.argv[4], Path(sys.argv[5])
    q = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["sources"][s]
    torch.set_num_threads(2)
    to.mkdir(parents=True, exist_ok=True)
    f, test = arrays(data, f"{s}_fit"), arrays(data, f"{s}_test")
    tq, tp, g7 = f["tq"], f["tp"], RULE[s]
    lists = {"CF branch": "p", "one move ahead": locked(q["method_one_move"]), "model": locked(q["method"]), "product": locked(q["product"])}
    every = list(dict.fromkeys(lists.values()))
    hit = lambda r: float(100 * (r <= 5).mean())
    if mode == "part":
        k = int(sys.argv[6])
        part = np.random.default_rng(11).permutation(len(tp) - 1) % 10
        n = np.diff(tp)
        a, b = tq[np.repeat(part != k, n)], np.concatenate([[0], np.cumsum(n[part != k])]).astype(np.int64)
        fit, sr, tr = fitted(f, a, b, g7, q["evidence"][0])
        d = careers(test, sr, tr, g7)
        say(s, k, "careers", len(b) - 1, "counted")
        with card(to):
            r = ranks(fit, d, q, q["evidence"], q["strength"], every)
        res = {"careers": len(b) - 1, "HR@5": {x: hit(r[v]) for x, v in lists.items()}}
        if k < 0:
            assert abs(res["HR@5"]["CF branch"] - {"jobhop": 20.11, "karrierewege": 43.71}[s]) < 0.006 and abs(res["HR@5"]["model"] - {"jobhop": 21.35, "karrierewege": 45.42}[s]) < 0.006, res
        (to / f"part_{s}_{k}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        say(s, k, res["HR@5"])
        sys.exit()
    C._return_counts, P.first_moves, P.returns_after, P.first_held = once(C._return_counts), once(P.first_moves), once(P.returns_after), once(P.first_held)
    val = {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals")}
    seen, store = {}, {}

    def tables_of(m, kappa):
        if (m, kappa) not in store:
            if len(store) > 3:
                store.pop(next(iter(store)))
            store[(m, kappa)] = fitted(f, tq, tp, {**g7, "m": m}, kappa)
        return store[(m, kappa)]

    def value(m, d, ev):
        """HR@5 of the CF branch alone on the validation careers."""
        key = f"m {m} d {d} evidence {list(ev)}"
        if key not in seen:
            fit, sr, tr = tables_of(m, ev[0])
            c = careers(val, sr, tr, {**g7, "m": m, "d": d})
            with card(to):
                seen[key] = hit(ranks(fit, c, q, ev, (10, 10), ["p"])["p"])
            say(s, key, round(seen[key], 3))
        return seen[key]

    m, d, ev = g7["m"], g7["d"], tuple(q["evidence"])
    start = value(m, d, ev)
    assert abs(start - q["validation"]["p:COUNT"]) < 0.002, (start, q["validation"]["p:COUNT"])
    grid = [(k, b, c) for k in (30, 100, 300) for b in (1.0, 1.5, 2.0) for c in (0.5, 0.3)]
    ev = max(grid, key=lambda x: value(m, d, x))
    d = max((30, 100, 300), key=lambda x: value(m, x, ev))
    m = max((g7["m"], 3 * g7["m"], 10 * g7["m"]), key=lambda x: value(x, d, ev))
    ev = max(grid, key=lambda x: value(m, d, x))
    fit, sr, tr = tables_of(m, ev[0])
    c = careers(test, sr, tr, {**g7, "m": m, "d": d})
    with card(to):
        r = ranks(fit, c, q, ev, q["strength"], every)
    res = {"locked": {"m": g7["m"], "d": g7["d"], "evidence": q["evidence"], "validation": start}, "wider": {"m": m, "d": d, "evidence": list(ev), "validation": value(m, d, ev)}, "all": seen, "test HR@5": {x: hit(r[v]) for x, v in lists.items()}}
    np.savez_compressed(to / f"grid_{s}.npz", names=np.array(list(lists)), ranks=np.stack([np.minimum(r[v], 30000).astype(np.int16) for v in lists.values()]))
    (to / f"grid_{s}.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    say(s, json.dumps(res["wider"]), json.dumps(res["test HR@5"]))

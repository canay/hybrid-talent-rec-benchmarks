# -*- coding: utf-8 -*-
"""The units of the study. Every unit is one training, one choice or one table and writes one file. A finished unit is checked by its hash and skipped.

python goal_run.py list [pattern]          units with their state
python goal_run.py open <stage>            names of the units of a stage that are not finished, one for each line
python goal_run.py run <unit>              run one unit
python goal_run.py freeze <protocol file>  the file states what will be tested, LOCK beside it holds its SHA-256. Writes the marker with the hashes of protocol, code, inputs, choices and networks, the test units need it. An old marker is never replaced
Stages  tune, over, seeds, look, choose, test
Environment: GOAL_DATA (arrays of goal_prep.py), GOAL_OUT (results), GOAL_FREEZE (marker, default GOAL_OUT/PLAN_FROZEN), GOAL_SMALL (share of the persons, for the smoke test only)
"""
import fnmatch
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import goal_models as M
from goal_lists import Engine, Submitted
from hcf_neural import read_unit, step_class, write_unit
from goal_mark import code_hashes, frozen, sha
from hcf_unit import Unit, finished, state

DATA, OUT = Path(os.environ.get("GOAL_DATA", "data/goal")), Path(os.environ.get("GOAL_OUT", "out"))
FREEZE = Path(os.environ.get("GOAL_FREEZE", str(OUT / "PLAN_FROZEN")))
SMALL = float(os.environ.get("GOAL_SMALL", "1"))
SOURCES, SEEDS = ("jobhop", "karrierewege"), (42, 43, 44, 45, 46)
EPOCHS, PATIENCE = 40, 2
NEXT = {"jobhop": {"width": 256, "drop": 0.3, "lr": 0.0003}, "karrierewege": {"width": 256, "drop": 0.3, "lr": 0.001}}  # settings of an earlier comparison on the same validation careers
GRID = {
    "arrival": [{"width": w, "drop": d, "lr": r} for w in (256, 128) for d in (0.3, 0.1) for r in (0.0003, 0.001)],
    "gcsl": [{"width": 256, "drop": d, "lr": r, "both": b, "warm": w} for b, w in ((True, False), (False, False), (True, True)) for d in (0.3, 0.1) for r in (0.0003, 0.001)],
    "over": [{"width": 256, "drop": d, "lr": r, "both": True} for d in (0.3, 0.1) for r in (0.0003, 0.001)],
    "sasrec": [{"width": w, "drop": d, "lr": 0.001, "blocks": b} for w in (256, 128) for d in (0.3, 0.1) for b in (1, 2)],
    "irn": [{"width": 256, "drop": d, "lr": r, "blocks": b} for r in (0.001, 0.0003) for d in (0.3, 0.1) for b in (1, 2)],
}
FAMILY = {"next": "CF", "arrival": "ARRIVAL", "gcsl": "GCSL", "irn": "IRN", "over": "OVER", "sasrec": "SASREC"}
POWER = (0.25, 0.35, 0.5, 0.75, 1.0)  # exponents of a value, the same choice for every value
SHARE = {0.25: 0.8, 0.35: 0.741, 0.5: 0.667, 0.75: 0.571, 1.0: 0.5}  # the same as share of the likelihood in w1 + w2 of TOPSIS, 1 / (1 + power)
W3 = {2: (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16), 1: (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1)}  # weight of the skills, Euclid and city block. The same weight pulls harder in the city block
TOLERANCE = 0.3  # points of HR@5 that the skills may cost on validation
STRENGTH = (1, 3, 10, 30, 100)  # shrinkage of the correction by observed arrivals
EVIDENCE = [(k, b, d) for k in (3, 10, 30) for b in (0.5, 0.75, 1.0) for d in (0.5, 0.7, 1.0)]
BLIND = ("POP", "CHAIN", "RULE", "COUNT", "GRU", "SASREC", "STEP", "CF")
NETS = ("n:GCSL", "n:IRN", "n:OVER", "n:OVERMIX")
LOOK = ([f"p:{b}" for b in BLIND] + list(NETS)
        + [f"x:COUNT:{v}:{l}" for v in ("cs", "cu", "p1", "c1", "p2", "p3", "mc", "path", "on", "sum", "g1", "b1", "z") for l in POWER] + [f"x:CF:{v}:{l}" for v in ("cs", "p1", "c1", "path", "g1", "n1", "b1", "z", "ms", "beam") for l in POWER]
        + [f"x:{b}:cs:{l}" for b in ("RULE", "GRU", "SASREC", "STEP") for l in POWER] + [f"s:COUNT:{a}" for a in (0.25, 0.5, 1, 2)] + [f"r:{k}" for k in (6, 8, 10, 20)]
        + [f"t:COUNT:{v}:{a}:{w}:{o}" for v, o in (("cs", 2), ("cs", 1), ("p1", 2), ("c1", 2)) for a in SHARE.values() for w in (0, *W3[o])] + [f"t:CF:{v}:{a}:{w}:2" for v in ("ms", "g1", "b1", "n1") for a in SHARE.values() for w in (0, *W3[2])])


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def units():
    u = {}
    for s in SOURCES:
        for x in SEEDS:
            u[f"net/{s}/next_s{x}"] = {"stage": "tune", "kind": "next", "source": s, "seed": x}
        for f, g in GRID.items():
            for k in range(len(g)):
                u[f"net/{s}/{f}_t{k}"] = {"stage": "tune" if f not in ("over", "gcsl") else "over", "kind": f, "source": s, "seed": 42, "grid": k}
            for x in SEEDS[1:]:
                u[f"net/{s}/{f}_s{x}"] = {"stage": "seeds", "kind": f, "source": s, "seed": x}
        u[f"look/{s}"] = {"stage": "look", "kind": "look", "source": s}
        for x in SEEDS:
            u[f"test/{s}_s{x}"] = {"stage": "test", "kind": "test", "source": s, "seed": x}
        u[f"extra/{s}"] = {"stage": "test", "kind": "extra", "source": s}
    u["choose"] = {"stage": "choose", "kind": "choose"}
    return u


def path_of(name):
    return OUT / (name + (".json" if name == "choose" else ".npz"))


def inputs(u):
    """Every file a unit reads. A change in one of them is a change of the unit."""
    s, k = u.get("source"), u["kind"]
    if k == "choose":
        return [path_of(f"look/{x}") for x in SOURCES]
    f = [DATA / f"{s}_fit.npz"]
    if k in ("over", "gcsl"):  # both can start from the CF network
        f.append(path_of(f"net/{s}/next_s{u['seed']}"))
    if k in ("look", "test", "extra"):
        x = u.get("seed", 42)
        f += [path_of(net_name(n, s, x)) for n in FAMILY] + [DATA / f"step_{s}_s{x}.npz", DATA / f"text_{s}.npz"]
    if k in ("test", "extra"):
        f += [path_of("choose"), FREEZE, DATA / f"{s}_test.npz"]
    return f


def code_of(u):
    """The programs a unit depends on. A network depends on its model, its training and nothing of the scoring, so a repair of the scoring does not touch it."""
    c = code_hashes()
    if u["kind"] in FAMILY:
        text = "".join(inspect.getsource(f) for f in (do_net, careers, blank)) + json.dumps([EPOCHS, PATIENCE])
        return {"goal_models.py": c["goal_models.py"], "training": hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()[:16]}
    return {k: v for k, v in c.items() if k not in ("goal_prep.py", "goal_tables.py", "rule_settings.json", "inputs.json")}


def identity(u):
    """One hash for the unit, its setting, its programs and every input file. The programs for the test arrays and for the tables do not enter."""
    miss = [str(f) for f in inputs(u) if not f.exists()]
    if miss:
        raise SystemExit(f"STOP, missing input {miss}")
    part = {"unit": u, "setting": setting(u) if u["kind"] in FAMILY else None, "code": code_of(u),
            "inputs": [sha(f) for f in inputs(u)], "small": SMALL}
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()


def is_done(name, u):
    """Completed, unchanged, and made from the present inputs. Inputs that are not there yet mean that it is open."""
    st = state(OUT, name)
    if st["state"] != "completed" or not path_of(name).exists():
        return False
    if any(not f.exists() for f in inputs(u)):
        return False
    if st.get("sha256") != sha(path_of(name)) or st.get("identity") != identity(u):
        raise SystemExit(f"STOP, {name} is finished but was changed or made from other inputs, somebody has to decide what happens to it")
    return True


# ---------------------------------------------------------------- data and networks


def arrays(name):
    z = np.load(DATA / f"{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def careers(f, split, device):
    q, p, n = {"train": ("tq", "tp", "nt"), "val": ("vq", "vp", "nv")}[split]
    c = M.Careers(f[q], f[p], f[n], f["vkeep"] if split == "val" else None, int(f["K"]), device)
    if SMALL < 1:  # smoke test
        m = int(SMALL * len(c.X))
        if split == "train":
            c.X, c.NEW, c.LEN = c.X[:m], c.NEW[:m], c.LEN[:m]
        c.keep = c.keep[c.keep < m]
    return c


def blank(kind, K, g, prior=None):
    if kind == "next":
        return M.Recurrent(K, g["width"], g["drop"])
    if kind == "arrival":
        return M.Arrival(K, g["width"], g["drop"])
    if kind in ("sasrec", "irn"):
        return M.Attention(K, g["width"], g["drop"], g["blocks"], kind == "irn")
    return M.GoalNet(K, g["width"], g["drop"], g["both"], prior)


def best_setting(kind, source):
    """Number of the best setting of the grid by the validation value of seed 42. Equal values go to the first one."""
    v = [read_unit(path_of(f"net/{source}/{kind}_t{k}"))[0]["best"] for k in range(len(GRID[kind]))]
    return int(np.argmin(v) if kind == "arrival" else np.argmax(v))


def setting(u):
    if u["kind"] == "next":
        return NEXT[u["source"]]
    return GRID[u["kind"]][u["grid"] if "grid" in u else best_setting(u["kind"], u["source"])]


def net_name(kind, source, seed):
    if kind == "next" or seed != 42:
        return f"net/{source}/{kind}_s{seed}"
    return f"net/{source}/{kind}_t{best_setting(kind, source)}"


def load_net(kind, source, seed, K, device, prior=None):
    m, w = read_unit(path_of(net_name(kind, source, seed)))
    n = blank(kind, K, m["setting"], prior)
    n.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    return n.to(device).eval()


def load_step(source, seed, device):
    _, w = read_unit(DATA / f"step_{source}_s{seed}.npz")
    n = step_class()()
    n.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    z = np.load(DATA / f"text_{source}.npz")
    return n.to(device).eval(), torch.from_numpy(z["history"]).float().to(device), torch.from_numpy(z["candidates"]).float().to(device), source == "jobhop"


def all_nets(source, seed, K, device):
    n = {"CF": load_net("next", source, seed, K, device)}
    for k in ("arrival", "gcsl", "irn", "sasrec"):
        n[FAMILY[k]] = load_net(k, source, seed, K, device)
    n["OVER"] = load_net("over", source, seed, K, device)
    n["STEP"] = load_step(source, seed, device)
    return n


# ---------------------------------------------------------------- work


def do_net(u, unit, f, device):
    M.seed_all(u["seed"])
    tr, va = careers(f, "train", device), careers(f, "val", device)
    g, kind = setting(u), u["kind"]
    prior = load_net("next", u["source"], u["seed"], tr.K, device) if kind == "over" else None
    net = blank(kind, tr.K, g, prior)
    if g.get("warm"):
        net = M.start_from(net, load_net("next", u["source"], u["seed"], tr.K, torch.device("cpu")))
    if kind == "arrival":
        net.b.data.copy_(M.arrival_base(tr).cpu())
    net = net.to(device)
    train = {"next": M.train_next, "sasrec": M.train_next, "arrival": M.train_arrival}.get(kind, M.train_goal)

    def say(x):
        unit.say(f"epoch {x['epoch']}", x)

    net, rec = train(net, tr, va, g["lr"], EPOCHS if SMALL == 1 else 2, PATIENCE, say)
    vals = [r["val"] for r in rec]
    meta = {"setting": g, "epochs": rec, "best": min(vals) if kind == "arrival" else max(vals), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            "parameters": sum(p.numel() for p in net.parameters())}
    return meta, {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


@torch.no_grad()
def mixture(e):
    """Maximum likelihood weight of the counted branch beside the network, over the real moves of the clean validation persons, both given that the person moves."""
    a, b = [], []
    for rows in torch.arange(len(e.pos), device=e.dev).split(512):
        x, last = e.history(rows)
        q = torch.arange(len(rows), device=e.dev)
        held, step = x[q, last], e.X[e.who[rows], e.t[rows]]
        g = torch.softmax(e.nets["CF"].logits(e.nets["CF"].states(x)[q, last]), 1)
        c = e.rule(rows, held, e.evidence)
        a.append(c[q, step] / (1 - c[q, held]))
        b.append(g[q, step] / (1 - g[q, held]))
    a, b, c = torch.cat(a).double(), torch.cat(b).double(), 0.5
    for _ in range(500):
        c = float((c * a / (c * a + (1 - c) * b)).mean())
    return c


def do_look(u, unit, f, device):
    """All settings that validation decides, seed 42."""
    s = u["source"]
    nets = all_nets(s, 42, int(f["K"]), device)
    sub = Submitted(f, device)
    val = {k: f[k] for k in ("vq", "vp", "vday", "pos", "person", "goals", "s", "r", "hx", "hw")}
    e = Engine(f, val, nets, device, 0.5, sub)
    rows = torch.nonzero((e.goals >= 0).any(1))[:, 0]
    some = np.random.default_rng(3)
    if SMALL < 1:
        rows = rows[: max(200, int(SMALL * len(rows)))]
    # strength, weight and decay of the evidence by HR@5 of the counted branch alone
    ev = {}
    for k in EVIDENCE:
        e.evidence = k
        ev[k] = float((e.run(["p:COUNT"], rows, size=256)["ranks"][0] <= 5).mean())
    e.evidence = max(ev, key=ev.get)
    c = e.mix = mixture(e)
    unit.say("evidence and mixture", {"evidence": e.evidence, "HR@5": round(100 * ev[e.evidence], 2), "mix": round(c, 4)})
    # strength of the correction by the log score of the forecast after all real moves of the clean validation persons, for the value and for the direct count alike
    moves = torch.arange(len(e.pos) if SMALL == 1 else max(200, int(SMALL * len(e.pos))), device=device)
    fc = {}
    for k in STRENGTH:
        a, _, _ = e.forecast({"cs": (e.corrected(k), "step"), "mc": (e.direct(k), "step")}, moves)
        fc[f"cs{k}"], fc[f"mc{k}"] = float(a["cs"].mean()), float(a["mc"].mean())
    e.strengths(*(max(STRENGTH, key=lambda k: fc[f"{t}{k}"]) for t in ("cs", "mc")))
    a, _, seen = e.forecast({"cu": (e.cu, "step"), "one": (e.one_move_scaled(), "step"), "p1": (e.P1, "step"), "usual": (e.frequency(), "left")}, moves)
    fc.update({k: float(v.mean()) for k, v in a.items()}, moves=len(moves), arrivals=float(seen.mean()))
    unit.say("strength", {"value": e.strength[0], "count": e.strength[1], "log score": {k: round(v, 4) for k, v in fc.items()}})
    # weights of the submitted model, blind to the goal, on a sample of steps
    pick = torch.from_numpy(np.sort(some.choice(rows.cpu().numpy(), min(15000, len(rows)), replace=False))).to(device)
    hit, n = {}, 0
    for q in pick.split(24):
        o = e.parts(q, ["p:COUNT"])
        x, last = e.history(q)
        held = x[torch.arange(len(q), device=device), last]
        cf, rl, user = sub.branches(x, last, held)
        n += len(o["y"])
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            top = sub.closeness(user, alpha)
            grid = [(a / 10, b / 10) for b in range(6) for a in range(8) if a + b <= 10]
            for a, b in grid:
                r = e.ranks((a * cf + b * rl + (1 - a - b) * top)[o["gi"]], o)
                hit[(alpha, a, b)] = hit.get((alpha, a, b), 0) + (r <= 5).sum()
    hit = {k: float(v) / n for k, v in hit.items()}
    best = max(hit, key=hit.get)
    sub.set(*best)
    unit.say("submitted", {"weights": best, "HR@5": round(100 * hit[best], 2)})
    names = LOOK + ["p:SUB"]
    out = e.run(names, rows)
    out["person"] = f["person"][out["row"]]
    props = [w for w in names if w.startswith("t:") or w == "p:COUNT" or w.startswith(("x:COUNT:cs", "x:CF:ms"))]
    small = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(5))[:20000].sort()[0].to(rows.device)]
    e2 = e.run(props, small, props=props)
    out["skill_names"], out["skill_mean"], out["skill_step_mean"] = e2["skill_names"], e2["skills"].mean(1), e2["skills_step"].mean(1)
    return {"mix": c, "strength": list(e.strength), "forecast": fc, "evidence": list(e.evidence), "evidence_grid": {str(k): round(100 * v, 3) for k, v in ev.items()}, "submitted": best, "submitted_grid": len(hit), "settings": {k: GRID[k][best_setting(k, s)] for k in GRID}, "instances": len(out["row"])}, out


def do_choose(u, unit):
    """Everything that validation decides, one file."""
    look = {s: read_unit(path_of(f"look/{s}")) for s in SOURCES}
    hr = {s: dict(zip([str(x) for x in a["names"]], (a["ranks"] <= 5).mean(1) * 100)) for s, (_, a) in look.items()}
    ll = {s: dict(zip([str(x) for x in a["loglik_names"]], a["loglik"].mean(1))) for s, (_, a) in look.items()}
    c = {"sources": {s: {k: m[k] for k in ("mix", "evidence", "strength", "forecast", "submitted", "settings")} for s, (m, _) in look.items()}}
    top = lambda s, names: max((n for n in names if n in hr[s]), key=lambda k: hr[s][k])
    x = lambda s, b, *v: top(s, [f"x:{b}:{k}:{l}" for k in v for l in POWER])
    for s in SOURCES:
        q = c["sources"][s]
        q["product"], q["product_one_move"], q["product_path"] = x(s, "COUNT", "cs"), x(s, "COUNT", "p1", "c1"), x(s, "COUNT", "path")
        q["product_plain"], q["product_two"], q["product_three"], q["product_count"] = (x(s, "COUNT", v) for v in ("cu", "p2", "p3", "mc"))
        q["goal_free"] = top(s, ["p:COUNT"] + [f"x:COUNT:{v}:{l}" for v in ("on", "sum") for l in POWER])
        q["product_network_look"] = x(s, "COUNT", "g1", "b1")
        q["product_network_value"], q["over"] = x(s, "COUNT", "z"), top(s, ["n:OVER", "n:OVERMIX"])
        q["network"], q["network_one_move"] = x(s, "CF", "ms"), x(s, "CF", "g1", "b1", "n1")
        q["network_z"], q["network_counted"], q["network_counted_one_move"], q["network_path"], q["network_beam"] = (x(s, "CF", *v) for v in (("z",), ("cs",), ("p1", "c1"), ("path",), ("beam",)))
        q["other_branches"] = [x(s, b, "cs") for b in ("RULE", "GRU", "SASREC", "STEP") if f"x:{b}:cs:1.0" in hr[s]]
        q["skills"], q["rec2inf"], q["goal_net"] = top(s, [f"s:COUNT:{a}" for a in (0.25, 0.5, 1, 2)]), top(s, [f"r:{k}" for k in (6, 8, 10, 20)]), top(s, ["n:GCSL", "n:IRN"])
        q["best_network"] = top(s, list(NETS) + [f"x:CF:{v}:{l}" for v in ("ms", "z", "b1", "g1", "n1", "beam", "cs", "p1", "c1", "path") for l in POWER])  # the best list that reads the goal and uses a network
    share = lambda s, b, v, w, o=2: top(s, [f"t:{b}:{v}:{a}:{w}:{o}" for a in SHARE.values()])

    def skill_weight(b, v, o, product):
        """The largest weight that costs at most 0.3 point of HR@5 against the product on both sources, the smallest one of the grid when none does."""
        ok = [w for w in W3[o] if all(hr[s][share(s, b, v, w, o)] >= hr[s][c["sources"][s][product]] - TOLERANCE for s in SOURCES)]
        c.setdefault("skill_weight_rule_met", {})[f"{b}:{v}:{o}"] = bool(ok)
        return max(ok) if ok else min(W3[o])

    w = {"topsis": skill_weight("COUNT", "cs", 2, "product"), "sum": skill_weight("COUNT", "cs", 1, "product"), "network": skill_weight("CF", "ms", 2, "network")}
    c["skill_weight"] = w
    for s in SOURCES:
        q = c["sources"][s]
        q["method"], q["method_no_skills"], q["sum"] = share(s, "COUNT", "cs", w["topsis"]), share(s, "COUNT", "cs", 0), share(s, "COUNT", "cs", w["sum"], 1)
        q["method_one_move"] = top(s, [share(s, "COUNT", v, w["topsis"]) for v in ("p1", "c1")])
        q["network_method"], q["network_method_one_move"] = share(s, "CF", "ms", w["network"]), top(s, [share(s, "CF", v, w["network"]) for v in ("g1", "b1", "n1")])
        q["validation"] = {k: round(float(hr[s][k]), 3) for k in hr[s]}
        q["validation_loglik"] = {k: round(float(ll[s][k]), 4) for k in ll[s]}
        m = look[s][1]
        q["validation_skills"] = dict(zip([str(k) for k in m["skill_names"]], [round(float(v), 4) for v in m["skill_mean"]]))
    return c


def test_lists(q):
    """Lists that are scored on the test persons."""
    pick = ("method", "method_one_move", "method_no_skills", "sum", "product", "product_plain", "product_one_move", "product_two", "product_three", "product_count", "product_path", "goal_free", "product_network_look", "product_network_value", "skills",
            "network_method", "network_method_one_move", "network", "network_one_move", "network_z", "network_counted", "network_counted_one_move", "network_path", "network_beam", "best_network", "rec2inf")
    a = [f"p:{b}" for b in (*BLIND, "SUB")] + list(NETS) + [q[k] for k in pick] + q["other_branches"] + ["x:COUNT:cs:1.0", "x:COUNT:p1:1.0"]
    return list(dict.fromkeys(a))


def check_marker():
    """The marker with every hash in it checked, code, choices, networks and input arrays."""
    z = frozen(FREEZE)
    for k, h in {"choose": z["choose"], **z["nets"]}.items():
        if sha(path_of(k)) != h:
            raise SystemExit(f"STOP, {k} differs from the frozen one")
    for k, h in z["data"].items():
        if sha(DATA / k) != h:
            raise SystemExit(f"STOP, {k} differs from the frozen one")
    return z


def test_engine(s, seed, f, device):
    q = json.loads(path_of("choose").read_text(encoding="utf-8"))["sources"][s]
    data = arrays(f"{s}_test")
    nets = all_nets(s, seed, int(f["K"]), device)
    e = Engine(f, data, nets, device, q["mix"], Submitted(f, device, *q["submitted"]))
    e.evidence = tuple(q["evidence"])
    e.strengths(*q["strength"])
    return q, data, e


def foreign_goals(f, goals, X, who, t, seed=11):
    """For the placebo. Every goal is replaced by the goal of another instance of the same tenth of goal frequency, neither held up to the step nor a true goal of the move.
    A tenth can hold few occupations. Where none of them is free the goal comes from all instances. Second value, the number of these cases."""
    rng = np.random.default_rng(seed)
    freq = f["later"].sum(0)
    r, c = np.nonzero(goals >= 0)
    g = goals[r, c]
    tenth = np.digitize(freq[g], np.quantile(freq[g], np.arange(0.1, 1, 0.1)))
    out, wide = goals.copy(), 0
    for d in range(10):
        m = np.flatnonzero(tenth == d)
        todo, new = m.copy(), np.empty(len(g), goals.dtype)
        for turn in range(200):
            if turn == 60:
                wide += len(todo)
            new[todo] = g[rng.choice(m if turn < 60 else len(g), len(todo))]
            past = (X[who[r[todo]]] == new[todo, None]) & (np.arange(X.shape[1])[None] <= t[r[todo], None])
            bad = past.any(1) | (goals[r[todo]] == new[todo, None]).any(1)
            todo = todo[bad]
            if not len(todo):
                break
        assert not len(todo), "no foreign goal found"
        out[r[m], c[m]] = new[m]
    return out, wide


def near_goals(f, goals, X, who, t, seed=12):
    """For the second placebo. Every goal is replaced by a goal of training careers that left the same occupation, drawn by how often they went on to it, neither held up to the step nor a true goal of the move.
    Where these careers offer none the draw follows the frequency over all careers. Second value, the number of these cases."""
    rng = np.random.default_rng(seed)
    N = f["later"].astype(np.float64)
    every = N.sum(0) + 1e-9
    out, wide, K = goals.copy(), 0, N.shape[1]
    for r in np.flatnonzero((goals >= 0).any(1)):
        c = np.flatnonzero(goals[r] >= 0)
        x = X[who[r], : t[r] + 1]
        w = N[x[-2]].copy()
        w[x], w[goals[r, c]] = 0, 0
        if w.sum() <= 0:
            wide += len(c)
            w = every.copy()
            w[x], w[goals[r, c]] = 0, 0
        out[r, c] = np.minimum(np.searchsorted(np.cumsum(w), rng.random(len(c)) * w.sum(), side="right"), K - 1)
    return out, wide


def do_test(u, unit, f, device):
    check_marker()
    q, data, e = test_engine(u["source"], u["seed"], f, device)
    names = test_lists(q)
    props = ["p:COUNT", "p:CF", q["product"], q["product_one_move"], q["method"], q["method_one_move"], q["method_no_skills"], q["sum"], q["skills"], q["network"], q["network_method"], q["goal_net"], q["best_network"]]
    out = e.run(names, props=[p for p in props if p in names], ties="p:COUNT")
    wide = {}
    for kind, draw in (("placebo", foreign_goals), ("near", near_goals)):
        other, wide[kind] = draw(f, data["goals"], e.X.cpu().numpy(), data["person"], e.t.cpu().numpy())
        e.swap = torch.from_numpy(other.astype(np.int64)).to(device)
        pl = e.run(["p:COUNT", q["method"], q["product"], "p:CF", q["network"]])  # the blind lists again, with the same steps allowed as in the foreign lists
        out[f"{kind}_names"], out[f"{kind}_ranks"] = pl["names"], pl["ranks"]
        assert (pl["row"] == out["row"]).all() and (pl["dist"] == out["dist"]).all()
    return {"lists": names, "instances": len(out["row"]), "drawn_from_all": wide, "seconds": round(time.time() - unit.t0)}, out


@torch.no_grad()
def do_extra(u, unit, f, device):
    """The value as a forecast after all real moves, and the look forward. No network takes part."""
    check_marker()
    q, data, e = test_engine(u["source"], 42, f, device)
    tables = {"cs": (e.cs, "step"), "cu": (e.cu, "step"), "mc": (e.mc, "step"), "one": (e.one_move_scaled(), "step"), "p1": (e.P1, "step"), "usual": (e.frequency(), "left")}
    score, bins, seen = e.forecast(tables)
    unit.say("forecast", {k: round(float(v.mean()), 4) for k, v in score.items()})
    meta, out = forward_look(e, f, data, q, unit)
    return meta, out | {"fc_names": np.array(list(tables)), "fc_score": np.stack([score[k] for k in tables]), "fc_bins": np.stack([bins[k] for k in tables]), "fc_seen": seen, "fc_person": data["person"]}


@torch.no_grad()
def forward_look(e, f, data, q, unit, number=20000):
    """For every goal g not held so far and drawn with the weight q(g | occupation held), was the step taken on the list for g, and was g reached later. Counted model, three lists and the blind one."""
    K, dv = e.K, e.dev
    steps = np.sort(np.random.default_rng(7).choice(len(data["pos"]), min(number, len(data["pos"])), replace=False))
    N = f["later"]
    q0 = N.sum(0) / N.sum()
    usual = torch.from_numpy(((N + 20 * q0[None]) / (N.sum(1, keepdims=True) + 20)).astype(np.float32)).to(dv)
    S = (e.A @ e.A.T / e.size[:, None]).T  # step by goal
    look = {"p1": e.P1, "c1": e.Pm, "cs": e.cs}
    ln = {k: torch.log(v.clamp(min=1e-9)) for k, v in look.items()}
    scale = lambda v: ((v - np.log(1e-6)) / -np.log(1e-6)).clamp(0, 1)
    names = ["blind", q["product_one_move"], q["product"], q["method_one_move"], q["method"]]
    F, R = np.zeros((len(steps), len(names))), np.zeros((len(steps), len(names)))
    base = np.zeros(len(steps))
    seq, ptr = data["vq"].astype(np.int64), data["vp"]
    for k, m in enumerate(steps):
        row = torch.tensor([int(m)], device=dv)
        x, last = e.history(row)
        held, step = int(x[0, last[0]]), int(e.X[e.who[row], e.t[row]][0])
        p_ = e.rule(row, torch.tensor([held], device=dv), e.evidence)[0]
        lp = torch.log((p_ / (1 - p_[held])).clamp(min=1e-9))
        free = torch.ones(K, dtype=torch.bool, device=dv)
        free[torch.unique(x[0])] = False
        free[step] = False
        w = usual[held] * free
        w = w / w.sum()
        y = torch.zeros(K, device=dv)
        later = seq[data["pos"][m] + 1: ptr[data["person"][m] + 1]]
        if len(later):
            y[torch.from_numpy(later).to(dv)] = 1
        y = y * free
        base[k] = float((w * y).sum())
        for j, n in enumerate(names):
            p = n.split(":")
            if n == "blind":
                s = lp[:, None].expand(K, K).clone()
            elif p[0] == "x":
                s = lp[:, None] + float(p[3]) * ln[p[2]]
            else:
                s = closeness(scale(lp)[:, None], scale(ln[p[2]]), S, float(p[3]), float(p[4]))
            s[held] = -1e9
            s.fill_diagonal_(-1e9)
            on = (((s > s[step][None]) | ((s == s[step][None]) & (e.key < e.key[step])[:, None])).sum(0) < 5).float()  # ties as in Engine.ranks
            F[k, j], R[k, j] = float((w * on).sum()), float((w * on * y).sum())
        if k % 2000 == 0:
            unit.say(f"look forward {k}")
    return {"names": names, "steps": len(steps)}, {"step": steps, "person": data["person"][steps], "follow": F, "arrive": R, "base": base}


def closeness(zl, zv, S, w1, w3):
    w = ((1 - w3) * w1, (1 - w3) * (1 - w1), w3)
    up = torch.sqrt((w[0] * zl) ** 2 + (w[1] * zv) ** 2 + (w[2] * S) ** 2)
    dn = torch.sqrt((w[0] * (1 - zl)) ** 2 + (w[1] * (1 - zv)) ** 2 + (w[2] * (1 - S)) ** 2)
    return up / (up + dn)


def run(name):
    u = units()[name]
    ident, res = identity(u), path_of(name)
    if finished(OUT, name, res, ident):
        print(name, "finished before", flush=True)
        return
    device = dev()
    torch.set_num_threads(2)
    with Unit(OUT, name, res, identity=ident) as unit:
        if u["kind"] == "choose":
            c = do_choose(u, unit)
            res.parent.mkdir(parents=True, exist_ok=True)
            tmp = res.with_suffix(".part")
            tmp.write_text(json.dumps(c, indent=1), encoding="utf-8")
            os.replace(tmp, res)
            return
        f = arrays(f"{u['source']}_fit")
        work = {"look": do_look, "test": do_test, "extra": do_extra}.get(u["kind"], do_net)
        meta, out = work(u, unit, f, device)
        write_unit(res, {"unit": name, "seed": u.get("seed"), **meta, "host": platform.node(), "torch": torch.__version__, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code": code_hashes()}, **out)


def freeze(protocol):
    if FREEZE.exists():
        raise SystemExit(f"STOP, {FREEZE} exists and is never replaced")
    u = units()
    before = [k for k, v in u.items() if v["stage"] != "test"]
    miss = [k for k in before if not is_done(k, u[k])]
    if miss:
        raise SystemExit(f"STOP, not finished: {miss}")
    if any(DATA.glob("*_test.npz")) and SMALL == 1:
        raise SystemExit("STOP, test arrays are here before the marker")
    lock = Path(protocol).resolve().parent / "LOCK"
    if SMALL == 1 and (not lock.exists() or lock.read_text().strip() != sha(protocol)):
        raise SystemExit("STOP, the protocol file is not the locked text")
    data = sorted(p for p in DATA.glob("*.npz") if not p.name.endswith("_test.npz"))
    z = {"small": SMALL, "protocol": Path(protocol).name, "protocol_sha256": sha(protocol), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "code": code_hashes(), "choose": sha(path_of("choose")), "nets": {k: sha(path_of(k)) for k in before if k.startswith("net/")},
         "look": {k: sha(path_of(k)) for k in before if k.startswith("look/")}, "data": {p.name: sha(p) for p in data}}
    FREEZE.write_text(json.dumps(z, indent=1), encoding="utf-8")
    print("frozen", FREEZE, sha(FREEZE), "protocol", z["protocol_sha256"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list":
        for k in units():
            if len(a) < 2 or fnmatch.fnmatch(k, a[1]):
                s = state(OUT, k)
                print(k, s["state"], s.get("seconds", ""))
    elif a[0] == "open":
        for k, v in units().items():
            if v["stage"] == a[1] and not is_done(k, v):
                print(k)
    elif a[0] == "run":
        run(a[1])
    elif a[0] == "freeze":
        freeze(a[1])
    else:
        raise SystemExit(__doc__)

# -*- coding: utf-8 -*-
"""All stages from the first training to the tables on two made-up sources, on the processor. The bookkeeping is tried as well, stale files, a second marker, closed test persons.

pytest tests/test_pipeline.py     (about a minute)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True
import goal_lists as L  # noqa: E402
import goal_mark as G  # noqa: E402
import goal_prep as P  # noqa: E402
import goal_run as R  # noqa: E402
import goal_tables as T  # noqa: E402
import hcf_counts as C  # noqa: E402
import hcf_neural as N  # noqa: E402
from hcf_data import isco_groups  # noqa: E402
from test_goal import CODES, K, LABELS, make  # noqa: E402


def toy(folder, s, seed):
    """fit and test arrays in the form of goal_prep.py, text tables and STEP weights with random numbers."""
    rng = np.random.default_rng(seed)
    groups = isco_groups(CODES)
    tq, tp = make(500, seed)
    vq, vp = make(260, seed + 1)
    xq, xp = make(240, seed + 2)
    Mo = C.Models(C.Counts(tq, tp, K, groups))
    sr, Q, _ = Mo.first(3)
    tr = Mo.returns(3)
    A = rng.random((K, 30)) < 0.3
    titles = [[f"skill {j} data" if j % 3 else f"skill {j}" for j in np.flatnonzero(A[i])] for i in range(K)]
    nt = P.first_held(tq, tp)
    arrived, held, moves = P.returns_after(tq, tp, nt, K)

    def part(q, p):
        new, keep = P.first_held(q, p), np.ones(len(p) - 1, bool)
        keep[::11] = False
        pos, person, goals = P.steps_of(q, p, new, keep, int(np.diff(p).max()) - 2)
        a, b, c, d = P.rule_parts(q, p[person], pos, sr, tr, 3.0, 10.0, 0.7, int(np.diff(p).max()))
        return {"vq": q, "vp": p, "nv": new, "vkeep": keep, "pos": pos, "person": person, "goals": goals, "s": a, "r": b, "hx": c, "hw": d, "vday": np.cumsum(rng.integers(20, 900, len(q))).astype(np.int32)}

    ev = {f"E{k}": P.evidence(tq, tp, K, groups, 3, float(k))[1].astype(np.float32) for k in P.KAPPA}
    mv = np.flatnonzero(np.append(False, tq[1:] != tq[:-1]) & ~np.isin(np.arange(len(tq)), tp[:-1]))
    np.savez(folder / f"{s}_fit.npz", K=K, arrived=arrived.astype(np.float32), open=(moves[:, None] - held).astype(np.float32), tq=tq, tp=tp, nt=nt, key=Mo.c.key, pop=Mo.c.pop, Q=Q.astype(np.float32), on=P.goes_on(tq, tp, K, groups, 3), Qnew=P.evidence(tq, tp, K, groups, 3, 3.0)[0].astype(np.float32), **ev, isco=groups,
             left=np.bincount(tq[mv - 1], minlength=K).astype(np.float32), later=P.later_goals(tq, tp, nt, K), skills=np.packbits(A, axis=1), nskills=A.shape[1], labels=np.array(LABELS), codes=np.array(CODES), **part(vq, vp),
             **P.submitted_parts("karrierewege", tq, tp, K, groups, LABELS, titles, [""] * K))
    np.savez(folder / f"text_{s}.npz", history=rng.normal(size=(K, 768)).astype(np.float32), candidates=rng.normal(size=(K, 768)).astype(np.float32))
    for x in R.SEEDS:
        net = N.step_class()()
        N.write_unit(folder / f"step_{s}_s{x}.npz", {}, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    return part(xq, xp) | {"unit": np.arange(240) // 2, "old": np.arange(240) % 9 == 0}


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Runs every stage once."""
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("goal")
    data, out = root / "data", root / "out"
    data.mkdir(), out.mkdir()
    test = {s: toy(data, s, 10 * i + 1) for i, s in enumerate(R.SOURCES)}
    small = lambda g: [{**x, "width": 8} for x in (g[0], g[-1])]  # the last one of the cloning network starts from the CF network
    mp.setattr(R, "GRID", {k: small(v) for k, v in R.GRID.items()})
    mp.setattr(R, "NEXT", {s: {"width": 8, "drop": 0.1, "lr": 0.01} for s in R.SOURCES})
    mp.setattr(R, "EPOCHS", 2)
    mp.setattr(R, "EVIDENCE", R.EVIDENCE[:3])
    mp.setattr(R, "DATA", data), mp.setattr(R, "OUT", out), mp.setattr(R, "FREEZE", out / "PLAN_FROZEN")
    # thirteen steps are too few for the hundred most likely ones and a beam of ten
    beam = L.Engine.beam
    mp.setattr(L, "STEPS", 6), mp.setattr(L.Engine, "beam", lambda self, h, items, goals: beam(self, h, items, goals, width=4, hops=3))
    mp.setattr(R, "W3", {2: (0.06, 0.1), 1: (0.05, 0.1)})
    few = {"0.06", "0.1", "0.05", "0"}
    mp.setattr(R, "LOOK", [w for w in R.LOOK if (not w.startswith("r:") or w == "r:6") and (w[0] != "t" or (w.split(":")[4] in few and (w.split(":")[5], w.split(":")[4]) not in (("2", "0.05"), ("1", "0.06"))))])
    u = R.units()
    for stage in ("tune", "over", "seeds", "look", "choose"):
        for k, v in u.items():
            if v["stage"] == stage:
                assert not R.is_done(k, v)
                R.run(k)
                assert R.is_done(k, v)
    with pytest.raises(SystemExit, match="not frozen"):
        R.check_marker()
    text = root / "protocol.md"
    text.write_text("made up")
    with pytest.raises(SystemExit, match="not the locked text"):
        R.freeze(text)
    (root / "LOCK").write_text(G.sha(text) + "\n")
    R.freeze(text)
    with pytest.raises(SystemExit, match="never replaced"):
        R.freeze(text)
    for s, a in test.items():
        np.savez(data / f"{s}_test.npz", **a)
    for k, v in u.items():
        if v["stage"] == "test":
            R.run(k)
    yield {"data": data, "out": out, "units": u}
    mp.undo()


def test_look_uses_the_chosen_weights(done):
    """The submitted model is scored with the weights that were chosen, the evidence with the chosen strength."""
    for s in R.SOURCES:
        m, a = N.read_unit(done["out"] / f"look/{s}.npz")
        hr = 100 * float((a["ranks"][a["names"].tolist().index("p:SUB")] <= 5).mean())
        f = R.arrays(f"{s}_fit")
        e = L.Engine(f, f, R.all_nets(s, 42, K, R.dev()), R.dev(), m["mix"], L.Submitted(f, R.dev(), *m["submitted"]))
        assert abs(hr - 100 * float((e.run(["p:SUB"])["ranks"][0] <= 5).mean())) < 1e-9
        assert max(m["evidence_grid"].values()) == m["evidence_grid"][str(tuple(m["evidence"]))]
        # the strength of the correction has the best log score, and the lists were scored with it
        fc = {k: float(e.forecast({"x": (e.corrected(k), "step")})[0]["x"].mean()) for k in R.STRENGTH}
        assert max(fc, key=fc.get) == m["strength"][0] and abs(fc[10] - m["forecast"]["cs10"]) < 1e-6
        e.evidence = tuple(m["evidence"])
        e.strengths(*m["strength"])
        k = a["names"].tolist().index("x:COUNT:cs:0.5")
        assert (e.run(["x:COUNT:cs:0.5"])["ranks"][0] == a["ranks"][k]).all()


def test_test_files_and_placebo(done):
    """The same rows for every seed, counted lists without a seed, and a placebo that is compared with blind lists under the same mask (CC-02)."""
    c = json.loads((done["out"] / "choose.json").read_text())
    for s in R.SOURCES:
        z = [N.read_unit(done["out"] / f"test/{s}_s{x}.npz")[1] for x in R.SEEDS]
        t = np.load(done["data"] / f"{s}_test.npz")
        assert len(z[0]["row"]) == int((t["goals"] >= 0).sum())
        n = z[0]["names"].tolist()
        q = c["sources"][s]
        for w in ("p:COUNT", q["method"], q["product"], q["product_one_move"]):
            assert all((a["ranks"][n.index(w)] == z[0]["ranks"][n.index(w)]).all() for a in z)
        assert any((a["ranks"][n.index("p:GRU")] != z[0]["ranks"][n.index("p:GRU")]).any() for a in z[1:])
        pn = z[0]["placebo_names"].tolist()
        assert pn[0] == "p:COUNT" and (z[0]["placebo_ranks"][0] <= z[0]["ranks"][n.index("p:COUNT")]).all()
        assert (z[0]["near_ranks"][0] <= z[0]["ranks"][n.index("p:COUNT")]).all() and (z[0]["near_ranks"] != z[0]["placebo_ranks"]).any()
        k = z[0]["ranks"][n.index("p:COUNT")]
        assert (z[0]["ties"][0] <= k).all() and (k <= z[0]["ties"].sum(0)).all()


def test_tables(done, tmp_path, monkeypatch):
    """The numbers of the tables against plain means, and an interval that holds its estimate."""
    monkeypatch.setattr(T, "DRAWS", 200)
    monkeypatch.setattr(T, "ict", lambda s, d: np.array([1, 2, 6]))
    c = json.loads((done["out"] / "choose.json").read_text())
    for s in T.SOURCES:
        r = T.tables(done["out"], done["data"], s, c["sources"][s])
        z = [N.read_unit(done["out"] / f"test/{s}_s{x}.npz")[1] for x in T.SEEDS]
        n = z[0]["names"].tolist()
        for w in ("p:STEP", c["sources"][s]["method"]):
            k = n.index(w)
            assert abs(r["lists"][w]["HR@5"]["est"] - np.mean([100 * (a["ranks"][k] <= 5).mean() for a in z])) < 1e-6
            nd = np.mean([[100 / np.log2(v + 1) if v <= 5 else 0 for v in a["ranks"][k]] for a in z])
            assert abs(r["lists"][w]["NDCG@5"] - nd) < 1e-6
        a, b = (np.mean([100 * (x["ranks"][n.index(w)] <= 5).mean() for x in z]) for w in (c["sources"][s]["method"], "p:COUNT"))
        h1 = r["tests"]["H1 method minus CF"]
        assert abs(h1["est"] - (a - b)) < 1e-6 and h1["low"] <= h1["est"] <= h1["high"]
        assert sum(r["by_distance"]) == r["instances"] and r["forward"]["steps"] > 0
        p = [t["p"] for t in r["tests"].values() if "holm" in t]
        assert all(t["holm"] >= t["p"] - 1e-12 for t in r["tests"].values() if "holm" in t) and len(p) == 19
        assert T.show({s: r}, c).count("|") > 100
        # over persons, contrast by distance and the persons of the submitted version, by hand
        t = np.load(done["data"] / f"{s}_test.npz")
        row, dist = z[0]["row"], z[0]["dist"]
        v = np.mean([100.0 * ((x["ranks"][n.index(c["sources"][s]["method"])] <= 5).astype(float) - (x["ranks"][n.index("p:COUNT")] <= 5)) for x in z], 0)
        who = t["person"][row]
        assert abs(h1["over persons"]["est"] - np.mean([v[who == p_].mean() for p_ in np.unique(who)])) < 1e-6
        assert abs(h1["distance three and more minus one"]["est"] - (v[dist >= 3].mean() - v[dist == 1].mean())) < 1e-6
        assert abs(h1["without persons of the submitted version"]["est"] - v[~t["old"][who]].mean()) < 1e-6
        m, e = N.read_unit(done["out"] / f"extra/{s}.npz")
        k = e["fc_names"].tolist()
        assert abs(r["tests"]["S1a forecast, z minus frequency"]["est"] - (e["fc_score"][k.index("cs")] - e["fc_score"][k.index("usual")]).mean()) < 1e-5
        assert len(e["fc_person"]) == len(t["pos"]) and r["forecast"]["calibration"]["cs"]["expected over observed"] == pytest.approx(e["fc_bins"][0][1].sum() / e["fc_seen"].sum())
    assert T.pvalue(0.4, 0.1, "more", 0.0) < 1e-4 < T.pvalue(-0.4, 0.1, "more", -0.5) < 0.5 and T.pvalue(0.0, 0.1, "within", 0.3) < 0.01 < T.pvalue(0.25, 0.1, "within", 0.3) and T.pvalue(-1.0, 0.1, "less", 0.0) < 1e-9 and T.pvalue(0.2, 0.1, "less", 0.0) == 1.0
    assert abs(T.pvalue(0.196, 0.1, "two", 0.0) - 0.05) < 1e-3 and abs(T.pvalue(0.196, 0.1, "more", 0.0) - 0.05) < 1e-3
    assert T.holm([{"p": 0.01}, {"p": 0.04}, {"p": 0.03}]) == pytest.approx([0.03, 0.06, 0.06])


def test_tables_take_only_the_results_of_the_plan(done):
    """The table program stops at a changed or unfinished unit, at other choices and at the marker of a rehearsal."""
    out = done["out"]
    names, marker = [k for k, v in done["units"].items() if v["stage"] == "test"], out / "PLAN_FROZEN"
    assert len(names) == 12 and G.finished_units(out, marker, names)["small"] == 1
    f = out / "test/karrierewege_s45.npz"
    keep = f.read_bytes()
    f.write_bytes(keep + b"x")
    with pytest.raises(SystemExit, match="karrierewege_s45"):
        G.finished_units(out, marker, names)
    f.write_bytes(keep)
    st = out / "status/extra_jobhop.json"
    old = st.read_text()
    st.write_text(old.replace("completed", "running"))
    with pytest.raises(SystemExit, match="extra/jobhop"):
        G.finished_units(out, marker, names)
    st.write_text(old)
    other = out / "OTHER"
    other.write_text(marker.read_text().replace('"small": 1.0', '"small": 0.01'))
    with pytest.raises(SystemExit, match="share of the careers"):
        G.finished_units(out, other, names)
    z = json.loads(marker.read_text())
    z["code"]["goal_run.py"] = "0"
    other.write_text(json.dumps(z))
    with pytest.raises(SystemExit, match="other code"):
        G.finished_units(out, other, names)
    other.unlink()


def test_changed_inputs_stop_the_run(done):
    """CC-03 to CC-05. A network, an array or a choice that changes after it was used is found, before and after the marker."""
    u, out, data = done["units"], done["out"], done["data"]
    k = "look/jobhop"
    f = out / "net/jobhop/next_s42.npz"
    old = f.read_bytes()
    m, w = N.read_unit(f)
    N.write_unit(f, {**m, "again": 1}, **w)
    with pytest.raises(SystemExit, match="made from other inputs"):
        R.is_done(k, u[k])
    with pytest.raises(SystemExit, match="differs from the frozen"):
        R.check_marker()
    f.write_bytes(old)
    assert R.is_done(k, u[k]) and R.check_marker()
    c = out / "choose.json"
    keep = c.read_bytes()
    c.write_bytes(keep + b" ")
    with pytest.raises(SystemExit, match="differs from the frozen"):
        R.check_marker()
    c.write_bytes(keep)
    s = data / "step_jobhop_s42.npz"
    shutil.move(s, data / "away.bin")
    assert not R.is_done(k, u[k])
    with pytest.raises(SystemExit, match="missing input"):
        R.identity(u[k])
    shutil.move(data / "away.bin", s)
    assert R.is_done("test/jobhop_s42", u["test/jobhop_s42"])
    t = G.code_hashes()
    assert "rule_settings.json" in t and "goal_prep.py" in t and "step_model.py" in t

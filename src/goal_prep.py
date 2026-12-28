# -*- coding: utf-8 -*-
"""Arrays for all programs, made from the careers that hcf_data.py has prepared. No identifier of a resume enters them.

python goal_prep.py fit <source>    training and validation careers, everything that is learned by counting on the training file
python goal_prep.py test <source>   test careers, only with the marker of the frozen plan (GOAL_FREEZE)

A step is a real move of a career, a goal an occupation held for the first time after the step. Column h - 1 of `goals` holds the goal h records after the step, -1 without one.
Environment: HCF_DATA, HCF_PREP (as hcf_data.py), GOAL_DATA (output folder), GOAL_FREEZE (marker).
"""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

import hcf_counts as C
import hcf_data as D
from goal_mark import frozen

GOAL = Path(os.environ.get("GOAL_DATA", str(D.DATA / "goal")))
FREEZE = Path(os.environ.get("GOAL_FREEZE", "PLAN_FROZEN"))
# settings of the counted rule, chosen earlier on the same clean validation careers
RULE = json.loads((Path(__file__).resolve().parent / "rule_settings.json").read_text(encoding="utf-8"))
KAPPA = (3, 10, 30)  # strength of the shrinkage of the evidence table, chosen on validation
# word lists of the earlier form of the model, one set for each source (data/get_karrierewege.py and earlier_form/src/prepare_jobhop_benchmark.py)
DIGITAL = ("software", "program", "coding", "developer", "web", "database", "data", "cloud", "devops", "security", "cyber", "network", "system", "ict", "digital", "ai", "machine learning", "analytics", "robot",
           "automation", "embedded", "iot", "blockchain")
INNOVATION = ("ai", "artificial intelligence", "machine learning", "cloud", "devops", "cyber", "security", "robot", "automation", "embedded", "iot", "blockchain", "data")
LEVEL = ((("chief", "head", "director"), 1.0), (("manager", "architect", "lead"), 0.8), (("consultant", "scientist"), 0.6), (("engineer", "developer", "analyst", "administrator"), 0.45), (("technician", "operator", "designer", "trainer"), 0.3))

J_DIGITAL = ("software", "developer", "ict", "system", "network", "data", "database", "security", "cyber", "cloud", "web", "digital", "computer", "analytics", "automation", "robot", "embedded", "blockchain", "mobile", "interface", "architect")
J_INNOVATION = ("ai", "artificial intelligence", "machine learning", "cloud", "security", "cyber", "blockchain", "embedded", "robot", "automation", "data", "digital", "mobile")
J_LEVEL = ((("chief", "head"), 1.0), (("manager", "architect", "officer"), 0.8), (("consultant", "scientist", "auditor"), 0.6), (("engineer", "developer", "analyst", "administrator"), 0.45), (("technician", "tester", "trainer"), 0.3))
STOP = {"that", "with", "from", "this", "their", "they", "them", "into", "such"}


@njit(cache=True)
def first_held(seq, ptr):
    """True where the occupation is held for the first time in the career."""
    new = np.ones(len(seq), np.bool_)
    for p in range(len(ptr) - 1):
        for k in range(ptr[p], ptr[p + 1]):
            for x in range(ptr[p], k):
                if seq[x] == seq[k]:
                    new[k] = False
                    break
    return new


@njit(cache=True)
def rule_parts(seq, start, pos, s_i, t_i, sa, sd, b, width):
    """Parts of the counted rule for a history that ends before pos. Stay chance, return chance, earlier occupations and their weights, which add up to one."""
    n = len(pos)
    s, r = np.zeros(n, np.float32), np.zeros(n, np.float32)
    ix, w = np.full((n, width), -1, np.int32), np.zeros((n, width), np.float32)
    for m in range(n):
        a, t = start[m], pos[m]
        i = seq[t - 1]
        S = U = v = 0
        for k in range(a + 1, t):
            if seq[k] == seq[k - 1]:
                S += 1
                continue
            possible = back = False
            for x in range(a, k - 1):
                if seq[x] != seq[k - 1]:
                    possible = True
                    if seq[x] == seq[k]:
                        back = True
            if possible:
                v += 1
                U += back
        s[m] = (S + sa * s_i[i]) / (t - a - 1 + sa)
        c, tot = 0, 0.0
        for k in range(t - 2, a - 1, -1):
            e = seq[k]
            if e == i:
                continue
            seen = False
            for x in range(c):
                if ix[m, x] == e:
                    seen = True
                    break
            if seen:
                continue
            ix[m, c] = e
            w[m, c] = b ** (t - 1 - k)
            tot += w[m, c]
            c += 1
        if c:
            r[m] = (U + sd * t_i[i]) / (v + sd)
            for x in range(c):
                w[m, x] /= tot
    return s, r, ix, w


@njit(cache=True)
def rule_targets(seq, start, pos, s_i, t_i, Q, sa, sd, b):
    """Probability that the counted rule gives to the record that followed."""
    out, row = np.empty(len(pos)), np.empty(Q.shape[0])
    for m in range(len(pos)):
        C._score_t7(seq, start[m], pos[m], s_i, t_i, Q, sa, sd, b, row)
        out[m] = row[seq[pos[m]]]
    return out


@njit(cache=True)
def first_moves(seq, ptr, K):
    """Moves to an occupation never held before. N[i, j] counts them by the occupation left. A[e, i] counts how often e was held earlier (not now) when such a move was made out of i, O[e, j] how often it then went to j."""
    N, A, O = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K))
    for p in range(len(ptr) - 1):
        a, b = ptr[p], ptr[p + 1]
        for t in range(a + 1, b):
            i, j = seq[t - 1], seq[t]
            if i == j:
                continue
            old = False
            for k in range(a, t - 1):
                if seq[k] == j:
                    old = True
                    break
            if old:
                continue
            N[i, j] += 1
            for k in range(a, t - 1):
                e = seq[k]
                if e == i:
                    continue
                again = False  # every earlier occupation counts once
                for x in range(k + 1, t - 1):
                    if seq[x] == e:
                        again = True
                        break
                if not again:
                    A[e, i] += 1
                    O[e, j] += 1
    return N, A, O


def evidence(seq, ptr, K, groups, m, kappa):
    """Rows of first moves, smoothed down the ISCO levels like the rows of the counted rule, and the evidence table of earlier occupations.
    E[e, j] is the log of (observed + kappa u) / (expected + kappa), where expected uses the occupation left alone and u is the same ratio one ISCO level up for both occupations, one at the top."""
    N, A, O = first_moves(seq, ptr, K)
    c = C.Counts(seq, ptr, K, groups)
    c.M, c.moves = N, N.sum(1)
    Q = c.move_rows(m)
    X = A @ Q
    L = np.ones((K, K))
    for lev in (3, 2, 1, 0):
        g = groups[:, lev]
        n = int(g.max()) + 1
        Z = np.zeros((n, K))
        Z[g, np.arange(K)] = 1.0
        first = np.array([np.flatnonzero(g == x)[0] for x in range(n)])
        L = ((Z @ O @ Z.T + kappa * L[np.ix_(first, first)]) / (Z @ X @ Z.T + kappa))[np.ix_(g, g)]
    return Q, np.log((O + kappa * L) / (X + kappa))


def goes_on(seq, ptr, K, groups, m):
    """Chance that another real move follows after a move into j, smoothed down the ISCO levels with the m of the counted rule."""
    first = np.zeros(len(seq), bool)
    first[ptr[:-1]] = True
    at = np.flatnonzero(~first & np.append(False, seq[1:] != seq[:-1]))
    person = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))[at]
    last = np.append(person[1:] != person[:-1], True)
    den, num = np.bincount(seq[at], minlength=K).astype(float), np.bincount(seq[at], ~last, minlength=K).astype(float)
    up = np.full(K, num.sum() / den.sum())
    for lev in (3, 2, 1, 0):
        g = groups[:, lev]
        up = (np.bincount(g, num)[g] + m * up) / (np.bincount(g, den)[g] + m)
    return (num + m * up) / (den + m)


@njit(cache=True)
def returns_after(seq, ptr, new, K):
    """What the careers show after a real move into j. arrived[j, g] counts these moves when g was held for the first time later, held[j, g] when g had been held up to then, moves[j] all of them."""
    arrived, held, moves = np.zeros((K, K)), np.zeros((K, K)), np.zeros(K)
    for p in range(len(ptr) - 1):
        for t in range(ptr[p] + 1, ptr[p + 1]):
            if seq[t] == seq[t - 1]:
                continue
            j = seq[t]
            moves[j] += 1
            for k in range(ptr[p], ptr[p + 1]):
                if new[k]:
                    if k <= t:
                        held[j, seq[k]] += 1
                    else:
                        arrived[j, seq[k]] += 1
    return arrived, held, moves


@njit(cache=True)
def family_bandit(seq, ptr, fam, F, rate, negative, draws, passes, seed):
    """Family table of the earlier form. Positive update for the family that followed, two sampled families get the negative reward."""
    np.random.seed(seed)
    Q = np.zeros((F, F))
    for _ in range(passes):
        for p in range(len(ptr) - 1):
            for k in range(ptr[p] + 1, ptr[p + 1]):
                s, a = fam[seq[k - 1]], fam[seq[k]]
                Q[s, a] += rate * (1.0 - Q[s, a])
                x = -1
                for _d in range(draws):
                    n = np.random.randint(F - 1)
                    n += n >= a
                    while n == x:
                        n = np.random.randint(F - 1)
                        n += n >= a
                    x = n
                    Q[s, n] += rate * (negative - Q[s, n])
    return Q


def steps_of(seq, ptr, new, keep, far):
    """Real moves of the kept persons, their person, and the goals behind them."""
    pos, person = D.instances(ptr, keep=keep)
    end = ptr[person + 1]
    mv = seq[pos] != seq[pos - 1]
    pos, person, end = pos[mv], person[mv], end[mv]
    g = np.full((len(pos), far), -1, np.int32)
    for h in range(1, far + 1):
        ok = pos + h < end
        at = pos[ok] + h
        g[ok, h - 1] = np.where(new[at], seq[at], -1)
    return pos, person, g


def later_goals(seq, ptr, new, K):
    """How often careers that move away from i went on to hold g for the first time after that step."""
    pos, _, g = steps_of(seq, ptr, new, None, int(np.diff(ptr).max()) - 2)
    N = np.zeros((K, K), np.float32)
    r, c = np.nonzero(g >= 0)
    np.add.at(N, (seq[pos[r] - 1], g[r, c]), 1)
    return N


def skills(codes):
    """Essential skills of ESCO 1.1.2 for every candidate, as a table of 0 and 1, their titles, and the English description of the occupation."""
    ess, text = {}, {}
    for f in sorted((D.DATA / "esco_v1.1.2/full").glob("page_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = d.get("_embedded", {}).get("results") if "_embedded" in d else d.get("results", d)
        for x in rows if isinstance(rows, list) else list(rows.values()):
            x = x.get("resource", x) if isinstance(x, dict) else {}
            if x.get("code") is not None:
                ess[str(x["code"])] = {y["uri"]: str(y.get("title", "")) for y in x.get("_links", {}).get("hasEssentialSkill", [])}
                text[str(x["code"])] = str(((x.get("description") or {}).get("en") or {}).get("literal", ""))
    at = {u: i for i, u in enumerate(sorted(set().union(*(set(v) for v in ess.values()))))}
    A = np.zeros((len(codes), len(at)), bool)
    for i, c in enumerate(codes):
        for u in ess.get(str(c), {}):
            A[i, at[u]] = True
    return A, [sorted(ess.get(str(c), {}).values()) for c in codes], [text.get(str(c), "") for c in codes]


def word_proxies(source, labels, titles, texts):
    """Skill breadth, digital density, innovation and role level as the code of the earlier form had them, from the description on JobHop and from the skill titles on Karrierewege."""
    level = lambda s, table: next((v for keys, v in table if any(k in s.lower() for k in keys)), 0.2)
    out = []
    for lab, sk, d in zip(labels, titles, texts):
        if source == "jobhop":
            t = f"{lab} {d}".lower()
            breadth = min(40, len(set(re.findall(r"[a-zA-Z]{4,}", d.lower())) - STOP))
            dens = min(1.0, sum(t.count(k) for k in J_DIGITAL) / max(20, len(re.findall(r"[a-zA-Z]+", t))) * 10.0)
            out.append((breadth, dens, min(1.0, sum(k in t for k in J_INNOVATION) / 4.0), level(lab, J_LEVEL)))
        else:
            t = " ".join([lab] + sk).lower()
            out.append((len(sk), float(np.mean([any(k in s.lower() for k in DIGITAL) for s in sk])) if sk else 0.0, min(1.0, sum(k in t for k in INNOVATION) / 4.0), level(lab, LEVEL)))
    return np.array(out, float)


def submitted_parts(source, seq, ptr, K, groups, labels, titles, texts):
    """Tables of the earlier form of CF-RL-TOPSIS on the full list. Families are the two-digit ISCO groups, the six proxies follow its code for the source."""
    first = np.zeros(len(seq), bool)
    first[ptr[:-1]] = True
    n = np.repeat(np.diff(ptr), np.diff(ptr))
    place = np.arange(len(seq)) - np.repeat(ptr[:-1], np.diff(ptr))
    q = np.flatnonzero(~first)
    T = np.zeros((K, K))
    np.add.at(T, (seq[q - 1], seq[q]), place[q] / ((n[q] - 1) * n[q] / 2.0))  # weights 1, 2, ... of a career, divided by their sum
    count = np.bincount(seq, minlength=K).astype(float)
    fam = np.unique(groups[:, 2], return_inverse=True)[1]
    words = word_proxies(source, labels, titles, texts)
    out = np.unique(np.stack([seq[q - 1], seq[q]]), axis=1)
    mobility = np.bincount(out[0], minlength=K).astype(float)
    crit = np.column_stack([count, words, mobility])
    B = family_bandit(seq, ptr, fam, int(fam.max()) + 1, 0.2, -0.2, 2, 30, 42)
    return {"sub_T": T.astype(np.float32), "sub_count": count, "sub_family": fam.astype(np.int32), "sub_Q": B, "sub_criteria": crit}


def fit(source):
    t0 = time.time()
    src = D.Source(source)
    K, g7 = src.K, RULE[source]
    tq, tp = src.seq("train")
    vq, vp = src.seq("val")
    keep = src.clean("val")
    M = C.Models(C.Counts(tq, tp, K, src.groups))
    sr, Q, P = M.first(g7["m"])
    tr = M.returns(g7["m"])
    nt, nv = first_held(tq, tp), first_held(vq, vp)
    pos, person, goals = steps_of(vq, vp, nv, keep, int(np.diff(vp).max()) - 2)
    par = (float(g7["a"]), float(g7["d"]), float(g7["b"]))
    s, r, hx, hw = rule_parts(vq, vp[person], pos, sr, tr, *par, int(np.diff(vp).max()))
    ap, aw = D.instances(vp, keep=keep)
    A, titles, texts = skills([str(c) for c in src.codes])
    arrived, held, moves = returns_after(tq, tp, nt, K)
    ev = {}
    for k in KAPPA:
        ev["Qnew"], ev[f"E{k}"] = evidence(tq, tp, K, src.groups, g7["m"], float(k))
    out = {"K": K, "tq": tq, "tp": tp, "nt": nt, "vq": vq, "vp": vp, "nv": nv, "vkeep": keep, "pos": pos, "person": person, "goals": goals, "s": s, "r": r, "hx": hx, "hw": hw, "key": M.c.key, "pop": M.c.pop,
           "Q": Q.astype(np.float32), "stay": sr, "back": tr, "on": goes_on(tq, tp, K, src.groups, g7["m"]), "arrived": arrived.astype(np.float32), "open": (moves[:, None] - held).astype(np.float32), **{k: v.astype(np.float32) for k, v in ev.items()}, "all_pos": ap, "all_person": aw, "rule_target": rule_targets(vq, vp[aw], ap, sr, tr, Q, *par), "later": later_goals(tq, tp, nt, K), "left": np.bincount(tq[D.instances(tp)[0] - 1][tq[D.instances(tp)[0]] != tq[D.instances(tp)[0] - 1]], minlength=K).astype(np.float32),
           "skills": np.packbits(A, axis=1), "nskills": A.shape[1], "isco": src.groups, "vday": src.a["val_day"], "tday": src.a["train_day"], "labels": src.labels, "codes": src.codes,
           **submitted_parts(source, tq, tp, K, src.groups, [str(x) for x in src.labels], titles, texts)}
    save(f"{source}_fit", out)
    print(source, "fit, steps", len(pos), "instances", int((goals >= 0).sum()), "persons with a goal", len(np.unique(person[(goals >= 0).any(1)])), "skills", A.shape[1], round(time.time() - t0), "s")


def submitted_persons(source):
    """Identifiers of the careers that the earlier form was developed on. Only a mark for each person leaves this program."""
    f = Path(__file__).resolve().parents[1] / f"earlier_form/data/prepared/{source}_ict_benchmark_v1/interactions.csv"
    if not f.exists():
        raise SystemExit(f"STOP, {f} is missing, for Karrierewege it is made by python data/get_karrierewege.py subset")
    with open(f, encoding="utf-8") as h:
        return {r["user_id"].strip() for r in csv.DictReader(h)}


def test(source):
    z = frozen(FREEZE)
    lock = Path(__file__).resolve().parents[1] / "LOCK"
    if z["small"] != 1 or z["protocol_sha256"] != lock.read_text().strip():
        raise SystemExit("STOP, the marker belongs to a rehearsal or to another text, test persons stay closed")
    src = D.Source(source)
    g7 = RULE[source]
    M = C.Models(C.Counts(*src.seq("train"), src.K, src.groups))
    sr, _, _ = M.first(g7["m"])
    tr = M.returns(g7["m"])
    q, p = src.seq("test")
    new, keep = first_held(q, p), src.clean("test")
    pos, person, goals = steps_of(q, p, new, keep, int(np.diff(p).max()) - 2)
    s, r, hx, hw = rule_parts(q, p[person], pos, sr, tr, float(g7["a"]), float(g7["d"]), float(g7["b"]), int(np.diff(p).max()))
    old = submitted_persons(source)
    with np.load(D.PREP / f"{source}.npz", allow_pickle=False) as z:
        mark = np.array([str(x).strip() in old for x in z["test_pid"]])
    assert len(mark) == len(p) - 1
    save(f"{source}_test", {"old": mark, "vq": q, "vp": p, "nv": new, "vkeep": keep, "pos": pos, "person": person, "goals": goals, "s": s, "r": r, "hx": hx, "hw": hw, "vday": src.a["test_day"], "unit": src.a["test_unit"]})
    print(source, "test, steps", len(pos), "instances", int((goals >= 0).sum()), "persons with a goal", len(np.unique(person[(goals >= 0).any(1)])), "persons of the submitted version", int(mark.sum()))


def save(name, arrays):
    GOAL.mkdir(parents=True, exist_ok=True)
    assert not any("pid" in k for k in arrays), "a person identifier"
    assert all(np.asarray(v).dtype != object for v in arrays.values())
    tmp = GOAL / f"{name}.part.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, GOAL / f"{name}.npz")


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]](sys.argv[2])

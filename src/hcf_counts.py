# -*- coding: utf-8 -*-
"""Count models of the next occupation, T1 to T8. The study builds on T7, the counted rule with returns.

Every model gives a score for every candidate. The rank of the target counts the candidates with a higher score, and among equal scores those that are more popular in training
or, at equal popularity, earlier in the candidate order. Scores of T5 to T8 are probabilities that add up to one.
"""
import numpy as np
from numba import njit, prange

from hcf_data import instances

MAXK = 5
TIE = 1e-12


# ---------------------------------------------------------------- counting


@njit(cache=True)
def _return_counts(seq, ptr, keep, last_only, K):
    """For every origin the moves made while a return was possible, and the returns among them."""
    v, u = np.zeros(K, np.int64), np.zeros(K, np.int64)
    for p in range(len(ptr) - 1):
        if not keep[p]:
            continue
        a, b = ptr[p], ptr[p + 1]
        for t in range(a + 1, b):
            if last_only and t != b - 1:
                continue
            i, j = seq[t - 1], seq[t]
            if i == j:
                continue
            possible = back = False
            for k in range(a, t - 1):
                if seq[k] != i:
                    possible = True
                    if seq[k] == j:
                        back = True
            if possible:
                v[i] += 1
                u[i] += back
    return v, u


class Counts:
    """All counts a count model needs, from one training file or from a part of it."""

    def __init__(self, seq, ptr, K, groups, last_only=False, keep=None):
        self.K, self.groups, self.last_only = K, groups, last_only
        keep = np.ones(len(ptr) - 1, bool) if keep is None else keep
        pos, _ = instances(ptr, last_only, keep)
        self.pos, self.seq, self.ptr = pos, seq, ptr
        a, b = seq[pos - 1].astype(np.int64), seq[pos].astype(np.int64)
        self.C = np.bincount(a * K + b, minlength=K * K).reshape(K, K).astype(np.float64)
        self.pop = self.C.sum(0)
        order = np.lexsort((np.arange(K), -self.pop))
        self.key = np.empty(K, np.int64)
        self.key[order] = np.arange(K)
        self.stay = np.diag(self.C).copy()
        self.M = self.C.copy()
        np.fill_diagonal(self.M, 0.0)
        self.trans, self.moves = self.C.sum(1), self.M.sum(1)
        v, u = _return_counts(seq, ptr, keep, last_only, K)
        self.v, self.u = v.astype(float), u.astype(float)
        self._ctx = {}

    def chain(self, num, den, m):
        """Rate num/den of every occupation, smoothed from the whole file down the ISCO levels."""
        top = num.sum() / den.sum() if den.sum() > 0 else 0.0
        up = np.full(self.K, top)
        for lev in (3, 2, 1, 0):
            g = self.groups[:, lev]
            n, d = np.bincount(g, num), np.bincount(g, den)
            up = (n[g] + m * up) / (d[g] + m)
        return (num + m * up) / (den + m)

    def move_rows(self, m):
        """Smoothed move rows Q_i(j) of every occupation, rows add up to one."""
        up = (self.M.sum(0) + 1.0) / (self.M.sum() + self.K)
        up = np.broadcast_to(up, (self.K, self.K))
        for lev in (3, 2, 1, 0):
            g = self.groups[:, lev]
            n = g.max() + 1
            rows = np.zeros((n, self.K))
            np.add.at(rows, g, self.M)
            tot = np.bincount(g, self.moves, minlength=n)
            # all members of a group share the row of the level above
            first = np.array([np.flatnonzero(g == x)[0] for x in range(n)])
            rows = (rows + m * up[first]) / (tot + m)[:, None]
            up = rows[g]
        return (self.M + m * up) / (self.moves + m)[:, None]

    def t5(self, m):
        """Stay rates, move rows and the full first-order distribution of T5."""
        s, Q = self.chain(self.stay, self.trans, m), self.move_rows(m)
        P = Q * ((1.0 - s) / (1.0 - np.diag(Q)))[:, None]
        np.fill_diagonal(P, s)
        assert np.isfinite(P).all() and (P >= 0).all()
        return s, Q, P

    def contexts(self, k):
        """Sorted contexts of k records with their followers. Returns keys, offsets, followers, counts, N and D."""
        if k not in self._ctx:
            start = np.repeat(self.ptr[:-1], np.diff(self.ptr))
            q = self.pos[self.pos - start[self.pos] >= k]
            key = context_key(self.seq, q, k)
            fol = self.seq[q].astype(np.int64)
            o = np.lexsort((fol, key))
            key, fol = key[o], fol[o]
            new = np.ones(len(o), bool)
            new[1:] = (key[1:] != key[:-1]) | (fol[1:] != fol[:-1])
            at = np.flatnonzero(new)
            cnt = np.diff(np.append(at, len(o))).astype(np.float64)
            ck, cf = key[at], fol[at]
            head = np.ones(len(at), bool)
            head[1:] = ck[1:] != ck[:-1]
            off = np.append(np.flatnonzero(head), len(at)).astype(np.int64)
            keys = ck[head]
            N = np.add.reduceat(cnt, off[:-1]) if len(keys) else np.zeros(0)
            self._ctx[k] = (keys, off, cf, cnt, N, np.diff(off).astype(np.float64))
        return self._ctx[k]


def context_key(seq, pos, k):
    """One number for the k records before each position. 12 bits per record hold 4,096 candidates."""
    key = np.zeros(len(pos), np.int64)
    for d in range(k, 0, -1):
        key = (key << 12) | seq[pos - d].astype(np.int64)
    return key


# ---------------------------------------------------------------- scores of one history


@njit(cache=True)
def _score_t3(seq, a, t, out):
    out[:] = 0.0
    for k in range(a, t):
        out[seq[k]] = k - a + 1


@njit(cache=True)
def _score_t6(seq, a, t, P, c, b, out):
    i = seq[t - 1]
    for j in range(len(out)):
        out[j] = (1.0 - c) * P[i, j]
    tot = 0.0
    for k in range(t - 1, a - 1, -1):
        new = True
        for x in range(k + 1, t):
            if seq[x] == seq[k]:
                new = False
                break
        if new:
            tot += b ** (t - 1 - k)
    for k in range(t - 1, a - 1, -1):
        new = True
        for x in range(k + 1, t):
            if seq[x] == seq[k]:
                new = False
                break
        if new:
            out[seq[k]] += c * b ** (t - 1 - k) / tot


@njit(cache=True)
def _score_t7(seq, a, t, s_i, t_i, Q, sa, sd, b, out):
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
    s = (S + sa * s_i[i]) / (t - a - 1 + sa)
    for j in range(len(out)):
        out[j] = Q[i, j]
    out[i] = 0.0
    tot, some = 0.0, False
    for k in range(t - 2, a - 1, -1):
        e = seq[k]
        if e == i or out[e] < 0.0:
            continue
        some = True
        w = b ** (t - 1 - k)
        out[e] = -w
        tot += w
    r = (U + sd * t_i[i]) / (v + sd) if some else 0.0
    z = 0.0
    for j in range(len(out)):
        if out[j] > 0.0:
            z += out[j]
    f = (1.0 - s) * (1.0 - r) / z
    for j in range(len(out)):
        if out[j] < 0.0:
            out[j] = (1.0 - s) * r * (-out[j] / tot)
        else:
            out[j] *= f
    out[i] = s


@njit(cache=True)
def _score_t8(i, P, kmax, ci, off, fol, cnt, N, D, base, out):
    """ci holds for each order the number of the context or -1. The arrays of all orders are joined, base gives the start of each order."""
    for j in range(len(out)):
        out[j] = P[i, j]
    for k in range(2, kmax + 1):
        c = ci[k]
        if c < 0:
            continue
        g = base[k] + c
        w = 1.0 / (N[g] + D[g])
        f = D[g] * w
        for j in range(len(out)):
            out[j] *= f
        for x in range(off[g], off[g + 1]):
            out[fol[x]] += cnt[x] * w


@njit(cache=True)
def _rank(score, key, t):
    """Two probabilities that are equal by the formulas can differ in the last bit, because a stay and a move are computed in two ways. Values closer than one part in 10^12 count as equal."""
    x, y, r = score[t], key[t], 1
    e = TIE * abs(x)
    for j in range(len(score)):
        if score[j] > x + e or (score[j] >= x - e and key[j] < y):
            r += 1
    return r


# ---------------------------------------------------------------- ranks of many instances


@njit(parallel=True, cache=True)
def _ranks_first(seq, pos, T, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        t = pos[n]
        r[n] = _rank(T[seq[t - 1]], key, seq[t])
    return r


@njit(parallel=True, cache=True)
def _ranks_t2(seq, pos, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        i, j = seq[pos[n] - 1], seq[pos[n]]
        r[n] = 1 if i == j else key[j] + 2 - (1 if key[i] < key[j] else 0)
    return r


@njit(parallel=True, cache=True)
def _ranks_t3(seq, start, pos, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        out = np.empty(len(key))
        _score_t3(seq, start[n], pos[n], out)
        r[n] = _rank(out, key, seq[pos[n]])
    return r


@njit(parallel=True, cache=True)
def _ranks_t6(seq, start, pos, P, c, b, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        out = np.empty(len(key))
        _score_t6(seq, start[n], pos[n], P, c, b, out)
        r[n] = _rank(out, key, seq[pos[n]])
    return r


@njit(parallel=True, cache=True)
def _ranks_t7(seq, start, pos, s_i, t_i, Q, sa, sd, b, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        out = np.empty(len(key))
        _score_t7(seq, start[n], pos[n], s_i, t_i, Q, sa, sd, b, out)
        r[n] = _rank(out, key, seq[pos[n]])
    return r


@njit(parallel=True, cache=True)
def _ranks_t8(seq, pos, P, kmax, ci, off, fol, cnt, N, D, base, key):
    r = np.empty(len(pos), np.int16)
    for n in prange(len(pos)):
        out = np.empty(len(key))
        _score_t8(seq[pos[n] - 1], P, kmax, ci[n], off, fol, cnt, N, D, base, out)
        r[n] = _rank(out, key, seq[pos[n]])
    return r


class Models:
    """The eight models on one set of counts."""

    def __init__(self, counts):
        self.c = counts
        self._t5, self._t, self._joined = {}, {}, None

    def first(self, m):
        if m not in self._t5:
            self._t5 = {m: self.c.t5(m)}
        return self._t5[m]

    def returns(self, m):
        if m not in self._t:
            self._t[m] = self.c.chain(self.c.u, self.c.v, m)
        return self._t[m]

    def joined(self):
        if self._joined is None:
            off, fol, cnt, N, D, base = [], [], [], [], [], np.zeros(MAXK + 2, np.int64)
            g = x = 0
            for k in range(2, MAXK + 1):
                _, o, f, c, n, d = self.c.contexts(k)
                base[k] = g
                off.append(o[:-1] + x)
                fol.append(f)
                cnt.append(c)
                N.append(n)
                D.append(d)
                g += len(n)
                x += len(f)
            self._joined = (np.append(np.concatenate(off), x).astype(np.int64), np.concatenate(fol), np.concatenate(cnt), np.concatenate(N), np.concatenate(D), base)
        return self._joined

    def lookup(self, seq, start, pos):
        """Number of the context of every order for every instance, -1 when it was not seen or the history is too short."""
        ci = np.full((len(pos), MAXK + 1), -1, np.int64)
        for k in range(2, MAXK + 1):
            keys = self.c.contexts(k)[0]
            ok = np.flatnonzero(pos - start >= k)
            if len(ok) and len(keys):
                q = context_key(seq, pos[ok], k)
                at = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
                hit = keys[at] == q
                ci[ok[hit], k] = at[hit]
        return ci

    def ranks(self, name, seq, ptr, pos, person, **g):
        c, start = self.c, ptr[person]
        if name == "T1":
            return (c.key[seq[pos]] + 1).astype(np.int16)
        if name == "T2":
            return _ranks_t2(seq, pos, c.key)
        if name == "T3":
            return _ranks_t3(seq, start, pos, c.key)
        if name == "T4":
            return _ranks_first(seq, pos, c.C, c.key)
        s, Q, P = self.first(g["m"])
        if name == "T5":
            return _ranks_first(seq, pos, P, c.key)
        if name == "T6":
            return _ranks_t6(seq, start, pos, P, g["c"], g["b"], c.key)
        if name == "T7":
            return _ranks_t7(seq, start, pos, s, self.returns(g["m"]), Q, float(g["a"]), float(g["d"]), g["b"], c.key)
        if name == "T8":
            off, fol, cnt, N, D, base = self.joined()
            return _ranks_t8(seq, pos, P, int(g["K"]), self.lookup(seq, start, pos), off, fol, cnt, N, D, base, c.key)
        raise KeyError(name)

    def distribution(self, name, history, **g):
        """Scores of all candidates for one history, used by the tests and the worked example."""
        c, h, out = self.c, np.asarray(history, np.int32), np.empty(self.c.K)
        t = len(h)
        if name == "T4":
            return c.C[h[-1]].copy()
        s, Q, P = self.first(g["m"])
        if name == "T5":
            return P[h[-1]].copy()
        if name == "T6":
            _score_t6(h, 0, t, P, g["c"], g["b"], out)
        elif name == "T7":
            _score_t7(h, 0, t, s, self.returns(g["m"]), Q, float(g["a"]), float(g["d"]), g["b"], out)
        elif name == "T8":
            off, fol, cnt, N, D, base = self.joined()
            ci = self.lookup(np.append(h, 0).astype(np.int32), np.zeros(1, np.int64), np.array([t]))[0]
            _score_t8(h[-1], P, int(g["K"]), ci, off, fol, cnt, N, D, base, out)
        else:
            raise KeyError(name)
        return out


GRID = {
    "T5": [{"m": m} for m in (1, 3, 10, 30, 100, 300)],
    "T6": [{"c": c, "b": b} for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6) for b in (0.5, 0.7, 0.85, 1.0)],
    "T7": [{"a": a, "d": d, "b": b} for a in (1, 3, 10, 30) for d in (1, 3, 10, 30) for b in (0.5, 0.7, 1.0)],
    "T8": [{"K": k} for k in (2, 3, 4, 5)],
}
ORDER = ("T2", "T3", "T4", "T5", "T6", "T7", "T8")


def recall(rank, k=10):
    return 100.0 * float((rank <= k).mean())

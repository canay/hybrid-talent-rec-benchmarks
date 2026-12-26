# -*- coding: utf-8 -*-
"""The lists of recommended steps. One engine for the validation and the test careers.

A batch holds some real moves of kept persons. Its instances are the pairs of such a move and a later goal. `parts` computes for every instance the log likelihoods of all steps (lp), the log values of all steps for the
goal (lv) and the skills (S). `score` turns the name of a list into scores. Ranks count the allowed steps with a higher score, ties go to the more popular occupation. Held occupation and goal are never allowed.

Every likelihood is given that the person moves.

Names of lists
  p:<b>                          likelihood branch b alone. COUNT (counted rule with the evidence of earlier occupations), RULE (the same rule without this evidence), CHAIN, POP, GRU, CF (mixture of COUNT and GRU, given that the person moves), SASREC, STEP, SUB
  x:<b>:<v>:<l>                  log p + l log v
  s:<b>:<a>                      log p + a times the share of skills
  t:<b>:<v>:<w1>:<w3>:<order>    TOPSIS. Weight w3 for the skills, w1 (1 - w3) for the likelihood, the rest for the value, order 2 (Euclid) or 1 (city block, the weighted sum)
  r:<k>                          first k steps of CF sorted by the distance to the goal in the embedding of the CF network
  n:<net>                        a network that reads the goal (GCSL, IRN), or the one trained on top of the frozen CF network, added to that network (OVER) or to the mixture (OVERMIX)
Values v
  cu     value of the counted process, the chance that a career which goes on as counted reaches the goal
  cs     the value of the method, cu corrected by the first arrivals that the training careers show
  p1     first term of cu, one move ahead     c1  the same without the chance that the record ends     p2, p3  two and three moves ahead     path  best path on the same moves
  mc     no process at all, the frequency of the goal with the same correction by observed arrivals
  on     chance that another move follows     sum  expected number of later arrivals, both know nothing of the goal
  z      network value, goal at the next record from the CF network plus first arrivals two or more records later from the arrival network
  g1, n1 goal at the next record from the CF network and from the arrival network     b1  mean of both     an  all heads of the arrival network
  ms     geometric mean of cs and z     beam  best path under the CF network
"""
import numpy as np
import torch

from goal_models import NO

LOW = 1e-6  # chance at the anti-ideal point, certainty stands at the ideal point
FLOOR = 1e-9
STEPS = 100  # the most likely steps for which the best path is searched (G3)


def counted(P, tol=1e-9, most=400):
    """Value of the counted process. P[j, g] is the chance that another move follows after j and goes to g, its rows add up to less than one.
    Solves z = P (goal + z off the goal) by sweeps, column is the goal. This is the chance that the process reaches the goal later."""
    off = 1.0 - torch.eye(len(P), device=P.device, dtype=P.dtype)
    step, value = P, P.clone()
    for _ in range(most):
        step = P @ (step * off)
        value = value + step
        if float(step.max()) < tol:
            return value
    raise RuntimeError("the value did not settle")


def shrunk(O, X, groups, s):
    """(observed + s f) / (expected + s) for every pair of occupations, f the same ratio one ISCO level up for both of them, one at the top."""
    K = len(O)
    f = torch.ones(K, K, dtype=torch.float64, device=O.device)
    for lev in (3, 2, 1, 0):
        g = groups[:, lev]
        n = int(g.max()) + 1
        head = torch.zeros(n, dtype=torch.long, device=O.device).scatter(0, g, torch.arange(K, device=O.device))
        both = lambda A: torch.zeros(n, n, dtype=torch.float64, device=O.device).index_add(0, g, torch.zeros(K, n, dtype=torch.float64, device=O.device).index_add(1, g, A))
        f = ((both(O) + s * f[head][:, head]) / (both(X) + s))[g][:, g]
    return (O + s * f) / (X + s)


def best_path(Pm, hops=5, part=16):
    """Probability of the best path of at most `hops` moves, column is the goal."""
    D = Pm.clone()
    for _ in range(hops - 1):
        D = torch.maximum(D, torch.cat([(Pm[ix][:, :, None] * D[None]).max(1)[0] for ix in torch.arange(len(Pm), device=Pm.device).split(part)]))
    return D


class Engine:
    """Tables of one source and one split, networks of one seed."""

    def __init__(self, fit, data, nets, dev, mix, submitted=None):
        self.f, self.d, self.nets, self.dev, self.mix, self.sub = fit, data, nets, dev, mix, submitted
        self.K = K = int(fit["K"])
        T = lambda a, t=None: torch.from_numpy(np.asarray(a if t is None else a.astype(t))).to(dev)
        self.swap = None  # goals put in the place of the true ones, for the placebo, same shape as goals
        self.pos, self.person, self.goals = data["pos"].astype(np.int64), data["person"].astype(np.int64), T(data["goals"], np.int64)
        ptr, ln = data["vp"], np.diff(data["vp"])
        L = int(ln.max())
        m = np.arange(L)[None] < ln[:, None]
        x, day = np.full((len(ln), L), K, np.int64), np.zeros((len(ln), L), np.float32)
        x[m], day[m] = data["vq"], data["vday"]
        self.X, self.day = T(x), T(day)
        self.t = T(self.pos - ptr[self.person])
        self.who = T(self.person)
        self.s, self.r, self.hx, self.hw = T(data["s"]), T(data["r"]), T(data["hx"], np.int64), T(data["hw"])
        self.Q = T(fit["Q"])
        self.key = T(fit["key"], np.int64)
        self.A = T(np.unpackbits(fit["skills"], axis=1)[:, :int(fit["nskills"])], np.float32)
        self.size = self.A.sum(1).clamp(min=1)
        Pm = self.Q.clone().fill_diagonal_(0)
        self.Pm = Pm / Pm.sum(1, keepdim=True)
        self.on = T(fit["on"], np.float32)
        self.P1 = self.on[:, None] * self.Pm
        self.cu = counted(self.P1)
        off = 1.0 - torch.eye(K, device=dev)
        self.P2 = self.P1 + self.P1 @ (self.P1 * off)
        self.P3 = self.P1 + self.P1 @ (self.P2 * off)
        # what the training careers show after a move into j, first arrivals at g later, and moves of persons who had not held g up to then
        self.O, self.N, self.groups = T(fit["arrived"], np.float64), T(fit["open"], np.float64), T(fit["isco"], np.int64)
        self.usual = self.O.sum(0) / self.N.sum(0).clamp(min=1)
        self.strengths(10, 10)
        self._path = None
        self.Qnew = T(fit["Qnew"])
        self.evidence = (10, 1.0, 0.7)
        self.E = {}
        self.all = torch.arange(K, device=dev)

    # ---- pieces

    def corrected(self, s):
        """The counted value times observed over expected first arrivals, shrunk with strength s."""
        return (self.cu * shrunk(self.O, self.cu.double() * self.N, self.groups, float(s))).clamp(max=1.0).float()

    def direct(self, s):
        """The frequency of the goal with the same correction, no process."""
        return (self.usual * shrunk(self.O, self.usual * self.N, self.groups, float(s))).clamp(max=1.0).float()

    def strengths(self, value, count):
        self.strength = (value, count)
        self.cs, self.mc = self.corrected(value), self.direct(count)

    def path(self):
        if self._path is None:
            self._path = best_path(self.P1)
        return self._path

    def history(self, rows):
        """Records before the step, padded, and the place of the last one."""
        L = int(self.t[rows].max())
        x = self.X[self.who[rows], :L]
        return torch.where(torch.arange(L, device=self.dev)[None] < self.t[rows][:, None], x, self.K), self.t[rows] - 1

    def table(self, k):
        if k not in self.E:
            self.E[k] = torch.from_numpy(self.f[f"E{k}"]).to(self.dev)
        return self.E[k]

    def rule(self, rows, held, evidence=None):
        """The counted rule for every occupation. With evidence (kappa, beta, decay) the row of a move to a new occupation is multiplied by exp of the evidence of the earlier occupations, the latest one counts beta, the one before beta times decay."""
        b = torch.arange(len(rows), device=self.dev)
        if evidence is None:
            h = self.Q[held].clone()
        else:
            k, beta, decay = evidence
            e = self.hx[rows]
            w = beta * decay ** torch.arange(e.shape[1], device=self.dev) * (e >= 0)
            h = self.Qnew[held] * torch.exp((w[:, :, None] * self.table(int(k))[e.clamp(min=0)]).sum(1))
        h[b, held] = 0
        i, c = torch.nonzero(self.hx[rows] >= 0, as_tuple=True)
        e = self.hx[rows][i, c]
        h[i, e] = 0
        s, r = self.s[rows], self.r[rows]
        h = h * ((1 - s) * (1 - r) / h.sum(1))[:, None]
        h[i, e] = (1 - s[i]) * r[i] * self.hw[rows][i, c]
        h[b, held] = s
        return h

    def step_model(self, rows):
        """Log probability of STEP. Intervals follow equation 3 of its paper where the source has dates, 1.0 everywhere else, education left out."""
        net, hist, cand, dated = self.nets["STEP"]
        x, last = self.history(rows)
        mask = x < self.K
        gap = torch.ones_like(x, dtype=torch.float32)
        if dated:
            d = self.day[self.who[rows], :x.shape[1]]
            gap[:, 1:] = (d[:, 1:] - d[:, :-1]) / 365.0
        gap = torch.where(mask, gap, torch.zeros_like(gap))
        e = hist[torch.where(mask, x, 0)] * mask[..., None]
        out = net(e, timespans=gap, mask=mask, degree=torch.zeros(len(rows), dtype=torch.long, device=self.dev))
        return torch.log_softmax(net.compute_similarity_logits(out, cand).float(), 1)

    def beam(self, h, items, goals, width=10, hops=5):
        """Best path from every step to every goal under the CF network, log probability. h (B, W) states before the step, items (B, C), goals (B, G). Result (B, C, G).
        The ten most likely paths of every length are kept, after each of them the goal may follow."""
        net = self.nets["CF"]
        B, C = items.shape
        out = torch.empty(B, C, goals.shape[1], device=self.dev)
        for i in range(B):
            g = goals[i].clamp(min=0)
            state = net.after(h[i][None], items[i][None])[0]  # after the step, (C, W)
            p = torch.log_softmax(net.logits(state), 1)
            best = p[:, g]
            so_far, last = p.topk(width, 1)  # paths of one more record, (C, width)
            parent = state[:, None].expand(-1, width, -1)
            for hop in range(2, hops + 1):
                state = net.gru(net.emb(last.reshape(-1))[:, None], parent.reshape(1, C * width, -1).contiguous())[0][:, 0]
                p = so_far[:, :, None] + torch.log_softmax(net.logits(state), 1).view(C, width, -1)
                best = torch.maximum(best, p[:, :, g].max(1)[0])
                if hop < hops:
                    so_far, flat = p.view(C, -1).topk(width, 1)
                    last = flat % self.K
                    parent = state.view(C, width, -1).gather(1, (flat // self.K)[..., None].expand(-1, -1, state.shape[1]))
            out[i] = best
        return out

    # ---- one batch

    def parts(self, rows, want):
        """Everything the wanted lists need for the instances of these moves."""
        need = lambda k: any(k in w.split(":") for w in want)
        B = len(rows)
        b = torch.arange(B, device=self.dev)
        x, last = self.history(rows)
        held, step = x[b, last], self.X[self.who[rows], self.t[rows]]
        gi, slot = torch.nonzero(self.goals[rows] >= 0, as_tuple=True)
        true = self.goals[rows][gi, slot]
        g = true if self.swap is None else self.swap[rows][gi, slot]
        n = len(g)
        o = {"row": rows[gi], "dist": slot + 1, "g": g, "y": step[gi], "held": held[gi], "gi": gi, "lp": {}, "lv": {}, "n": {}}
        mask = torch.zeros(n, self.K, dtype=torch.bool, device=self.dev)
        i = torch.arange(n, device=self.dev)
        mask[i, true] = True
        mask[i, g] = True
        mask[i, held[gi]] = True
        o["mask"] = mask
        cf = self.nets["CF"]
        hc = cf.states(x)[b, last]
        gru = torch.softmax(cf.logits(hc), 1)
        ct = self.rule(rows, held, self.evidence)
        move = lambda p: p / (1.0 - p[b, held]).clamp(min=1e-6)[:, None]  # chances given that the person moves
        lp = {"CF": torch.log((self.mix * move(ct) + (1 - self.mix) * move(gru)).clamp(min=FLOOR)), "GRU": torch.log(move(gru).clamp(min=FLOOR)), "COUNT": torch.log(move(ct).clamp(min=FLOOR)), "CHAIN": torch.log(move(self.Q[held]).clamp(min=FLOOR)),
              "POP": -self.key.float()[None].expand(B, -1)}
        if need("RULE"):
            lp["RULE"] = torch.log(move(self.rule(rows, held)).clamp(min=FLOOR))
        if need("SASREC"):
            q = self.nets["SASREC"]
            lp["SASREC"] = torch.log(move(torch.softmax(q.logits(q.states(x)[b, last]), 1)).clamp(min=FLOOR))
        if need("STEP"):
            lp["STEP"] = torch.log(move(torch.exp(self.step_model(rows))).clamp(min=FLOOR))
        if need("SUB"):
            lp["SUB"] = self.sub.scores(x, last, held)
        o["lp"] = {k: v[gi] for k, v in lp.items() if need(k) or k == "CF"}
        for k, table in (("cs", lambda: self.cs), ("ms", lambda: self.cs), ("cu", lambda: self.cu), ("p1", lambda: self.P1), ("c1", lambda: self.Pm), ("p2", lambda: self.P2), ("p3", lambda: self.P3), ("mc", lambda: self.mc), ("path", self.path)):
            if need(k):
                o["lv"][k] = torch.log(table()[:, g].T.clamp(min=FLOOR))
        for k, v in (("on", self.on), ("sum", self.cs.sum(1))):
            if need(k):
                o["lv"][k] = torch.log(v.clamp(min=FLOOR))[None].expand(n, -1)
        if any(need(k) for k in ("z", "ms", "an", "n1", "g1", "b1")):
            every = self.all[None].expand(B, -1)
            sc = cf.after(hc, every)
            g1 = torch.empty(n, self.K, device=self.dev)
            for q in b.split(8):
                p = torch.log_softmax(cf.logits(sc[q]), 2)
                m = (gi >= q[0]) & (gi <= q[-1])
                g1[m] = p[gi[m] - q[0], :, g[m]]
            a = self.nets["ARRIVAL"]
            sa = a.after(a.states(x)[b, last], every)[gi]
            r = [a.rate(sa, g, k) for k in range(4)]
            g1 = torch.exp(g1)
            z = g1 + r[1] + r[2] + r[3]
            v = {"z": z, "g1": g1, "n1": r[0], "b1": 0.5 * (g1 + r[0]), "an": r[0] + r[1] + r[2] + r[3]}
            o["lv"].update({k: torch.log(q.clamp(min=FLOOR)) for k, q in v.items() if need(k)})
            if need("ms"):
                o["lv"]["ms"] = 0.5 * (o["lv"]["ms"] + torch.log(z.clamp(min=FLOOR)))
        if need("beam"):
            allowed = lp["CF"].clone()
            allowed[b, held] = NO
            items = allowed.topk(STEPS, 1)[1]
            path = self.beam(hc, items, (self.goals if self.swap is None else self.swap)[rows][:, :int(slot.max()) + 1])
            full = torch.full((n, self.K), float(np.log(FLOOR)) * 6, device=self.dev)  # steps outside the hundred most likely come last
            o["lv"]["beam"] = full.scatter(1, items[gi], path[gi, :, slot])
        if any(w[0] in "st" for w in want):
            o["S"] = (self.A[g] @ self.A.T) / self.size[g][:, None]
        else:
            o["S"] = None
        if any(w[0] == "r" for w in want):
            e = torch.nn.functional.normalize(cf.emb.weight[:self.K], dim=1)
            o["near"] = e[g] @ e.T
        for w in want:
            if w[0] == "n":
                q = self.nets["OVER" if w[2:] == "OVERMIX" else w[2:]]
                s = q.logits(q.states(x[gi], g)[i, last[gi]], g)
                o["n"][w[2:]] = s + (torch.log(move(gru).clamp(min=FLOOR))[gi] if w[2:] == "OVER" else o["lp"]["CF"] if w[2:] == "OVERMIX" else 0)
        return o

    def score(self, name, o):
        """Scores of all steps for the list with this name. Second value, true when the scores are log probabilities up to a constant."""
        k, *a = name.split(":")
        if k == "p":
            return o["lp"][a[0]], a[0] not in ("POP", "SUB")
        if k == "x":
            return o["lp"][a[0]] + float(a[2]) * o["lv"][a[1]], self._prob(name)
        if k == "s":
            return o["lp"][a[0]] + float(a[1]) * o["S"], True
        if k == "n":
            return o["n"][a[0]], True
        if k == "r":
            p = o["lp"]["CF"].masked_fill(o["mask"], NO)
            top = p.topk(int(a[0]), 1)[1]
            s = p.clone()
            return s.scatter(1, top, 1e3 + o["near"].gather(1, top)), False
        assert k == "t", name
        w1, w3, order = float(a[2]), float(a[3]), int(a[4])
        w = ((1 - w3) * w1, (1 - w3) * (1 - w1), w3)
        scale = lambda v: ((v - np.log(LOW)) / -np.log(LOW)).clamp(0, 1)
        z = (scale(o["lp"][a[0]]), scale(o["lv"][a[1]]), o["S"])
        if order == 1:
            return sum(x * v for x, v in zip(w, z)), False
        up = torch.sqrt(sum((x * v) ** 2 for x, v in zip(w, z)))
        dn = torch.sqrt(sum((x * (1 - v)) ** 2 for x, v in zip(w, z)))
        return up / (up + dn), False

    def ranks(self, s, o):
        """Rank of the step taken, ties go to the more popular occupation."""
        s = s.masked_fill(o["mask"], NO)
        x, k = s.gather(1, o["y"][:, None]), self.key[o["y"]][:, None]
        return 1 + (s > x).sum(1) + ((s == x) & (self.key[None] < k) & ~o["mask"]).sum(1)

    @staticmethod
    def band(s, o):
        """Rank of the step taken if it won every tie, and the number of other steps with the same score."""
        s = s.masked_fill(o["mask"], NO)
        x = s.gather(1, o["y"][:, None])
        return torch.stack([1 + (s > x).sum(1), ((s == x) & ~o["mask"]).sum(1) - 1])

    @torch.no_grad()
    def run(self, names, rows=None, size=24, props=(), ties=None):
        """Ranks of all lists for all instances, in the order of the moves and of the distance. props are the lists whose five steps are described, first the share of the goal's essential skills that the five steps cover together, then the mean share of one step, ties the list whose equal scores are counted. Log probabilities where the list has them."""
        rows = torch.nonzero((self.goals >= 0).any(1))[:, 0] if rows is None else rows
        meta, R, LL, SK, TI = [], [], [], [], []
        want = list(names)
        for q in rows.split(size):
            o = self.parts(q, want + (["s:CF:1"] if props else []))
            meta.append(torch.stack([o["row"], o["dist"]], 1).cpu())
            rk, ll, sk = [], [], []
            for n in names:
                s, prob = self.score(n, o)
                assert torch.isfinite(s).all(), n
                rk.append(self.ranks(s, o).clamp(max=30000).to(torch.int16))
                if prob:
                    ll.append(torch.log_softmax(s.masked_fill(o["mask"], NO), 1).gather(1, o["y"][:, None])[:, 0])
                if n in props:
                    five = s.masked_fill(o["mask"], NO).topk(5, 1)[1]
                    sk.append(torch.stack([(self.A[five].amax(1) * self.A[o["g"]]).sum(1) / self.size[o["g"]], o["S"].gather(1, five).mean(1)]))
                if n == ties:
                    TI.append(self.band(s, o).clamp(max=30000).to(torch.int16).cpu())
            R.append(torch.stack(rk).cpu())
            LL.append(torch.stack(ll).cpu() if ll else torch.empty(0, len(o["g"])))
            SK.append(torch.stack(sk).cpu() if sk else torch.empty(0, 2, len(o["g"])))
        meta = torch.cat(meta).numpy()
        prob = [n for n in names if self._prob(n)]
        return {"row": meta[:, 0].astype(np.int32), "dist": meta[:, 1].astype(np.int8), "names": np.array(names), "ranks": torch.cat(R, 1).numpy(), "loglik_names": np.array(prob), "loglik": torch.cat(LL, 1).numpy(),
                "skill_names": np.array([n for n in names if n in props]), "skills": torch.cat(SK, 2)[:, 0].numpy(), "skills_step": torch.cat(SK, 2)[:, 1].numpy(), **({"ties": torch.cat(TI, 1).numpy()} if ties else {})}

    @staticmethod
    def _prob(name):
        k, *a = name.split(":")
        return (k == "p" and a[0] not in ("POP", "SUB")) or (k == "x" and a[0] != "POP" and a[1] not in ("path", "beam")) or k in ("s", "n")

    # ---- the value as a forecast

    @torch.no_grad()
    def forecast(self, tables, rows=None, size=256, edges=None):
        """After every real move and for every occupation not held so far, the Bernoulli log score of the chance that it is held later. tables maps a name to (table, "step" or "left"), the rows of a table belong to the step taken or to the occupation left.
        Result, for every table the log score summed over the occupations of each move, and for every bin of the chance the number, the sum of the chances and the arrivals. The last item is the number of arrivals for each move."""
        rows = torch.arange(len(self.pos), device=self.dev) if rows is None else rows
        edges = torch.logspace(-9, 0, 9001, device=self.dev) if edges is None else edges  # narrow against a tenth of the expected arrivals
        score, bins, seen = {k: [] for k in tables}, {k: torch.zeros(3, len(edges) + 1, dtype=torch.float64, device=self.dev) for k in tables}, []
        for ix in rows.split(size):
            x, t = self.X[self.who[ix]], self.t[ix]
            b, col = torch.arange(len(ix), device=self.dev), torch.arange(x.shape[1], device=self.dev)[None]
            before = torch.zeros(len(ix), self.K + 1, dtype=torch.bool, device=self.dev).scatter_(1, torch.where(col <= t[:, None], x, self.K), True)[:, :self.K]
            y = torch.zeros(len(ix), self.K + 1, device=self.dev).scatter_(1, torch.where(col > t[:, None], x, self.K), 1.0)[:, :self.K] * ~before
            free = ~before
            seen.append(y.sum(1).cpu())
            for k, (table, side) in tables.items():
                v = table[x[b, t if side == "step" else t - 1]].clamp(FLOOR, 1 - 1e-6)
                score[k].append(((y * torch.log(v) + (1 - y) * torch.log1p(-v)) * free).sum(1).cpu())
                w, c = v[free], torch.bucketize(v[free], edges)
                bins[k] += torch.stack([torch.bincount(c, minlength=len(edges) + 1).double(), torch.bincount(c, w.double(), len(edges) + 1), torch.bincount(c, y[free].double(), len(edges) + 1)])
        return {k: torch.cat(v).numpy() for k, v in score.items()}, {k: v.cpu().numpy() for k, v in bins.items()}, torch.cat(seen).numpy()

    def frequency(self):
        """Chance of a later first arrival at g for a career that leaves i, whatever the step, from the training careers."""
        N = torch.from_numpy(self.f["later"]).to(self.dev).double()
        q0, n = N.sum(0) / N.sum(), N.sum(1, keepdim=True)
        left = torch.from_numpy(self.f["left"]).to(self.dev).double().clamp(min=1)[:, None]
        return ((N + 20 * q0) / (n + 20) * n / left).float()

    def one_move_scaled(self):
        """The look one move ahead times the constant that gives the training careers their number of first arrivals."""
        return (self.P1 * float(self.O.sum() / (self.P1.double() * self.N).sum())).clamp(max=1.0)


class Submitted:
    """The earlier form of CF-RL-TOPSIS without a goal (earlier_form/src/train_eval_talent_hybrid.py) on the full list of occupations."""

    def __init__(self, fit, dev, alpha=0.5, wcf=0.5, wrl=0.3):
        self.set(alpha, wcf, wrl)
        T = lambda a: torch.from_numpy(np.asarray(a)).float().to(dev)
        n = self.norm
        self.pop = n(T(fit["sub_count"])[None])[0]
        M = T(fit["sub_T"])
        empty = M.sum(1) <= 0
        self.rows = torch.where(empty[:, None], self.pop[None], n(M))
        e = torch.nn.functional.normalize(M + 1e-9, dim=1)
        self.sim = (e @ e.T).fill_diagonal_(0)
        self.fam = torch.from_numpy(fit["sub_family"].astype(np.int64)).to(dev)
        Q = T(fit["sub_Q"])
        self.Q = (Q - Q.min(1, keepdim=True)[0]) / (Q.max(1, keepdim=True)[0] - Q.min(1, keepdim=True)[0] + 1e-12)
        self.crit = n(T(fit["sub_criteria"]).T).T
        p = self.crit.clamp(min=1e-12)
        p = p / p.sum(0, keepdim=True)
        H = -(p * torch.log(p)).sum(0) / np.log(len(p))
        self.wg = (1 - H) / (1 - H).sum()
        self.unit = self.crit / torch.sqrt((self.crit ** 2).sum(0, keepdim=True) + 1e-12)
        self.mean, self.std = self.crit.mean(0), self.crit.std(0, unbiased=False) + 1e-9

    def set(self, alpha, wcf, wrl):
        self.alpha, self.wcf, self.wrl = alpha, wcf, wrl

    @staticmethod
    def norm(a):
        lo, hi = a.min(1, keepdim=True)[0], a.max(1, keepdim=True)[0]
        return torch.where(hi - lo < 1e-12, torch.full_like(a, 0.5), (a - lo) / (hi - lo).clamp(min=1e-12))

    def branches(self, x, last, held):
        B, L = x.shape
        K = len(self.pop)
        k = torch.arange(L, device=x.device)[None]
        m = k <= last[:, None]
        rho = (k + 1) * m / ((last + 1) * (last + 2) / 2.0)[:, None]
        W = torch.zeros(B, K, device=x.device).scatter_add(1, torch.where(m, x, 0), rho * m)  # recency weight of every occupation in the history
        n = self.norm
        hist = n(0.7 * n(W @ self.rows) + 0.3 * n(W @ self.sim) + 0.1 * self.pop[None])
        cf = n(0.85 * self.rows[held] + 0.15 * hist)
        F = len(self.Q)
        bias = torch.zeros(B, F, device=x.device).index_add(1, self.fam, W)
        fv = 0.7 * self.Q[self.fam[held]] + 0.3 * n(bias)
        rl = n(0.75 * fv[:, self.fam] + 0.25 * self.pop[None])
        u = torch.exp((W @ self.crit - self.mean) / self.std)
        u = u / u.sum(1, keepdim=True)
        return cf, rl, u

    def closeness(self, u, alpha):
        w = alpha * u + (1 - alpha) * self.wg
        v = self.unit[None] * w[:, None]
        hi, lo = v.max(1, keepdim=True)[0], v.min(1, keepdim=True)[0]
        a, b = torch.sqrt(((v - hi) ** 2).sum(2)), torch.sqrt(((v - lo) ** 2).sum(2))
        return self.norm(b / (a + b + 1e-12))

    def scores(self, x, last, held):
        cf, rl, u = self.branches(x, last, held)
        return self.wcf * cf + self.wrl * rl + (1 - self.wcf - self.wrl) * self.closeness(u, self.alpha)

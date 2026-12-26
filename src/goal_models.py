# -*- coding: utf-8 -*-
"""The networks and their training. PyTorch only, meant for a machine with a graphics card.

next      p of the next record. Recurrent (the CF network) or self-attention (SASRec)
arrival   the RL branch. For the career up to a record the expected number of first arrivals one, two, three, and four or more records later, for every occupation
goal      networks that read the goal and give the next step. Recurrent (GCSL) with the goal at the input or at both ends, from random weights or from those of the CF network, self-attention with the objective in front (IRN), recurrent on top of the frozen CF network
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = 4  # heads of the arrival network, the last one holds every distance from four on
NO = -1e9


class Careers:
    """Careers of one file as padded tables. K marks an empty place."""

    def __init__(self, seq, ptr, new, keep, K, dev):
        ln = np.diff(ptr)
        L = int(ln.max())
        m = np.arange(L)[None] < ln[:, None]
        x, w = np.full((len(ln), L), K, np.int64), np.zeros((len(ln), L), bool)
        x[m], w[m] = seq, new
        self.K, self.dev = K, dev
        self.X, self.NEW, self.LEN = torch.from_numpy(x).to(dev), torch.from_numpy(w).to(dev), torch.from_numpy(ln.astype(np.int64)).to(dev)
        self.keep = torch.arange(len(ln), device=dev) if keep is None else torch.from_numpy(np.flatnonzero(keep)).to(dev)


# ---------------------------------------------------------------- networks


class Recurrent(nn.Module):
    """The recurrent network on occupation identities (IdentityGRU in hcf_neural.py), same layers and names."""

    def __init__(self, K, width, drop):
        super().__init__()
        self.emb = nn.Embedding(K + 1, width, padding_idx=K)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(width, K)

    def states(self, x):
        return self.gru(self.drop(self.emb(x)))[0]

    def logits(self, h):
        return self.out(self.drop(h))

    def after(self, h, items):
        """States after one more record. h (B, W), items (B, C). Result (B, C, W)."""
        B, n = items.shape
        s = h[:, None].expand(B, n, h.shape[1]).reshape(1, B * n, -1).contiguous()
        return self.gru(self.emb(items.reshape(-1))[:, None], s)[0].view(B, n, -1)


class Block(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads, self.p = heads, drop
        self.a, self.b = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.join = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, x, bias):
        B, L, W = x.shape
        q, k, v = self.qkv(self.a(x)).view(B, L, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.join(y.transpose(1, 2).reshape(B, L, W)))
        return x + self.drop(self.ff(self.b(x)))


class Attention(nn.Module):
    """Causal self-attention over the records. With a goal the objective stands in front, every record sees it, and its attention carries one learned weight (IRN with one weight for all persons)."""

    def __init__(self, K, width, drop, blocks, goal, heads=2, longest=64):
        super().__init__()
        self.emb = nn.Embedding(K + 1, width, padding_idx=K)
        self.place = nn.Embedding(longest, width)
        self.blocks = nn.ModuleList([Block(width, heads, drop) for _ in range(blocks)])
        self.norm, self.drop, self.out = nn.LayerNorm(width), nn.Dropout(drop), nn.Linear(width, K)
        self.goal = nn.Embedding(K, width) if goal else None
        self.weight = nn.Parameter(torch.zeros(())) if goal else None

    def states(self, x, g=None):
        L = x.shape[1]
        e = self.emb(x) + self.place(torch.arange(L, device=x.device))
        if self.goal is not None:
            e = torch.cat([self.goal(g)[:, None], e], 1)
        n = e.shape[1]
        bias = torch.zeros(n, n, device=x.device, dtype=e.dtype).masked_fill(torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        if self.goal is not None:
            col = torch.zeros_like(bias)
            col[1:, 0] = 1.0
            bias = bias + col * self.weight
        h = self.drop(e)
        for b in self.blocks:
            h = b(h, bias)
        h = self.norm(h)
        return h[:, 1:] if self.goal is not None else h

    def logits(self, h, g=None):
        return self.out(h)


class Arrival(nn.Module):
    def __init__(self, K, width, drop, base=None):
        super().__init__()
        self.emb = nn.Embedding(K + 1, width, padding_idx=K)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.turn = nn.ModuleList([nn.Linear(width, width) for _ in range(H)])
        self.W = nn.Parameter(torch.randn(K, width) * 0.01)
        self.b = nn.Parameter(torch.zeros(H, K) if base is None else base.clone())

    def states(self, x):
        return self.gru(self.drop(self.emb(x)))[0]

    def logits(self, h, k):
        h = self.drop(h)
        return (h + self.turn[k](h)) @ self.W.T + self.b[k]

    after = Recurrent.after

    def rate(self, s, g, k):
        """Expected first arrivals of head k at goal g. s (n, C, W), g (n). Result (n, C)."""
        return torch.exp(torch.bmm(s + self.turn[k](s), self.W[g][:, :, None])[:, :, 0] + self.b[k][g][:, None])


class GoalNet(nn.Module):
    """Cloning of the careers that reached the goal. With a prior its log probability is added and only the rest is learned."""

    def __init__(self, K, width, drop, both, prior=None):
        super().__init__()
        self.emb = nn.Embedding(K + 1, width, padding_idx=K)
        self.goal = nn.Embedding(K, width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(width, K)
        self.mix = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * width, width)) if both else None
        object.__setattr__(self, "prior", prior)  # no part of the module, never trained or saved
        if prior is not None:
            nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def states(self, x, g):
        return self.gru(self.drop(self.emb(x) + self.goal(g)[:, None]))[0]

    def logits(self, h, g):
        h = self.drop(h)
        if self.mix is not None:
            e = self.goal(g)
            h = h + e + self.mix(torch.cat([h, e], 1))
        return self.out(h)


def start_from(net, cf):
    """A goal network that begins as the trained CF network. The goal adds nothing before the first update."""
    with torch.no_grad():
        for a, b in ((net.emb, cf.emb), (net.gru, cf.gru), (net.out, cf.out)):
            a.load_state_dict(b.state_dict())
        nn.init.zeros_(net.goal.weight)
        nn.init.zeros_(net.mix[-1].weight), nn.init.zeros_(net.mix[-1].bias)
    return net


# ---------------------------------------------------------------- losses


def next_loss(net, c, ix):
    """Cross-entropy of every next record of the careers ix, summed, and their number."""
    ln = c.LEN[ix]
    L = int(ln.max())
    x = c.X[ix, :L]
    m = torch.arange(L - 1, device=x.device)[None] < (ln - 1)[:, None]
    s = net.logits(net.states(x[:, :-1])[m])
    return F.cross_entropy(s, x[:, 1:][m], reduction="sum"), int(m.sum()), s, x[:, 1:][m]


def arrivals(x, new):
    """Every pair of a record u and a later record that brings an occupation for the first time. Row, u, head, occupation."""
    L = x.shape[1]
    r = torch.arange(L, device=x.device)
    b, u, k = torch.nonzero(new[:, None, :] & (r[None, :] > r[:, None])[None], as_tuple=True)
    return b, u, (k - u).clamp(max=H) - 1, x[b, k]


def arrival_loss(net, x, new, ln):
    """Poisson loss of the expected number of first arrivals, summed over records, heads and occupations, and the number of records."""
    L = x.shape[1]
    m = torch.arange(L, device=x.device)[None] < ln[:, None]
    h = net.states(x)[m]
    at = torch.cumsum(m.reshape(-1).long(), 0).reshape(m.shape) - 1
    b, u, k, y = arrivals(x, new)
    tot = 0.0
    for q in range(H):
        s, i = net.logits(h, q), k == q
        tot = tot + torch.exp(s).sum() - s[at[b[i], u[i]], y[i]].sum()
    return tot, int(m.sum())


def goal_places(c, only_kept):
    """Person and place of every occupation that can be a goal, held for the first time at the third record or later."""
    m = c.NEW.clone()
    m[:, :2] = False
    if only_kept:
        k = torch.zeros(len(m), dtype=torch.bool, device=c.dev)
        k[c.keep] = True
        m &= k[:, None]
    return torch.nonzero(m, as_tuple=True)


def goal_scores(net, X, p, tau):
    """Scores of all steps for every real move before the goal is reached, and the steps. Held occupation and goal are left out."""
    K = net.emb.num_embeddings - 1
    L = int(tau.max()) - 1
    col = torch.arange(L, device=X.device)
    x = torch.where(col[None] <= (tau - 2)[:, None], X[p, :L], K)
    g = X[p, tau]
    t = col[None] + 1  # a state after record t - 1 is used for the step at t
    m = (t < tau[:, None]) & (X[p, 1:L + 1] != X[p, :L])
    r, c = torch.nonzero(m, as_tuple=True)
    h = net.states(x, g)[r, c]
    s = net.logits(h, g[r])
    prior = getattr(net, "prior", None)
    if prior is not None:
        with torch.no_grad():
            lp = torch.log_softmax(prior.logits(prior.states(x)[r, c]), 1)
        s = s + lp
    i = torch.arange(len(r), device=X.device)
    s = s.index_put((i, X[p[r], c]), torch.tensor(NO, device=s.device, dtype=s.dtype)).index_put((i, g[r]), torch.tensor(NO, device=s.device, dtype=s.dtype))
    return s, X[p[r], c + 1]


# ---------------------------------------------------------------- training


def hits(s, y, k):
    return int(((s > s.gather(1, y[:, None])).sum(1) < k).sum())


def fit(net, order, batches, step_loss, check, better, lr, epochs, patience, say, clip=None):
    """One loop for all networks. `check` returns the validation value, `better` compares two of them."""
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    best, state, wait, rec = None, None, 0, []
    for ep in range(1, epochs + 1):
        t0, a, b = time.time(), 0.0, 0
        net.train()
        for ix in order().split(batches):
            opt.zero_grad(set_to_none=True)
            l, n = step_loss(ix)
            if n == 0:
                continue
            (l / n).backward()
            if clip:
                nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            a, b = a + float(l.detach()), b + n
        net.eval()
        with torch.no_grad():
            v = check()
        assert math.isfinite(a) and math.isfinite(v), "a value that is not a number"
        rec.append({"epoch": ep, "train": a / b, "val": v, "seconds": round(time.time() - t0, 1)})
        say(rec[-1])
        if best is None or better(v, best):
            best, wait, state = v, 0, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(state)
    return net.eval(), rec


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_next(net, tr, va, lr, epochs, patience, say):
    """Validation value R@10 of the next record of every kept validation person."""

    def loss(ix):
        l, n, _, _ = next_loss(net, tr, ix)
        return l, n

    def check():
        a = b = 0
        for ix in va.keep.split(2048):
            _, n, s, y = next_loss(net, va, ix)
            a, b = a + hits(s, y, 10), b + n
        return 100.0 * a / b

    return fit(net, lambda: torch.randperm(len(tr.X), device=tr.dev), 512, loss, check, lambda x, y: x > y, lr, epochs, patience, say)


def arrival_base(tr):
    """Log rate of every occupation and head over all records of the training file, the start of the output bias."""
    count = torch.zeros(H, tr.K, device=tr.dev)
    for ix in torch.arange(len(tr.X), device=tr.dev).split(20000):
        _, _, k, y = arrivals(tr.X[ix], tr.NEW[ix])
        count += torch.bincount(k * tr.K + y, minlength=H * tr.K).view(H, tr.K)
    return torch.log((count + 0.5) / int(tr.LEN.sum()))


def train_arrival(net, tr, va, lr, epochs, patience, say):
    """Validation value is the Poisson loss for each record of the kept validation persons."""

    def of(c, ix):
        L = int(c.LEN[ix].max())
        return arrival_loss(net, c.X[ix, :L], c.NEW[ix, :L], c.LEN[ix])

    def check():
        v = [of(va, ix) for ix in va.keep.split(1024)]
        return float(sum(float(x[0]) for x in v)) / sum(x[1] for x in v)

    return fit(net, lambda: torch.randperm(len(tr.X), device=tr.dev), 512, lambda ix: of(tr, ix), check, lambda x, y: x < y, lr, epochs, patience, say, clip=5.0)


def train_goal(net, tr, va, lr, epochs, patience, say):
    """Validation value is HR@5 over all instances of the kept validation persons."""
    p, t = goal_places(tr, False)
    vp, vt = goal_places(va, True)

    def loss(ix):
        s, y = goal_scores(net, tr.X, p[ix], t[ix])
        return F.cross_entropy(s, y, reduction="sum"), len(y)

    def check():
        a = b = 0
        for ix in torch.arange(len(vp), device=va.dev).split(2048):
            s, y = goal_scores(net, va.X, vp[ix], vt[ix])
            a, b = a + hits(s, y, 5), b + len(y)
        return 100.0 * a / b

    return fit(net, lambda: torch.randperm(len(p), device=tr.dev), 1024, loss, check, lambda x, y: x > y, lr, epochs, patience, say)

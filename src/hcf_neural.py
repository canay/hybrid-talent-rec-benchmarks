# -*- coding: utf-8 -*-
"""Neural models. The GRU on occupation identities and the STEP predictor on given text embeddings.

The STEP model class is the released one. Its source file is not imported, because it pulls in packages the predictor does not need. The class definitions are read from the
unchanged file, whose hash is checked, and run as they are. Training follows the released loop (AdamW, cosine schedule per epoch, label smoothing 0.1, clipping at 1.0,
batch 64, at most 10 epochs, patience 2). One run is one unit. It writes one result file at the end, in one step, and is skipped when the file is there.
"""
import ast
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STEP_FILE = Path(__file__).resolve().parents[1] / "third_party/step_158e2e81/step/predictor/step_model.py"
STEP_SHA = "288330bb65bd608a"
INTERVALS = ("released", "equation3", "neutral_last", "none")


def step_class():
    """The released STEP class, taken from the unchanged file."""
    b = STEP_FILE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(b).hexdigest().startswith(STEP_SHA), "the released file was changed"
    names = {"LearnableTemperature", "TimeDecayGRUCell", "FiLMConditioning", "AttentionPooling", "l2_normalize", "STEP"}
    body = [n for n in ast.parse(b.decode("utf-8")).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in body} == names
    space = {"torch": torch, "nn": nn, "F": F}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(STEP_FILE), "exec"), space)
    return space["STEP"]


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ranks_from(scores, target, key):
    """Rank of the target. Equal scores are ordered by how often an occupation follows another record in training."""
    assert torch.isfinite(scores).all(), "a score is not a number"
    x, y = scores.gather(1, target[:, None]), key[target][:, None]
    return (1 + (scores > x).sum(1) + ((scores == x) & (key[None, :] < y)).sum(1)).to(torch.int32)


def intervals(day, start, pos, mode):
    """Years between jobs for every history, padded to the longest one. The value at step k decays the state before job k is read.

    released      step k takes the time from job k to the job after it, the last step the time to the job that is to be predicted
    equation3     step k takes the time from the job before to job k, the first step is neutral and has no effect
    neutral_last  as released with 1.0 at the last step
    none          1.0 everywhere, the released behaviour without dates
    """
    n = pos - start
    L = int(n.max())
    col = np.arange(L)[None, :]
    inside = col < n[:, None]
    out = np.ones((len(pos), L), np.float32)
    if mode == "none":
        return out
    at = np.minimum(start[:, None] + col, len(day) - 1)
    d = day.astype(np.int64)
    if mode == "equation3":
        m = inside & (col > 0)
        out[m] = ((d[at] - d[np.maximum(at - 1, 0)]) / 365.0)[m]
    else:
        m = inside & (col < n[:, None] - 1) if mode == "neutral_last" else inside
        out[m] = ((d[np.minimum(at + 1, len(day) - 1)] - d[at]) / 365.0)[m]
    return out


class StepData:
    """Instances of one split, grouped in batches on the fly. Texts are rows of an embedding table."""

    def __init__(self, src, split, mode, education, keep=None, device="cpu"):
        from hcf_data import instances

        seq, ptr = src.seq(split)
        self.pos, self.person = instances(ptr, keep=keep)
        self.start = ptr[self.person]
        self.seq, self.day, self.mode, self.device = seq, src.a[f"{split}_day"], mode, device
        self.target = torch.from_numpy(seq[self.pos].astype(np.int64))
        self.edu = src.a[f"{split}_edu"].astype(np.int64)[self.person] if education else np.zeros(len(self.pos), np.int64)

    def __len__(self):
        return len(self.pos)

    def batch(self, ix):
        start, pos = self.start[ix], self.pos[ix]
        n = pos - start
        L = int(n.max())
        col = np.arange(L)[None, :]
        mask = col < n[:, None]
        job = np.where(mask, self.seq[np.minimum(start[:, None] + col, len(self.seq) - 1)], 0)
        t = np.where(mask, intervals(self.day, start, pos, self.mode), 0.0).astype(np.float32)
        put = lambda a: torch.from_numpy(a).to(self.device, non_blocking=True)
        return put(job.astype(np.int64)), put(t), put(mask), put(self.edu[ix]), self.target[ix].to(self.device)


def amp(device):
    """Autocast in bfloat16 as released on a GPU that supports it, otherwise full precision."""
    on = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=on), on


@torch.no_grad()
def step_ranks(model, data, hist, cand, key, size=2048):
    model.eval()
    out, (ctx, _) = [], amp(hist.device)
    for a in range(0, len(data), size):
        job, t, mask, edu, y = data.batch(np.arange(a, min(a + size, len(data))))
        with ctx:
            s = model.compute_similarity_logits(model(hist[job] * mask[..., None], timespans=t, mask=mask, degree=edu), cand)
        out.append(ranks_from(s.float(), y, key).cpu())
    return torch.cat(out).numpy().astype(np.int16)


def train_step_model(train, val, hist, cand, key, seed, epochs=10, patience=2, batch=64, lr=1e-3, wd=1e-4, log=print, limit=None):
    """Released training loop on prepared instances. Returns the model with the best validation R@10 and the history of the run."""
    seed_all(seed)
    dev = hist.device
    model = step_class()(input_size=hist.shape[1], hidden_size=64, output_size=hist.shape[1], dropout=0.1, num_degree_classes=5, degree_embed_dim=16, clamp_max=20.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)
    ctx, on = amp(dev)
    best, state, wait, hist_log = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        t0, tot = time.time(), 0.0
        model.train()
        order = torch.randperm(len(train)).numpy()[:limit]
        for a in range(0, len(order), batch):
            job, t, mask, edu, y = train.batch(order[a:a + batch])
            opt.zero_grad(set_to_none=True)
            with ctx:
                loss = loss_of(model.compute_similarity_logits(model(hist[job] * mask[..., None], timespans=t, mask=mask, degree=edu), cand), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(y)
        r = step_ranks(model, val, hist, cand, key)
        r10 = 100.0 * float((r <= 10).mean())
        sched.step()
        hist_log.append({"epoch": ep, "loss": tot / len(order), "val_R@10": r10, "seconds": round(time.time() - t0, 1)})
        log(hist_log[-1])
        if r10 > best:
            best, wait, state = r10, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model, {"best_val_R@10": best, "best_epoch": max(hist_log, key=lambda x: x["val_R@10"])["epoch"], "epochs": hist_log, "autocast_bf16": on}


# ---------------------------------------------------------------- GRU on identities


class IdentityGRU(nn.Module):
    def __init__(self, K, width, drop):
        super().__init__()
        self.emb = nn.Embedding(K + 1, width, padding_idx=K)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(width, K)

    def forward(self, x, ok=None):
        h = self.gru(self.drop(self.emb(x)))[0]
        return self.out(self.drop(h if ok is None else h[ok]))


def careers_batch(seq, ptr, persons, K, device):
    """Inputs (all records but the last) and targets (all records but the first), padded. Padded targets are -100."""
    a, n = ptr[persons], np.diff(ptr)[persons] - 1
    L = int(n.max())
    col = np.arange(L)[None, :]
    m = col < n[:, None]
    at = np.minimum(a[:, None] + col, len(seq) - 2)
    x, y = np.where(m, seq[at], K).astype(np.int64), np.where(m, seq[at + 1], -100).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def gru_ranks(model, seq, ptr, persons, key, size=2048):
    """Ranks of every instance of the persons, in the order person by person, position by position."""
    model.eval()
    out = []
    for a in range(0, len(persons), size):
        x, y = careers_batch(seq, ptr, persons[a:a + size], model.out.out_features, key.device)
        ok = y >= 0
        out.append(ranks_from(model(x, ok), y[ok], key).cpu())
    return torch.cat(out).numpy().astype(np.int16)


def train_gru(seq, ptr, val, K, key, seed, width, drop, lr, keep=None, epochs=15, patience=2, batch=512, log=print):
    """val is (seq, ptr, persons). keep marks the training persons in use."""
    seed_all(seed)
    dev = key.device
    model = IdentityGRU(K, width, drop).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    persons = np.arange(len(ptr) - 1) if keep is None else np.flatnonzero(keep)
    best, state, wait, rec = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        t0, tot, cnt = time.time(), 0.0, 0
        model.train()
        order = persons[torch.randperm(len(persons)).numpy()]
        for a in range(0, len(order), batch):
            x, y = careers_batch(seq, ptr, order[a:a + batch], K, dev)
            ok = y >= 0
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, ok), y[ok])
            loss.backward()
            opt.step()
            tot, cnt = tot + loss.item() * int(ok.sum()), cnt + int(ok.sum())
        r10 = 100.0 * float((gru_ranks(model, val[0], val[1], val[2], key) <= 10).mean())
        rec.append({"epoch": ep, "loss": tot / cnt, "val_R@10": r10, "seconds": round(time.time() - t0, 1)})
        log(rec[-1])
        if r10 > best:
            best, wait, state = r10, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model, {"best_val_R@10": best, "best_epoch": max(rec, key=lambda x: x["val_R@10"])["epoch"], "epochs": rec, "perplexity": math.exp(min(50.0, rec[-1]["loss"]))}


GRU_GRID = [{"width": w, "drop": d, "lr": r} for w in (64, 128, 256) for d in (0.1, 0.3) for r in (0.001, 0.0003)]


# ---------------------------------------------------------------- one unit on disk


def write_unit(path, meta, **arrays):
    """Result file of one unit, written beside its place and moved there in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def read_unit(path):
    z = np.load(path, allow_pickle=False)
    return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}

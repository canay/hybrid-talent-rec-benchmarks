# -*- coding: utf-8 -*-
"""Data layer.

Reads the official files of JobHop v2 and Karrierewege, applies the rules of Online Resource 1, Sect. S1, maps every record to one candidate, finds the twins and stores compact arrays
in HCF_PREP. Identifiers of resumes never leave that folder.

Usage: python hcf_data.py jobhop | karrierewege
Environment: HCF_DATA (folder with the public files), HCF_PREP (folder for the arrays, default HCF_DATA/prepared).
"""
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("HCF_DATA", str(Path(__file__).resolve().parents[1] / "data")))
PREP = Path(os.environ.get("HCF_PREP", str(DATA / "prepared")))
SPLITS = ("train", "val", "test")
DEGREE = {"None": 0, "Secondary school": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
# numbers that the preparation has to give
EXPECT = {
    "jobhop": {"persons": (232780, 29093, 29221), "transitions": (1022647, 128089, 128280), "clean_test": (27744, 119119), "units": 29110, "candidates": 3007},
    "karrierewege": {"persons": (455129, 56909, 56850), "transitions": (1529528, 191556, 190397), "clean_test": (55618, 181823), "units": 56741, "candidates": 3026},
}


def check_inputs(source):
    """The public files must be the ones of the study. Their SHA-256 values are in inputs.json beside this file."""
    want = json.loads((Path(__file__).resolve().parent / "inputs.json").read_text(encoding="utf-8"))
    for name, h in want.items():
        if name.startswith({"jobhop": "jobhop_v2/", "karrierewege": "karrierewege/"}[source]) or name.startswith("esco"):
            got = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
            assert got == h, f"{name} is not the file of the study"


def record(source):
    """Counts and hash of the prepared arrays, written by build."""
    return json.loads((PREP / f"{source}_counts.json").read_text(encoding="utf-8"))


def quarter(x):
    """Quarter index of a value such as 'Q3 2014', -1 when it is missing or not of this form."""
    if isinstance(x, str) and len(x) == 7 and x[0] == "Q" and x[1] in "1234" and x[3:].isdigit():
        return int(x[3:]) * 4 + int(x[1]) - 1
    return -1


def quarter_day(q):
    """Day number of the first day of a quarter."""
    y, k = divmod(int(q), 4)
    return (np.datetime64(f"{y:04d}-{k * 3 + 1:02d}-01") - np.datetime64("1970-01-01")).astype(int)


def candidates(source):
    """Candidate table in a fixed order, by code, with the added labels of Karrierewege at the end."""
    e = pd.read_csv(DATA / "esco_v1.1.2/occupations_en.csv", dtype=str)[["title", "code"]]
    e["title"] = e["title"].str.strip()
    e = e.sort_values("code", kind="stable").reset_index(drop=True)
    if source == "karrierewege":
        x = pd.read_csv(DATA / "esco_v1.1.2/karrierewege_extra_labels.csv", dtype=str)[["title", "code"]].sort_values(["code", "title"], kind="stable")
        e = pd.concat([e, x], ignore_index=True)
    assert e["title"].is_unique and e["title"].notna().all() and e["code"].notna().all()
    if source == "jobhop":
        assert e["code"].is_unique
    assert len(e) == EXPECT[source]["candidates"], len(e)
    return e


def read_split(source, split):
    """Records of the eligible persons of one file, sorted, one row per labelled record."""
    if source == "jobhop":
        d = pd.read_parquet(DATA / f"jobhop_v2/JobHop_v2_{split}.parquet", columns=["resume_id", "matched_code", "start_date", "end_date", "university_level"])
        u = {v: quarter(v) for v in pd.unique(pd.concat([d["start_date"], d["end_date"]]))}
        assert d["matched_code"].notna().all(), "a record without an occupation code"
        d["a"], d["b"] = d["start_date"].map(u).astype(int), d["end_date"].map(u).astype(int)
        d["s"] = d["a"].where(d["a"] >= 0, d["b"])
        d = d[~d["resume_id"].isin(d.loc[d["s"] < 0, "resume_id"].unique())]
        d = d.sort_values(["resume_id", "s"], kind="stable")
        d["edu"] = d["university_level"].map(lambda v: DEGREE.get(str(v), 0)).astype(int)
        d["edu"] = d.groupby("resume_id", sort=False)["edu"].transform("first")
        d = d.rename(columns={"resume_id": "pid", "matched_code": "key"})
        known = d["key"] != "unknown"
        d["pos"] = np.arange(len(d))
        d = d[known.values][["pid", "key", "a", "b", "s", "edu", "pos"]]
    else:
        name = "validation" if split == "val" else split
        fs = sorted((DATA / "karrierewege/raw").glob(f"{name}_*.parquet"))
        assert fs, name
        d = pd.concat([pd.read_parquet(f, columns=["_id", "experience_order", "preferredLabel_en"]) for f in fs], ignore_index=True)
        d = d.sort_values(["_id", "experience_order"], kind="stable").rename(columns={"_id": "pid", "preferredLabel_en": "key"})
        assert d["key"].notna().all()
        d["key"] = d["key"].str.strip()
        d["a"] = d["b"] = d["s"] = -1
        d["edu"] = 0
        d["pos"] = np.arange(len(d))
        d = d[["pid", "key", "a", "b", "s", "edu", "pos"]]
    n = d.groupby("pid", sort=False)["key"].transform("size")
    return d[n.values >= 2].reset_index(drop=True)


def text(values):
    """Plain numpy text, whatever string type pandas uses."""
    return np.array([str(x) for x in values], dtype=np.str_)


def to_arrays(d, index):
    """Compact arrays of one split. gap marks a record whose predecessor in the career was removed as unlabelled."""
    pid = d["pid"].values
    cut = np.flatnonzero(pid[1:] != pid[:-1]) + 1
    ptr = np.concatenate([[0], cut, [len(pid)]]).astype(np.int64)
    seq = d["key"].map(index)
    assert seq.notna().all(), "a record outside the candidate list: " + str(d.loc[seq.isna(), "key"].unique()[:5])
    gap = np.zeros(len(d), bool)
    gap[1:] = np.diff(d["pos"].values) > 1
    gap[ptr[:-1]] = False
    s = d["s"].values
    uq = np.unique(s[s >= 0])
    day = np.zeros(len(d), np.int32)
    if len(uq):
        table = {int(q): int(quarter_day(q)) for q in uq}
        day = np.array([table[int(q)] for q in s], np.int32)
    return {"seq": seq.astype(np.int32).values, "ptr": ptr, "start": d["a"].values.astype(np.int32), "end": d["b"].values.astype(np.int32), "sortq": s.astype(np.int32), "day": day,
            "edu": d["edu"].values[ptr[:-1]].astype(np.int8), "gap": gap, "pid": text(pid[ptr[:-1]])}


# ---------------------------------------------------------------- twins


def long_varied(s):
    return len(s) >= 5 and len(set(s)) >= 4


def careers(a):
    """person number -> (tuple of occupations, set of dated jobs with both quarters)"""
    seq, ptr, st, en = a["seq"].tolist(), a["ptr"].tolist(), a["start"].tolist(), a["end"].tolist()
    out = {}
    for p in range(len(ptr) - 1):
        i, j = ptr[p], ptr[p + 1]
        out[p] = (tuple(seq[i:j]), {(seq[k], st[k], en[k]) for k in range(i, j) if st[k] >= 0 and en[k] >= 0})
    return out


def twin_pairs(T, S, same=False):
    """Pairs (person of T, person of S) linked by the list rule or by the date rule."""
    full, beg, dated = defaultdict(list), defaultdict(list), defaultdict(list)
    need = set().union(*(v[1] for v in T.values())) if T else set()
    want = {s[:m] for s, _ in T.values() for m in range(5, len(s) + 1) if long_varied(s[:m])}
    for r, (s, j) in S.items():
        for m in range(5, len(s) + 1):
            if s[:m] in want:
                (full if m == len(s) else beg)[s[:m]].append(r)
        for x in j:
            if x in need:
                dated[x].append(r)
    pairs = set()
    for r, (s, j) in T.items():
        if long_varied(s):
            pairs |= {(r, x) for x in full.get(s, ())} | {(r, x) for x in beg.get(s, ())}
        for m in range(5, len(s)):
            if long_varied(s[:m]):
                pairs |= {(r, x) for x in full.get(s[:m], ())}
        occ = defaultdict(set)
        for x in j:
            for k in dated.get(x, ()):
                occ[k].add(x[0])
        pairs |= {(r, k) for k, o in occ.items() if len(o) >= 3}
    return {(a, b) for a, b in pairs if not (same and a == b)}


def components(n, pairs):
    """Group number of each of n persons after linking the pairs."""
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in pairs:
        par[find(a)] = find(b)
    root = np.array([find(x) for x in range(n)])
    return np.unique(root, return_inverse=True)[1].astype(np.int32)


def build(source):
    t0 = time.time()
    check_inputs(source)
    c = candidates(source)
    index = {k: i for i, k in enumerate(c["code"] if source == "jobhop" else c["title"])}
    arr, care = {}, {}
    for sp in SPLITS:
        a = to_arrays(read_split(source, sp), index)
        care[sp] = careers(a)
        arr.update({f"{sp}_{k}": v for k, v in a.items()})
        print(source, sp, "persons", len(a["ptr"]) - 1, "transitions", len(a["seq"]) - len(a["ptr"]) + 1, round(time.time() - t0), "s", flush=True)
    persons = tuple(len(arr[f"{sp}_ptr"]) - 1 for sp in SPLITS)
    trans = tuple(len(arr[f"{sp}_seq"]) - p for sp, p in zip(SPLITS, persons))
    n = persons[2]
    tr, va = twin_pairs(care["test"], care["train"]), twin_pairs(care["test"], care["val"])
    flag = lambda pairs, m, k=0: np.isin(np.arange(m), np.fromiter({p[k] for p in pairs}, int, len({p[k] for p in pairs})))
    arr["test_twin_train"], arr["test_twin_val"] = flag(tr, n), flag(va, n)
    arr["val_twin_train"] = flag(twin_pairs(care["val"], care["train"]), persons[1])
    arr["train_twin_of_test"] = flag(tr, persons[0], 1)
    arr["test_unit"] = components(n, twin_pairs(care["test"], care["test"], same=True))
    clean = ~(arr["test_twin_train"] | arr["test_twin_val"])
    size = np.diff(arr["test_ptr"]) - 1
    got = {"persons": persons, "transitions": trans, "clean_test": (int(clean.sum()), int(size[clean].sum())), "units": int(arr["test_unit"].max()) + 1, "candidates": len(c)}
    print(got, flush=True)
    if got != EXPECT[source]:
        sys.exit(f"STOP, counts differ from the study: {EXPECT[source]}")
    arr["codes"], arr["labels"] = text(c["code"]), text(c["title"])
    assert all(v.dtype != object for v in arr.values()), "an array that numpy cannot load again"
    PREP.mkdir(parents=True, exist_ok=True)
    out = PREP / f"{source}.npz"
    np.savez_compressed(out, **arr)
    note = {"source": source, "counts": {k: list(v) if isinstance(v, tuple) else v for k, v in got.items()}, "clean_val": [int((~arr["val_twin_train"]).sum()), int((np.diff(arr["val_ptr"]) - 1)[~arr["val_twin_train"]].sum())],
            "train_twins_of_test": int(arr["train_twin_of_test"].sum()), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (PREP / f"{source}_counts.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    print(json.dumps(note), round(time.time() - t0), "s")


class Source:
    """Prepared arrays of one source with the views the models need."""

    def __init__(self, name, path=None):
        path = path or PREP / f"{name}.npz"
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == record(name)["sha256"], "the prepared arrays were changed"
        z = np.load(path, allow_pickle=False)
        self.name, self.a = name, {k: z[k] for k in z.files if not k.endswith("_pid")}
        self.codes, self.labels, self.K = self.a["codes"], self.a["labels"], len(self.a["codes"])
        self.groups = isco_groups(self.codes)

    def seq(self, sp):
        return self.a[f"{sp}_seq"], self.a[f"{sp}_ptr"]

    def clean(self, sp):
        """Persons used under the clean condition, None for the training file."""
        return ~(self.a["test_twin_train"] | self.a["test_twin_val"]) if sp == "test" else ~self.a["val_twin_train"]


def isco_groups(codes):
    """Group numbers of every candidate, columns are the four-, three-, two- and one-digit levels."""
    g = np.zeros((len(codes), 4), np.int32)
    for c, k in enumerate((4, 3, 2, 1)):
        g[:, c] = np.unique([str(x)[:k] for x in codes], return_inverse=True)[1]
    return g


def instances(ptr, last_only=False, keep=None):
    """Position of the target and person of every instance. The history of an instance starts at ptr[person] and ends before the target."""
    n = np.diff(ptr)
    person = np.repeat(np.arange(len(n)), n)
    pos = np.arange(ptr[-1])
    first = np.zeros(ptr[-1], bool)
    first[ptr[:-1]] = True
    m = ~first
    if last_only:
        m = np.zeros(ptr[-1], bool)
        m[ptr[1:] - 1] = True
    if keep is not None:
        m &= keep[person]
    return pos[m].astype(np.int64), person[m].astype(np.int32)


def merge_repeats(seq, ptr):
    """Careers with equal neighbours merged, careers with fewer than two records left out. Returns seq, ptr and the kept persons."""
    first = np.zeros(len(seq), bool)
    first[ptr[:-1]] = True
    k = first.copy()
    k[1:] |= seq[1:] != seq[:-1]
    person = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))[k]
    s = seq[k]
    n = np.bincount(person, minlength=len(ptr) - 1)
    ok = n >= 2
    return s[ok[person]], np.concatenate([[0], np.cumsum(n[ok])]).astype(np.int64), np.flatnonzero(ok)


if __name__ == "__main__":
    build(sys.argv[1])

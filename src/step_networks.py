# -*- coding: utf-8 -*-
"""The STEP comparator. Embeddings of the occupation texts by a public encoder, then the runs of the released predictor.

python step_networks.py texts <source>          writes GOAL_DATA/text_<source>.npz, needs the package sentence-transformers
python step_networks.py train <source> <seed>   writes GOAL_DATA/step_<source>_s<seed>.npz, the study uses the seeds 42 to 46

The encoder is intfloat/multilingual-e5-base without adaptation. The predictor runs without its education input. On JobHop v2 it reads the time between two jobs, the records of Karrierewege carry no dates.
Training is train_step_model of hcf_neural.py, which follows the released loop. The run with the best hit rate among ten on the clean validation careers is kept.
Environment: HCF_DATA, HCF_PREP (as hcf_data.py), GOAL_DATA (output folder), STEP_LIMIT (instances per epoch, for a trial only).
"""
import os
import sys

import numpy as np

import hcf_data as D
from goal_prep import GOAL

ENCODER = "intfloat/multilingual-e5-base"


def occupation_texts(source):
    """History and target text of every candidate, in the wording of the released loaders."""
    import pandas as pd

    c = D.candidates(source)
    e = pd.read_parquet(D.DATA / "esco_v1.1.2/df_occupations_en_v112.parquet")
    if source == "jobhop":
        m = dict(zip(e["code"], zip(e["preferredLabel"], e["description"])))
        t, last = [m[x] for x in c["code"]], "esco description"
    else:
        own = {}  # wording of the training file, for labels that do not occur there the wording of ESCO 1.1.2
        for f in sorted((D.DATA / "karrierewege/raw").glob("train_*.parquet")):
            g = pd.read_parquet(f, columns=["preferredLabel_en", "description_en"]).drop_duplicates()
            for a, b in zip(g["preferredLabel_en"], g["description_en"]):
                assert own.setdefault(a.strip(), (a, b)) == (a, b), a
        m = {a.strip(): (a, b) for a, b in zip(e["preferredLabel"], e["description"])}
        t, last = [own.get(x) or m[x] for x in c["title"]], "description"
    return [f"role: {a} \n description: {b}" for a, b in t], [f"esco role: {a} \n {last}: {b}" for a, b in t]


def texts(source):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(ENCODER)
    his, tar = occupation_texts(source)
    h, c = model.encode(his), model.encode(tar)
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    GOAL.mkdir(parents=True, exist_ok=True)
    np.savez(GOAL / f"text_{source}.npz", history=h.astype("float32"), candidates=c.astype("float32"))
    print("table", source, h.shape)


def by_popularity(src):
    """Place of every candidate when they are sorted by how often they follow another record in training."""
    seq, ptr = src.seq("train")
    pop = np.bincount(seq[D.instances(ptr)[0]], minlength=src.K)
    key = np.empty(src.K, np.int64)
    key[np.lexsort((np.arange(src.K), -pop))] = np.arange(src.K)
    return key


def train(source, seed):
    import torch
    from hcf_neural import StepData, train_step_model, write_unit

    src, dev = D.Source(source), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(GOAL / f"text_{source}.npz")
    hist, cand = (torch.from_numpy(z[k]).float().to(dev) for k in ("history", "candidates"))
    assert hist.shape[0] == cand.shape[0] == src.K
    mode = "equation3" if source == "jobhop" else "none"
    tr = StepData(src, "train", mode, False, device=dev)
    va = StepData(src, "val", mode, False, keep=src.clean("val"), device=dev)
    limit = int(os.environ.get("STEP_LIMIT", "0")) or None
    model, rec = train_step_model(tr, va, hist, cand, torch.from_numpy(by_popularity(src)).to(dev), seed, limit=limit)
    write_unit(GOAL / f"step_{source}_s{seed}.npz", {**rec, "torch": torch.__version__}, **{n: v.detach().cpu().numpy() for n, v in model.state_dict().items()})


if __name__ == "__main__":
    texts(sys.argv[2]) if sys.argv[1] == "texts" else train(sys.argv[2], int(sys.argv[3]))

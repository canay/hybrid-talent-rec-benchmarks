# -*- coding: utf-8 -*-
"""Number of sweeps after which the recursion settles, and the time that one table of arrival values takes with four processor threads. Added after the test, decides nothing.

python sweeps.py <folder of the arrays> <choose.json> <out.json>
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import goal_lists as L  # noqa: E402


def sweeps(P, tol=1e-9, most=400):
    """The loop of goal_lists.counted with a counter. The first term of the sum is the first move, every sweep adds one more."""
    off = 1.0 - torch.eye(len(P), dtype=P.dtype)
    step, value = P, P.clone()
    for n in range(1, most + 1):
        step = P @ (step * off)
        value = value + step
        if float(step.max()) < tol:
            return n, value
    raise RuntimeError("the value did not settle")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    data, ch = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["sources"]
    res = {"threads": torch.get_num_threads(), "torch": torch.__version__, "processor": platform.processor()}
    for s in ("jobhop", "karrierewege"):
        with np.load(data / f"{s}_fit.npz", allow_pickle=False) as z:
            f = {k: z[k] for k in ("Q", "on", "arrived", "open", "isco")}
        a = time.perf_counter()
        Pm = torch.from_numpy(f["Q"]).clone().fill_diagonal_(0)
        P1 = torch.from_numpy(f["on"].astype(np.float32))[:, None] * (Pm / Pm.sum(1, keepdim=True))
        n, cu = sweeps(P1)
        b = time.perf_counter()
        O, N, groups = (torch.from_numpy(f[k].astype(t)) for k, t in (("arrived", np.float64), ("open", np.float64), ("isco", np.int64)))
        # Eq. 8, the factor of every pair from observed over expected first arrivals
        w = L.shrunk(O, N * cu.double(), groups, float(ch[s]["strength"][0]))
        c = time.perf_counter()
        assert torch.equal(cu, L.counted(P1)), "the counter changed the value"
        res[s] = {"occupations": len(P1), "sweeps": n, "seconds of the recursion": round(b - a, 1), "seconds of the correction": round(c - b, 1), "pairs": int(w.numel())}
        print(s, res[s], flush=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")

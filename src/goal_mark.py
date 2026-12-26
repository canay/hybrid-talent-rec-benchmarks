# -*- coding: utf-8 -*-
"""Hashes of code and inputs, and the marker of the frozen plan. Used by goal_prep.py and goal_run.py."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_seen = {}


def sha(path):
    """SHA-256 of a file, computed once for each state of the file."""
    p = Path(path)
    st = p.stat()
    k = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if k not in _seen:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _seen[k] = h.hexdigest()
    return _seen[k]


def code_hashes():
    """Every program, the settings it reads and the released STEP file. Line ends do not count."""
    files = sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.json")) + [HERE.parent / "third_party/step_158e2e81/step/predictor/step_model.py"]
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] for p in files}


def finished_units(out, marker, names, small=1.0):
    """The marker, after a check that the choices and the named result files are the ones that the run wrote under it. For programs that read results."""
    out, z = Path(out), json.loads(Path(marker).read_text(encoding="utf-8"))
    bad = [] if sha(out / "choose.json") == z["choose"] else ["choose"]
    if z["small"] != small:
        bad.append(f"share of the careers {z['small']}")
    for n in names:
        s, f = out / "status" / (n.replace("/", "_") + ".json"), out / f"{n}.npz"
        st = json.loads(s.read_text(encoding="utf-8")) if s.exists() else {}
        if st.get("state") != "completed" or not f.exists() or st.get("sha256") != sha(f):
            bad.append(n)
            continue
        with np.load(f, allow_pickle=False) as a:
            if json.loads(str(a["meta"]))["code"] != z["code"]:
                bad.append(f"{n}, other code")
    if bad:
        raise SystemExit(f"STOP, not the results of the frozen plan: {bad}")
    return z


def frozen(marker):
    """The marker, after a check that the code is still the frozen one."""
    marker = Path(marker)
    if not marker.exists():
        raise SystemExit("STOP, the plan is not frozen, test persons stay closed")
    z = json.loads(marker.read_text(encoding="utf-8"))
    now = code_hashes()
    bad = sorted(k for k in set(now) | set(z["code"]) if now.get(k) != z["code"].get(k))
    if bad:
        raise SystemExit(f"STOP, code differs from the frozen one: {bad}")
    return z

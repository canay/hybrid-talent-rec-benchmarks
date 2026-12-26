# -*- coding: utf-8 -*-
"""Bookkeeping of one unit of work. Attempts, state, sign of life, and the check of a finished file before it is trusted.

OUT/status/<unit>.json       state of the last attempt (running, completed, failed, cancelled) with the SHA-256 of the result file
OUT/attempts.jsonl           one line per start and per end of an attempt, only added to
OUT/heartbeat/<unit>.jsonl   one line every two minutes while the unit runs, only added to
"""
import hashlib
import json
import os
import signal
import threading
import time
import traceback
from pathlib import Path

BEAT = 120
STALE = 900


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def flat(name):
    return name.replace("/", "_")


def state(out, name):
    p = Path(out) / "status" / (flat(name) + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"state": "pending"}


def finished(out, name, result, identity=None):
    """True when the unit is completed, its file still has the recorded hash and it was made from the same inputs, settings and code. A damaged file is put aside, never deleted.
    A sound file from other inputs stops the job, because then somebody has to decide what happens to it."""
    s = state(out, name)
    if not Path(result).exists():
        return False
    if s.get("state") == "completed" and s.get("sha256") == sha(result):
        if s.get("identity") != identity:
            raise SystemExit(f"STOP, {name} was made from other inputs, settings or code")
        return True
    os.replace(result, f"{result}.aside-{int(time.time())}")
    return False


def busy(out, name):
    """True when another process works on this unit and gave a sign of life in the last 15 minutes."""
    s, hb = state(out, name), Path(out) / "heartbeat" / (flat(name) + ".jsonl")
    return s["state"] == "running" and hb.exists() and time.time() - hb.stat().st_mtime < STALE and (s.get("pid"), s.get("host")) != (os.getpid(), host_name())


def host_name():
    return os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")


class Unit:
    """with Unit(out, name, result, planned, done) as u: ... u.phase = 'epoch 3'"""

    def __init__(self, out, name, result, planned=0, done=0, identity=None):
        self.identity = identity
        self.out, self.name, self.result, self.planned, self.done = Path(out), name, Path(result), planned, done
        self.phase, self.since, self.last, self.checkpoint = "start", now(), None, None
        self.t0, self.stop = time.time(), threading.Event()

    def _write(self, **k):
        p = self.out / "status" / (flat(self.name) + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".{os.getpid()}.part")
        tmp.write_text(json.dumps({"unit": self.name, "attempt": self.attempt, "pid": os.getpid(), "host": host_name(),
                                   "job": os.environ.get("SLURM_JOB_ID", ""), "at": now(), "seconds": round(time.time() - self.t0, 1), **k}, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def _line(self, file, **k):
        p = self.out / file
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": now(), "unit_id": self.name, "attempt_id": self.attempt, "pid": os.getpid(), **k}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def beat(self):
        self._line(f"heartbeat/{flat(self.name)}.jsonl", run_id=self.out.name, phase=self.phase, phase_started_at=self.since, unit_elapsed_seconds=round(time.time() - self.t0, 1), completed_atomic_units=self.done,
                   planned_atomic_units=self.planned, last_durable_checkpoint_at=self.checkpoint, process_cpu_seconds=round(time.process_time(), 1), last=self.last)

    def say(self, phase, last=None):
        if phase != self.phase:
            self.phase, self.since = phase, now()
        self.last = last
        print(now(), self.name, phase, "" if last is None else last, flush=True)

    def _loop(self):
        while not self.stop.wait(BEAT):
            self.beat()

    def __enter__(self):
        s = state(self.out, self.name)
        if busy(self.out, self.name):
            raise SystemExit(f"STOP, {self.name} is running elsewhere ({s.get('host')}, job {s.get('job')})")
        self.attempt = int(s.get("attempt", 0)) + 1
        self._write(state="running")
        self._line("attempts.jsonl", event="start", job=os.environ.get("SLURM_JOB_ID", ""))
        self.beat()
        self.old = {}
        for g in (signal.SIGTERM, signal.SIGINT):
            try:
                self.old[g] = signal.signal(g, self._cancel)
            except ValueError:  # not the main thread
                pass
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _cancel(self, number, frame):
        raise KeyboardInterrupt(f"signal {number}")

    def __exit__(self, kind, value, tb):
        self.stop.set()
        self.beat()
        for g, f in self.old.items():
            signal.signal(g, f)
        if kind is None:
            h = sha(self.result)
            self._write(state="completed", sha256=h, bytes=self.result.stat().st_size, identity=self.identity)
            self._line("attempts.jsonl", event="completed", sha256=h)
        else:
            st = "cancelled" if issubclass(kind, KeyboardInterrupt) else "failed"
            self._write(state=st, error="".join(traceback.format_exception(kind, value, tb))[-3000:])
            self._line("attempts.jsonl", event=st, error=repr(value)[:300])
        return False

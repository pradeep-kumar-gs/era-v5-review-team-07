"""Glue between the V5 training state and the Team 7 checkpoint library (v5/ckpt/ckpt.py, copied from the lab repo teams/07-infrastructure/ckpt, unchanged except three import paths).  [v5prod/v5/ckpt/run_state.py]

WHAT THE LIBRARY SAVES: model + optimizer tensors through DCP, RNG, and the loader state. It has one slot for the loader. V5 needs two more things to round-trip that DCP does not carry: the peak
learning rates (LRPeaks, the resume bug of arch doc section 6) and the step counter. RunState is the object put in the loader slot: its state_dict holds {"loader": ..., "lr_peaks": ...}, so both
travel in extra_rank<r>.json and in the manifest comparison, outside DCP's optimizer machinery. The two optimizers (Muon, AdamW) are passed to DCP as a LIST (get_state_dict accepts it).
SECOND FINDING OF section 6: the library restore checks verify tensors and a digest of scalars it can see in the DCP state dict, but a hyperparameter held anywhere else (a custom group key, a Muon option) is
blind to it. `scalar_gate` below compares EVERY non-tensor value of every param group (lr, betas, eps, weight decay, momentum, nesterov, ns options, name) before and after a restore.
SIGTERM: `install_sigterm` sets a flag the training loop polls; the loop saves at the next step boundary and exits with EXIT_RETRY (75) so Slurm/the queue requeues it.
"""
from __future__ import annotations

import signal
from typing import Optional

import torch


class RunState:
    """Loader + LRPeaks behind the loader interface of the Team 7 contract."""

    def __init__(self, loader, peaks, config_peaks: Optional[dict] = None):
        self.loader, self.peaks, self.config_peaks = loader, peaks, config_peaks

    def state_dict(self) -> dict:
        return {"loader": self.loader.state_dict(), "lr_peaks": self.peaks.state_dict()}

    def load_state_dict(self, st: dict) -> None:
        self.loader.load_state_dict(st["loader"])            # raises ValueError on another manifest (the library turns it into DataManifestError)
        self.peaks.load_state_dict(st["lr_peaks"], config_peaks=self.config_peaks)

    def next_batch_id(self):
        return self.loader.next_batch_id()

    def next(self):
        return self.loader.next()

    def add_skip(self, k):
        self.loader.add_skip(k)


def optimizer_list(opt) -> list:
    """The Optimizers wrapper -> the list DCP wants."""
    return [o for _, o in opt.named]


def group_scalars(opt) -> list:
    """Every non-tensor value of every param group, in order (the scalar-restore gate compares these)."""
    out = []
    for o in optimizer_list(opt):
        for pg in o.param_groups:
            out.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in pg.items() if k != "params"})
    return out


def scalar_gate(before: list, after: list) -> list:
    """Problems found comparing group_scalars() before a save and after a restore; empty = identical."""
    problems = []
    if len(before) != len(after):
        return [f"group count {len(before)} vs {len(after)}"]
    for i, (a, b) in enumerate(zip(before, after)):
        for k in sorted(set(a) | set(b)):
            if a.get(k, "<missing>") != b.get(k, "<missing>"):
                problems.append(f"group {a.get('name', i)} key {k}: saved {a.get(k, '<missing>')} restored {b.get(k, '<missing>')}")
    return problems


class SigtermFlag:
    def __init__(self):
        self.requested = False

    def _handler(self, signum, frame):
        self.requested = True


def install_sigterm(flag: Optional[SigtermFlag] = None) -> SigtermFlag:
    flag = flag or SigtermFlag()
    signal.signal(signal.SIGTERM, flag._handler)
    return flag

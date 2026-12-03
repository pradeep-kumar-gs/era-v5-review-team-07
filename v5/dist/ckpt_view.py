"""X38.4 (CRITIQUE2 item 11, the lead 30 Nov): the LOGICAL view of an EP + ZeRO-1 training state for the checkpoint library.  [v5prod/v5/dist/ckpt_view.py]
Plan: reviews/x30/X38_zero1_ep_plan_30Nov.md section 4. New file, no V4 source.

WHY: v5/ckpt/ckpt.py saves get_state_dict(model, optim) with DCP. DCP treats a plain tensor that has the same key on every rank as a REPLICATED copy and writes one
rank's version. Under EP the local expert stack has the same key on every rank but different experts, so without this view a checkpoint would silently keep the
experts of one rank only. Under ZeRO-1 the optimizer state of a tensor exists on its owner only, while the library's manifest keys and slot pre-allocation are rank 0's.
WHAT: to_logical(state) rewrites the state so that every rank holds the same logical key set, identical in layout to a non-EP, non-ZeRO checkpoint:
  * EP-local parameters and their Muon buf: DTensor.from_local(..., Shard(0)) over the ep mesh, so the logical tensor is [E, ...] and DCP writes each shard once and
    reshards on load at another ep (CPU shards are cloned first: async_save does not copy CPU DTensors).
  * ZeRO-1 state (a key held by exactly one rank: ZeroMuon buf of a 2-D matrix, ZeroMuon bufs[e] of a 3-D stack, ZeroAdamW step / exp_avg / exp_avg_sq): broadcast from
    its holder to every rank, the per-expert bufs assembled into the full [E, ...] buf. Replicated state (plain Muon / AdamW) is left as is.
from_logical(target) is the inverse after dcp.load: DTensors back to their local shard, ZeRO state cut down to what THIS rank owns (from the target's fresh optimizer).
The checkpoint therefore restores into EP + ZeRO at the same or another world, or into a plain model (gate tests/gates/test_x38_ckpt_gloo.py).
SHARDED SAVE (default, the lead 30 Nov): ZeRO state is NOT gathered; each owner saves its own keys (ckpt.py is union-aware: keys, fingerprints, digest, absent list,
slot pre-allocation), and a restore at any world loads into each rank only what that rank now owns. No rank holds the full replicated optimizer state at a save.
The "gather" mode (every rank assembles the full replicated state) is kept for comparison."""
from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.distributed as dist
from v5.dist import coll   # CRITIQUE3-infra P0.2: every tensor collective through the NCCL device guard


class LogicalView:
    def __init__(self, model: torch.nn.Module, ep=None, zero: bool = False, zero_save: str = "sharded"):
        """zero: the optimizers are ZeroMuon / ZeroAdamW (state on owners); False: plain optimizers (replicated state, EP shards only).
        zero_save "sharded" (default, the lead 30 Nov): ZeRO state stays on its owner, saved under its own keys (the library is union-aware); "gather": the full
        replicated optimizer state is assembled on every rank (the first X38.4 version; kept for comparison)."""
        self.model, self.ep, self.zero, self.zero_save = model, ep, bool(zero), zero_save
        self.last_stats = {}
        self.ep_names = {n for n, p in model.named_parameters() if getattr(p, "_ep_local", False)}
        self.mesh = None
        if self.ep is not None and self.ep_names:
            from torch.distributed.device_mesh import init_device_mesh
            dev = next(model.parameters()).device.type
            dpo = getattr(self.ep, "dp_outer", 1)
            self.mesh = init_device_mesh(dev, (dpo, self.ep.size)) if dpo > 1 else init_device_mesh(dev, (self.ep.size,))   # 2-D: (node, local), rank = node * ep + local
        self._owned = None

    def _shard(self, t):
        from torch.distributed.tensor import DTensor, Shard, Replicate
        loc = t.detach().clone() if t.device.type == "cpu" else t.detach()
        pl = [Replicate(), Shard(0)] if self.mesh.ndim == 2 else [Shard(0)]       # 2-D: replicated over nodes, sharded inside a node
        return DTensor.from_local(loc, self.mesh, pl, run_check=False)

    def to_logical(self, state: dict) -> dict:
        W, R = dist.get_world_size(), dist.get_rank()
        msd = dict(state["model"]); osd = dict(state["optim"]); st = {k: dict(v) for k, v in (osd.get("state") or {}).items()}
        for n in self.ep_names:
            if n in msd: msd[n] = self._shard(msd[n])
        if not self.zero or self.zero_save == "sharded":          # replicated or owner-held state stays as it is: the library takes per-rank key sets
            for fqn in list(st):
                if fqn in self.ep_names:
                    st[fqn] = {k: (self._shard(v) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in st[fqn].items()}
            self.last_stats = {"optim_state_tensors_here": sum(1 for f, sl in st.items() if f not in self.ep_names for k, v in sl.items()
                                                                for _ in (v.values() if isinstance(v, dict) else [v]))}
            self._owned = None; osd["state"] = st
            return {**state, "model": msd, "optim": osd}
        mine = []                                                    # (fqn, slot, e, shape, dtype) of every non-EP state tensor this rank holds
        for fqn, slots in st.items():
            if fqn in self.ep_names: continue
            for slot, v in slots.items():
                if slot == "bufs":
                    mine += [(fqn, "bufs", int(e), list(t.shape), str(t.dtype)) for e, t in v.items()]
                elif torch.is_tensor(v):
                    mine.append((fqn, slot, None, list(v.shape), str(v.dtype)))
        allk = [None] * W; dist.all_gather_object(allk, mine)
        holders: Dict[tuple, list] = {}
        meta = {}
        for r, ks in enumerate(allk):
            for fqn, slot, e, shape, dt in ks:
                holders.setdefault((fqn, slot, e), []).append(r); meta[(fqn, slot, e)] = (shape, dt)
        owned = set()
        for key in sorted(holders, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])):    # the same order on every rank
            hs = holders[key]
            if len(hs) == W: continue                                # replicated (plain optimizer): unchanged
            if len(hs) != 1: raise RuntimeError(f"X38.4: state {key} held by ranks {hs}, expected one owner or all")
            fqn, slot, e = key; shape, dt = meta[key]; src = hs[0]
            if src == R: owned.add(key)
            if slot == "bufs":
                full = st.setdefault(fqn, {}).get("buf")
                if full is None:
                    p = self._param(fqn); full = torch.zeros(p.shape, dtype=getattr(torch, dt.split(".")[-1]), device=p.device); st[fqn]["buf"] = full
                piece = st[fqn]["bufs"][e].clone() if src == R else torch.empty(shape, dtype=full.dtype, device=full.device)
                coll.broadcast(piece, src=src); full[e].copy_(piece)
            else:
                slots_ = st.setdefault(fqn, {}); t = slots_.get(slot) if src == R else None      # every rank needs the entry (non-owners receive into it)
                buf = t.detach().clone() if t is not None else torch.empty(shape, dtype=getattr(torch, dt.split(".")[-1]), device=self._param(fqn).device)
                coll.broadcast(buf, src=src); st[fqn][slot] = buf
        for fqn in list(st):
            st[fqn].pop("bufs", None)
            if fqn in self.ep_names:
                st[fqn] = {k: (self._shard(v) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in st[fqn].items()}
        self._owned = owned
        osd["state"] = st
        return {**state, "model": msd, "optim": osd}

    def from_logical(self, target: dict) -> dict:
        """After dcp.load into a to_logical() target: local tensors, ZeRO state cut to this rank's own keys (recorded by the to_logical call on that target)."""
        loc = lambda v: v.to_local() if hasattr(v, "to_local") else v
        msd = {k: loc(v) for k, v in target["model"].items()}
        if not self.zero or self.zero_save == "sharded":
            osd = dict(target["optim"])
            osd["state"] = {f: ({k: loc(v) for k, v in sl.items()} if f in self.ep_names else sl) for f, sl in (osd.get("state") or {}).items()}
            return {**target, "model": msd, "optim": osd}
        osd = dict(target["optim"]); st = {}
        zero_keys = {(f, s, e) for f, s, e in (self._owned or set())}
        for fqn, slots in (osd.get("state") or {}).items():
            if fqn in self.ep_names:
                st[fqn] = {k: loc(v) for k, v in slots.items()}; continue
            if not self._is_zero(fqn):
                st[fqn] = dict(slots); continue
            keep = {}
            for slot, v in slots.items():
                if slot == "buf" and any(f == fqn and s == "bufs" for f, s, _ in zero_keys):
                    keep["bufs"] = {e: v[e].clone() for f, s, e in sorted(zero_keys, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])) if f == fqn and s == "bufs"}
                elif (fqn, slot, None) in zero_keys:
                    keep[slot] = v
            if keep: st[fqn] = keep
        osd["state"] = st
        return {**target, "model": msd, "optim": osd}

    def _is_zero(self, fqn: str) -> bool:
        return self.zero and fqn not in self.ep_names

    def _param(self, fqn: str):
        return dict(self.model.named_parameters())[fqn]

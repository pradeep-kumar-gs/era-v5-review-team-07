"""X38.5 (CRITIQUE2 item 11, the lead 30 Nov): one call that puts a V5Model into the production parallel layout.  [v5prod/v5/dist/setup.py]
parallelize(model, opt_cfg, ep=True, zero1=True, ckpt=None, indexer_lr_mult=10.0, find_unused=False) on an initialised process group:
  1. EP (v5/dist/ep.py): every MoEFFN keeps its E/ep local experts; ep_size 0 = world (1-D), smaller = the 2-D mesh (init_ep_mesh).
  2. optimizer groups and optimizers (v5/optim/groups.py, optim.build_optimizers with zero1 -> ZeroMuon + ZeroAdamW; overlap -> (Zero)OverlapMuon, attached to DDP).
  3. DDP over the replicated parameters: the local experts and the per-rank MoE/GSA buffers are ignored (ep.ddp_ignore_names), broadcast_buffers False (red-team H1),
     find_unused_parameters as given (False in production: CRITIQUE2 M4).
  4. ckpt.view = LogicalView(model, ep, zero1) when a Checkpointer is given (X38.4; the trainer refuses an EP / ZeRO run whose checkpointer has no view).
Returns {"model": the DDP wrapper (or the model at world 1), "module": the model, "opt": Optimizers, "ep": EPContext or None}."""
from __future__ import annotations
import torch
import torch.distributed as dist


def parallelize(model, opt_cfg: dict, ep: bool = True, zero1: bool = True, ckpt=None, indexer_lr_mult: float = 10.0, find_unused: bool = False, overlap: bool = False,
                ep_size: int = 0):
    from v5.dist.ep import EPContext, apply_ep, ddp_ignore_names, moe_modules, init_ep_mesh
    from v5.optim.groups import build_groups
    from v5.optim.optim import build_optimizers
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if world > 1 else 0
    ctx = None
    if ep and world > 1 and moe_modules(model):
        ctx = init_ep_mesh(ep_size or world); apply_ep(model, ctx)        # ep_size < world: the 2-D mesh (ep per node, replicas across nodes)
    opt = build_optimizers(build_groups(model, indexer_lr_mult=indexer_lr_mult), dict(opt_cfg, zero1=bool(zero1 and world > 1), overlap=bool(overlap and world > 1)))
    wrapped = model
    if world > 1:
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ddp_ignore_names(model))
        wrapped = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False, find_unused_parameters=find_unused)
        for _, o_ in opt.named:
            if hasattr(o_, "attach"): o_.attach(wrapped)                      # OverlapMuon / ZeroOverlapMuon: the comm hook
    if ckpt is not None and (ctx is not None or (zero1 and world > 1)):
        from v5.dist.ckpt_view import LogicalView
        ckpt.view = LogicalView(model, ctx, zero=bool(zero1 and world > 1))
    return {"model": wrapped, "module": model, "opt": opt, "ep": ctx}

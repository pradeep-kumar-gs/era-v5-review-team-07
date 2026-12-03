"""Gate (the lead 30 Nov): GraphMuon ported to v5prod (optim._GraphCompute; Muon and ZeroMuon default impl "graph", eager the flag). On CPU the graph impl runs its split
path (compute = momentum lerps + NS, then the eager apply), which is exactly what the CUDA graph captures; it must equal the eager step BIT FOR BIT over 3 steps
(every parameter and every momentum buffer), on:
(1) optim.Muon: 2-D groups (two same-shape matrices + one other shape) with weight decay, a 3-D expert stack with in_out, a non-Nesterov ns_dtype fp32 group, a bf16
    parameter; (2) ZeroMuon at world 1 (all local); (3) ZeroMuon at gloo world 2 and 3 with a 3-D stack split by owner and an EP-local parameter;
(4) zero_grad: the graph impl keeps the Muon gradients as zero tensors at the same address (set_to_none=False), eager sets None; AdamW unchanged;
(5) build_optimizers: a requires_grad=False param in a Muon group raises (the lead 30 Nov guard); default impl graph, cfg muon_impl "eager" respected, ShardedMuon / OverlapMuon never graph-active;
(6) load_state_dict resets the graph state.
The CUDA-graph capture itself is gated on GPU by tests/gpu/gpu_muon_graph_v5.py. Prints MUON_GRAPH_GATES_PASS / FAIL."""
import os, sys, json, tempfile, warnings, torch, torch.distributed as dist, torch.multiprocessing as mp
warnings.filterwarnings("ignore"); sys.path.insert(0, os.path.expandvars("$V5_ROOT"))
from v5.optim.optim import Muon, build_optimizers
from v5.optim.muon_zero import ZeroMuon
from v5.optim.muon_shard import ShardedMuon
from v5.optim.muon_overlap import OverlapMuon

def make_params(seed=0):
    g = torch.Generator().manual_seed(seed)
    P = {"a1": torch.randn(16, 24, generator=g), "a2": torch.randn(16, 24, generator=g), "b": torch.randn(24, 16, generator=g),
         "e": torch.randn(4, 16, 8, generator=g), "c": torch.randn(12, 12, generator=g), "h": torch.randn(8, 20, generator=g).bfloat16()}
    return {k: torch.nn.Parameter(v.clone()) for k, v in P.items()}

def groups(P):
    return [dict(params=[P["a1"], P["a2"], P["b"]], lr=0.02, weight_decay=0.1),
            dict(params=[P["e"]], lr=0.01, in_out=True),
            dict(params=[P["c"]], lr=0.03, nesterov=False, ns_dtype="fp32"),
            dict(params=[P["h"]], lr=0.02)]

def grads_for(P, step, seed=11):
    g = torch.Generator().manual_seed(seed * 1000 + step)
    return {k: torch.randn(p.shape, generator=g).to(p.dtype) for k, p in P.items()}

def set_grads(P, G):
    for k, p in P.items():
        if p.grad is None: p.grad = G[k].clone()
        else: p.grad.copy_(G[k])                         # in place: the graph impl's fixed gradient address

def state_tensors(opt, P):
    out = {}
    for k, p in P.items():
        st = opt.state.get(p, {})
        if "buf" in st: out[k + ".buf"] = st["buf"].clone()
        for e, b in st.get("bufs", {}).items(): out[f"{k}.bufs{e}"] = b.clone()
    return out

def run(cls, impl, steps=3, mark_ep=None):
    P = make_params(); opt = cls(groups(P), lr=0.02, impl=impl)
    if mark_ep: P[mark_ep]._ep_local = True
    snaps = []; zero_kept = []
    for s in range(steps):
        set_grads(P, grads_for(P, s)); ptr = {k: p.grad.data_ptr() for k, p in P.items()}
        opt.step(); snaps.append(({k: p.detach().clone() for k, p in P.items()}, state_tensors(opt, P)))
        opt.zero_grad()
        zero_kept.append(all(p.grad is not None and p.grad.data_ptr() == ptr[k] and not bool(p.grad.any()) for k, p in P.items()) if impl == "graph"
                         else all(p.grad is None for p in P.values()))
    return snaps, all(zero_kept), opt

def same(A, B):
    return all(torch.equal(a[0][k], b[0][k]) for a, b in zip(A, B) for k in a[0]) and all(set(a[1]) == set(b[1]) and all(torch.equal(a[1][k], b[1][k]) for k in a[1]) for a, b in zip(A, B))

def worker(rank, world, out, port):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world); torch.set_num_threads(1)
    E, ze, _ = run(ZeroMuon, "eager", mark_ep="c"); Gr, zg, _ = run(ZeroMuon, "graph", mark_ep="c")
    torch.save({"same": same(E, Gr), "zero_ok": ze and zg, "n_state": len(Gr[-1][1])}, f"{out}.{rank}")
    dist.destroy_process_group()

if __name__ == "__main__":
    torch.set_num_threads(1); res = {}
    E, ze, _ = run(Muon, "eager"); Gr, zg, og = run(Muon, "graph")
    res["muon_split_bit_exact_3steps"] = same(E, Gr); res["muon_zero_grad_semantics"] = ze and zg
    res["muon_graph_active_on_cpu_split_path"] = og._gc_active() and "not on CUDA" in og._gc_said
    E, ze, _ = run(ZeroMuon, "eager"); Gr, zg, oz = run(ZeroMuon, "graph")
    res["zeromuon_world1_bit_exact_3steps"] = same(E, Gr) and oz._gc_active()
    for i, world in enumerate((2, 3)):
        out = tempfile.mktemp(); mp.spawn(worker, args=(world, out, 29911 + i), nprocs=world, join=True)
        R = [torch.load(f"{out}.{r}") for r in range(world)]
        for r in range(world): os.unlink(f"{out}.{r}")
        res[f"zeromuon_world{world}_bit_exact_3steps_every_rank"] = all(x["same"] and x["zero_ok"] for x in R)
        res[f"zeromuon_world{world}_owner_state_tensors_per_rank"] = [x["n_state"] for x in R]
    P = make_params(); lin = torch.nn.Linear(3, 3)
    from v5.optim.groups import Group
    o1 = build_optimizers({"m": Group("m", "muon", params=[("a1", P["a1"])]), "x": Group("x", "adamw", params=[("w", lin.weight)])}, dict(muon_lr=0.02, adamw_lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, muon_wd=0.0)) if hasattr(Group, "__dataclass_fields__") else None
    if o1 is not None:
        o2 = build_optimizers({"m": Group("m", "muon", params=[("a1", P["a1"])])}, dict(muon_lr=0.02, adamw_lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, muon_wd=0.0, muon_impl="eager"))
        mu1 = dict(o1.named)["muon"]; mu2 = dict(o2.named)["muon"]
        P["a1"].grad = torch.ones_like(P["a1"]); lin.weight.grad = torch.ones_like(lin.weight); o1.zero_grad()
        res["build_default_graph_eager_flag"] = mu1.muon_impl == "graph" and mu1._gc_active() and mu2.muon_impl == "eager" and not mu2._gc_active()
        res["adamw_zero_grad_unchanged"] = lin.weight.grad is None and P["a1"].grad is not None
    else:
        res["build_default_graph_eager_flag"] = "Group signature not as expected"; res["adamw_zero_grad_unchanged"] = False
    Pf = make_params(); Pf["b"].requires_grad_(False)
    try:
        build_optimizers({"m": Group("m", "muon", params=[("a1", Pf["a1"]), ("b", Pf["b"])])}, dict(muon_lr=0.02, adamw_lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, muon_wd=0.0)); res["frozen_param_in_muon_group_raises"] = False
    except ValueError as ex:
        res["frozen_param_in_muon_group_raises"] = "requires_grad=False" in str(ex)
    P = make_params()
    res["sharded_overlap_never_graph"] = not ShardedMuon(groups(P), lr=0.02)._gc_active() and not OverlapMuon(groups(make_params()), lr=0.02)._gc_active()
    _, _, og = run(Muon, "graph"); og._gc_n = 7; og.load_state_dict(og.state_dict()); res["load_state_dict_resets_graph"] = og._gc_n == 0 and og._gc_graph is None
    print(json.dumps(res, indent=1))
    ok = all(v is True for k, v in res.items() if not k.endswith("per_rank"))
    print("MUON_GRAPH_GATES_PASS" if ok else "MUON_GRAPH_GATES_FAIL")

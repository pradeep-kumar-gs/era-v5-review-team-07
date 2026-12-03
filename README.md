# ERA V5 code review: Team 7

This repository holds the part of the V5 training code that matches your lab work. It is one of 12 repositories. The rest of the stack comes at the 5 December briefing.

## How to send a review
1. Fork this repository.
2. Change files only in this repository.
3. Open a pull request against main. Start the title with Team 7.
4. In the description: what you found, the test or measurement that shows it, and the fix.

Do not copy private data, keys or personal details into a pull request.

---

# team07-infrastructure: what to review

This folder holds the part of the V5 training code that matches your lab work. Nothing else of the stack is here on purpose.

## Files

- `v5/ckpt/ckpt.py` (1255 lines)
- `v5/ckpt/store.py` (340 lines)
- `v5/ckpt/run_state.py` (79 lines)
- `v5/ckpt/candidates.py` (26 lines)
- `v5/ckpt/TEAM7_README.md` (139 lines)
- `v5/dist/coll.py` (76 lines)
- `v5/dist/ckpt_view.py` (128 lines)
- `v5/dist/setup.py` (35 lines)

Tests that need only these files: 2:
- `tests/gates/test_run_state.py`
- `tests/gates/test_muon_graph.py`

Helper files that are not part of your review: they are in this folder only so that the test(s) above can run: `v5/optim/groups.py`, `v5/optim/muon_overlap.py`, `v5/optim/muon_shard.py`, `v5/optim/muon_zero.py`, `v5/optim/ns_fast.py`, `v5/optim/optim.py`, `v5/__init__.py`, `v5/ckpt/__init__.py`, `v5/dist/__init__.py`, `v5/optim/__init__.py`.

Run on our side, inside this folder, CPU only (counts only): 2 test file(s): 2 passed, 0 failed, 0 skipped, 0 timed out.
- `tests/gates/test_run_state.py`: pass (3 passed)
- `tests/gates/test_muon_graph.py`: pass (MUON_GRAPH_GATES_PASS)

## What we ask you to review: the checkpoint library as we use it: atomic save, resume exactness, SIGTERM path, reshard, store backends, the collective guard.

## The four review items, in this order

1. Correctness: read each file against its own docstring and its tests; say where the code does something the text does not say.
2. Tests: run them; add the edge case that is missing (empty input, length one, the largest id, a second process).
3. Speed: one profile at your own scale; say what dominates.
4. Dtype audit: which tensors are fp32, bf16, fp64; where a cast changes a result.

## What we do NOT ask or tell: the training loop and the optimizer internals.

## How to run the tests

Paths that begin with a dollar sign inside the files (`$V5_LAB`, `$V5_BENCH`, `$V5_ROOT`, `$V5_PORTAL`, `$V5_SUPERTOK`, `$V5_EXPERIMENTS`, `$V5_NOTES`, `$HOME`) are PLACEHOLDERS for places on our own machines. Export the variable to your own location, or edit the line; code that reads an environment variable first (for example `V5_TOKENIZER`, `V5_CORPUS_V1`) needs no edit.
Put this folder on the Python path and run a test from inside it:

    cd team07-infrastructure
    PYTHONPATH=. python -m pytest -q tests/gates/<test file>   # or: PYTHONPATH=. python tests/gates/<test file>

Most tests need torch (CPU is enough). GPU scripts under `tests/gpu/` need a CUDA GPU and triton 3.8. A test that imports a module outside this folder cannot run here; those are not included.
If a file ran on our side but not on yours because of a placeholder path, tell us which line; do not guess a value.

MANIFEST.json lists every file with its sha256, its line count, and whether the text was rewritten (machine names and home paths are replaced by placeholders before release).

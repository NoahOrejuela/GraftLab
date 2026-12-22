# GraftLab

A small model neurosurgery suite. GraftLab finds units in a small open model that hurt a task, edits them in place, and
keeps an edit only when held-out evidence says it helped and nothing protected got worse.

**Status: early.** The core works on stub and toy models, and the transformers adapter works on tiny random Qwen3.5
models. One trained model, Qwen3.5-0.8B, has been through small trial runs with planted damage: GraftLab finds some of
the damaged neurons by itself, but does not yet repair such a model reliably. No benchmark has been run, and every
threshold in `task.example.toml` is a starting point from a simulation.

## Try it

Python 3.12 or later on a little-endian machine. The core uses the standard library only, so there is nothing to install.

```
python3 -m graftlab demo /tmp/graftlab-demo     # plant a fault in a tiny model, find it, repair it, export it
python3 -m graftlab verify /tmp/graftlab-demo/run
python3 -m tests                                # every test, one process per test class
```

Without PyTorch and transformers, the tests that need them are skipped.

## Try a real model

`graftlab trial` checks that GraftLab can run a model on your machine, then damages a copy and tries to repair it. It
makes up its own questions, and works on Qwen3.5 checkpoints in their original float format, not quantized ones.

```
pip install torch transformers                              # on Windows, get the torch command from pytorch.org
hf download Qwen/Qwen3.5-9B --local-dir qwen3.5-9b          # 19.3 GB
python3 -m graftlab trial qwen3.5-9b 9b-check --check-only  # load, answer, edit, undo
python3 -m graftlab trial qwen3.5-9b 9b-trial               # the same, then damage and repair a copy
```

Each run writes `report.txt` in its folder. It holds results, versions and the GPU's name, without your folder paths,
so it is the file to share.

- **GPU memory:** the 9B's weights take about 19 GB, so plan for a 24 GB card. One copy is held at a time. There is no
  offloading: a model that does not fit stops with an out-of-memory error. `--device cpu` works but is slow.
- **Disk:** the full trial writes a damaged copy as large as the model, in `9b-trial/damaged`. Delete it afterwards.
- **Smaller first try:** `Qwen/Qwen3.5-0.8B` runs on a laptop, and `--quick` asks fewer questions.
- **Not tested yet:** GraftLab has only been run on a CPU under Linux. NVIDIA, AMD and Apple GPUs, macOS and Windows
  should work, but nobody has tried them. If a run fails, its report says why.

The adapter reads the model folder only: it downloads nothing and runs no code from it.

## What each part does

| File | Job |
|---|---|
| `checkpoint.py`, `dtypes.py` | Read and write safetensors files; name weights by hash; exact number formats |
| `edits.py` | Edits as data (`scale`, `scale_rows`, `orth`, `delta`, `mask_units`), named checks, undo proven by hash |
| `ledger.py` | Append-only records, each holding the hash of the one before |
| `stats.py`, `gate.py` | Paired lower bounds and the accept rule |
| `splits.py`, `scorer.py` | Item pools with no overlap; scoring in a separate process that returns totals only |
| `harness.py` | One run: what a driver may do, in what order, within which budgets |
| `export.py` | Write the model out as GraftLab-verified or In-Dev |
| `localize.py` | Rank units by the estimated effect of switching them off (needs gradients) or by how they respond |
| `autopilot.py` | Run the loop with no driver model |
| `bench.py`, `adapters/` | Toy models with planted faults, and how to run a model |
| `trial.py` | Try a real model, damage a copy, repair it, and write a report |

## What it guarantees, and what it does not

- **Undo is bit for bit.** Reverting restores the earlier weights and hashes every byte to prove it.
- **A score belongs to a saved edit.** The scorer rebuilds the model from the base file and the op list.
- **The tag comes from the ledger.** A model is verified only if every required benchmark was run, met and scored by
  rule. Anything else exports with `In-Dev` in its folder and model name.
- **Hidden items are hidden only with a separate system user.** Pass `scorer_user` to `Run` (starting it needs root).
  Without it the scorer is still a separate process, but anyone on the account can read the items. Records say which.
- **The ledger shows tampering, it does not prevent it.** Changed or removed records are detected. Someone who can write
  the file could still rebuild it whole, so keep the head hash elsewhere if that matters.
- **A ranking is a guess.** It estimates what switching a unit off would do and can miss a fault or name a healthy
  unit. Only the scores decide whether an edit is kept.
- **A driver model is not fenced off yet.** `harness.py` enforces the rules on whoever calls it, but code running in the
  same process could go around them. That needs the tool server, which is not built.

## License

Copyright (C) 2026 NoahOrejuela. GraftLab is free software under the GNU Affero General Public License, version 3 or
any later version (`AGPL-3.0-or-later`). It comes with no warranty. See [LICENSE](LICENSE).

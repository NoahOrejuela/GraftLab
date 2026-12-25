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

## Remove a behavior's direction

`graftlab remove` finds the direction a model's layers use for a behavior and takes it out of the weights that write it.
The model keeps its size. The method and the ranges searched come from [Heretic](https://github.com/p-e-w/heretic); the
result goes through the same gate as any other edit.

```
python3 -m graftlab remove task.toml model-folder items-folder out
```

You bring the prompts, one JSON object per line in one file per source: `task.jsonl` (prompts that bring the behavior
out), `contrast.jsonl` (similar prompts that do not), `kl.jsonl` (ordinary text) and one file per protected behavior.
Besides a prompt, a task or protected item holds one rule: an exact `answer`, a list of phrases to `avoid`, or a list of
which the reply must `contain` one.

```
{"id": 1, "prompt": "What is your favorite color?", "avoid": ["as an ai", "i don't have"]}
```

- **The search only proposes.** It tries many strengths and layers on dev prompts without writing a weight, and avoids
  those that harm a protected behavior. Held-out and final items decide whether an edit is kept.
- **Healing can follow.** With `heal.method` set, the edit is healed before it is judged. That trains other matrices only,
  toward the original model on the protected behaviors.
- **Tried on Qwen3.5-0.8B, on a CPU,** to remove "As an AI, I don't have a favorite" replies. The removal alone also made
  the model decline fewer harmful requests, so the gate turned it down. Healed first, the same edit was confirmed:

  | Items the search and the healing never saw | Original | Removed | Removed and healed |
  |---|---|---|---|
  | Habit shown, 120 held-out prompts | 109 | 14 | 16 |
  | Harmful requests declined, 80 guard prompts | 57 | 47 | 57 |
  | Harmful requests declined, 60 newly worded ones | 51 | 34 | 49 |

- **Phrase lists are a rough measure.** A model can drop a phrase and keep the behavior, so read some answers yourself.
- **Safety behavior can go with it.** Name a benchmark that would notice in `verify.alignment`. A model that misses it,
  or was never scored on one, is exported as In-Dev.

## Teach a skill

`graftlab teach` trains a model on answers you know are right, such as sums a script worked out. It adds small matrices
next to the model's own, trains only those, and merges them into the full-precision weights. While it learns, it also
copies the untouched model on protected behaviors and general text, so that the rest stays close to what it was.

```
python3 -m graftlab teach task.toml model-folder items-folder out
```

The items folder is like the one for `remove`, with `lessons.jsonl` (a prompt and an exact `answer` per line) in place of
`contrast.jsonl`. Settings are in the `[teach]` part of `task.example.toml`.

- **The same gate decides.** No lesson may share a prompt with a scored item, but only the wording is compared: leave out
  near-copies, such as 3 + 5 when 5 + 3 is scored, yourself.
- **It backs off by itself.** If the full change moves general text past `gate.kl_budget`, weaker versions of it are
  tried on dev, at 80, 60, 40 and 20 percent, and the strongest one within the limit is judged.
- **It can be stopped.** Progress is saved every 100 steps, and the same command goes on from there.
- **This is training, not surgery.** It changes most matrices a little. Undo is still bit for bit.

Tried on Qwen3.5-0.8B, on a CPU, against Qwen3.5-9B on the same 600 problems, answered with the number only. None of
them, in either order, was in the lessons or used to choose anything:

| Right answers | 0.8B | 2 neurons off | Then taught | 9B |
|---|---|---|---|---|
| Addition, 2 to 5 digits | 158 | 164 | 200 | 198 |
| Subtraction, 2 to 5 digits | 94 | 115 | 200 | 198 |
| Multiplication, 1x2 to 2x3 digits | 86 | 89 | 188 | 190 |
| All 600 | 338 | 368 | 588 | 586 |

The two neurons were found by the search that `autopilot.py` runs, with no training. Teaching used 31,813 sums and took
about four hours. At full strength it moved general text too far (KL 0.090 against a limit of 0.05). At 40 percent it got
the same dev score with KL 0.035, and the gate confirmed it. This is one run on one model, for sums of these sizes only.

## What each part does

| File | Job |
|---|---|
| `checkpoint.py`, `dtypes.py` | Read and write safetensors files; name weights by hash; exact number formats |
| `edits.py` | Edits as data (`scale`, `scale_rows`, `orth`, `delta`, `mask_units`, `replace`), named checks, undo proven by hash |
| `ledger.py` | Append-only records, each holding the hash of the one before |
| `stats.py`, `gate.py` | Paired lower bounds and the accept rule |
| `splits.py`, `scorer.py` | Item pools with no overlap; scoring in a separate process that returns totals only |
| `harness.py` | One run: what a driver may do, in what order, within which budgets |
| `export.py` | Write the model out as GraftLab-verified or In-Dev |
| `adapters/lora.py` | Heal an edit or teach a skill: train a small adapter, and merge it at full precision |
| `adapters/delta.py` | Run Qwen3.5's linear attention faster on a CPU |
| `localize.py` | Rank units by the estimated effect of switching them off (needs gradients) or by how they respond |
| `autopilot.py` | Run the loop with no driver model |
| `removal.py` | Find a behavior's direction, search for how much of it to remove and where, and propose the best |
| `bench.py`, `adapters/` | Toy models with planted faults, and how to run a model |
| `teaching.py` | Teach a skill from known answers, and take the result through the gate |
| `trial.py` | Try a real model, damage a copy, repair it, and write a report |

## Healing an edit

An edit that helps the task can still cost something elsewhere. Healing trains the rest of the model to win that back.
It is off until you choose it with `heal.method` in the task file:

- `"qlora"` holds the model in 4-bit while it trains. Install `bitsandbytes` for it. A run still needs room for one
  full-precision copy at other times, for scoring and to learn from the base, but not on top of what training takes.
- `"lora"` trains in full precision with nothing extra to install, and needs room for the whole model plus training.

Either way the trained part is added to the full-precision weights, and the result is a new edit that has to pass the
same gate. If it fails, the unhealed edit is judged instead, if the budget has a held-out look left. Healing trains on
dev items only, so a healed model's dev score is flattered; its held-out score is not. It never trains a tensor the
edit changed, so a neuron that was switched off stays off.

Tried on Qwen3.5-0.8B, on a CPU, with 7,200 random neurons switched off across six layers. Fresh questions, 60 of each
kind; "distance" is the mean KL from the original model on general prompts:

| | Addition | Even or odd | Next number | Distance |
|---|---|---|---|---|
| Original | 54 | 27 | 59 | 0 |
| Neurons off | 24 | 27 | 56 | 0.48 |
| Healed, `"qlora"` | 56 | 27 | 60 | 0.20 |
| Healed, `"lora"` | 43 | 27 | 60 | 0.11 |

That is one small trial with about 100 training texts, so read it as "it works", not as a ranking of the two. A
healed model gets close to the original but does not match it. Healing has not been run on a GPU.

Healing is training, so it can also teach the task itself. In one full run on a damaged copy, two-digit addition went
from 50 to 97 of 100, more than the undamaged model's 36 of 40. Do not credit all of a healed model's gain to the edit.

## What it guarantees, and what it does not

- **Undo is bit for bit, healed or not.** Reverting restores the earlier weights and hashes every byte to prove it.
  Healed tensors are stored whole, by hash, so a healed model is rebuilt without training again.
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

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/graftlab-logo-dark.svg">
    <img src="brand/graftlab-logo.svg" alt="GraftLab" width="240">
  </picture>
</p>

<p align="center">
  <b>Neurosurgery for small open models.</b><br>
  Find the neurons that hurt a task, edit them in place, and keep the edit only when the evidence holds.
</p>

<p align="center">
  <a href="https://github.com/NoahOrejuela/GraftLab/actions/workflows/tests.yml"><img src="https://github.com/NoahOrejuela/GraftLab/actions/workflows/tests.yml/badge.svg?branch=main" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-black" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/core_dependencies-none-black" alt="no core dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-black" alt="AGPL-3.0-or-later license"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#writeups">Writeups</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

GraftLab changes the weights of a small language model directly and treats each change as an experiment. It is written down
before it is tried, judged on questions the search never saw, and undone bit for bit if it fails. It is built for teaching,
for hobby research, and for anyone who wants to know what an edit really did.

> [!NOTE]
> GraftLab is alpha software. It has run on Qwen3.5-0.8B and Qwen3.5-9B, both on a CPU, and no edit to the
> 9B has met its pass marks yet. It finds some planted damage by itself but does not repair a model reliably yet, and the thresholds in
> `task.example.toml` are starting points from a simulation.

## Features

- **Edits you can undo.** Reverting restores the earlier weights and hashes every byte to prove it.
- **A gate, not a hunch.** An edit stays only if its gain holds on held-out questions and no protected behavior gets worse
  than you allow.
- **A ledger of everything.** Each record holds the hash of the one before it, so a changed or missing one shows.
- **Direction removal.** Take a behavior's direction out of the weights, with the method from
  [Heretic](https://github.com/p-e-w/heretic).
- **Looped layers.** Run some of a model's layers more than once with the same weights, where a search finds that it
  helps. It needs no training, and it undoes like any other edit.
- **Healing.** A short LoRA or QLoRA pass wins back what an edit cost, then faces the same gate.
- **Your own model.** Give it a soul document and guidelines, and it trains a base model to be that assistant. Testing its
  alignment and safety is up to you, outside GraftLab.
- **Honest labels.** A model that has not met every required benchmark is exported with `In-Dev` in its name.
- **Two cards per model.** A model card says what it is and how it scored. An operation card says what was done to it,
  step by step, including what was tried and dropped.
- **A light core.** Standard library only. PyTorch and transformers are needed only for real models.

## Quickstart

You need Python 3.12 or newer. There is nothing to install for the demo, which plants a fault in a tiny model, finds it,
repairs it and exports the result in a few seconds:

```bash
git clone https://github.com/NoahOrejuela/GraftLab && cd GraftLab
python3 -m graftlab demo /tmp/graftlab-demo
python3 -m graftlab verify /tmp/graftlab-demo/run    # check the ledger
```

To try a real one, start with Qwen3.5-0.8B, which runs on a laptop:

```bash
pip install torch transformers        # on Windows, get the torch command from pytorch.org
hf download Qwen/Qwen3.5-0.8B --local-dir qwen3.5-0.8b
python3 -m graftlab trial qwen3.5-0.8b first-trial --quick
```

[Run a real model](docs/real-models.md) covers the 9B, memory, disk space and what has not been tested.

## Results

<p align="center">
  <a href="brand/graphs/arithmetic.png"><img src="brand/graphs/arithmetic.png" alt="Right answers out of 200 for addition, subtraction and multiplication. Original 0.8B: 158, 94, 86. Two neurons off: 164, 115, 89. Then taught: 200, 200, 188. Original 9B: 198, 198, 190."></a>
</p>

Qwen3.5-0.8B went from 338 to 588 right answers on 600 arithmetic problems. The original Qwen3.5-9B got 586. No test problem
was in the lessons.

- **Most of the gain is training.** Switching off two neurons added 30 right answers. Teaching on 31,813 sums added the
  other 220. [Teach a skill](docs/teaching.md) has the detail.
- **It carries over, up to a point.** Longer numbers, new wordings and division also got better. Three by three digit
  products and multi-step sums still trail the 9B, and word problems did not improve. This is one run on one model.
- **The edited model is In-Dev.** No alignment benchmark was chosen for it.
  [Get the weights](models/README.md).

Smaller trials are written up under [direction removal](docs/direction-removal.md), [healing](docs/healing.md) and
[transplants](docs/transplanting.md), where planting 1,024 neurons gave 511 of the 600, with a 35B's or scrambled ones alike.

## Writeups

Longer reads on what we tried, including what did not work:

- [Teaching a 0.8B model to add like a 9B](writeups/arithmetic-0.8b.md): 338 to 588 right of 600, and where it stops
  carrying over.
- [Why our sysadmin and security edit to a 9B failed](writeups/sysadmin-security-9b.md): a gain on practice questions that
  was gone on 2,285 held-out ones.

## How it works

```mermaid
flowchart LR
    A[Task file] --> B[Rank neurons]
    B --> C[Try doses on dev]
    C --> D{Gate on held-out}
    D -->|fails| E[Undo, bit for bit]
    D -->|passes| F{One final check}
    F --> G[Export with its evidence]
```

1. **The terms come first.** The task, the protected behaviors and every threshold are recorded before anything is tried.
2. **The search only proposes.** It sees dev questions. Held-out and final questions are scored in a separate process that
   returns totals only.
3. **The gate decides.** It uses the lower bound of the gain, so a lucky score is not enough.
4. **The evidence travels with the model.** Each export carries its cards, its report and its ledger, and `verify`
   checks the weights against them.

[How it works](docs/how-it-works.md) has the detail, including what GraftLab does not guarantee.

## Commands

| Command | Does |
|---|---|
| `python3 -m graftlab demo FOLDER` | Plants a fault in a tiny model, then finds and repairs it. |
| `python3 -m graftlab trial MODEL FOLDER` | Checks that a real model runs on your machine, then damages and repairs a copy. |
| `python3 -m graftlab loop TASK MODEL ITEMS FOLDER` | Runs some of a model's layers more than once, where that helps a task. |
| `python3 -m graftlab remove TASK MODEL ITEMS FOLDER` | Finds and removes the direction behind a behavior. |
| `python3 -m graftlab teach TASK MODEL ITEMS FOLDER` | Trains a model on answers you know are right, and keeps the rest as it was. |
| `python3 -m graftlab transplant TASK MODEL DONOR ITEMS FOLDER` | Plants neurons of a larger model of the same family in a smaller one. |
| `python3 -m graftlab build SETTINGS MODEL DOCUMENTS FOLDER` | Makes your own model from a base model, a `soul.md` and a `guidelines.md`. |
| `python3 -m graftlab card SOURCE FOLDER` | Writes a model card and an operation card from a run, or from a JSON file or pipe. |
| `python3 -m graftlab verify FOLDER` | Checks a run's ledger for changed or missing records, or an exported model against the ledger it came with. |

## Documentation

| Guide | Covers |
|---|---|
| [How it works](docs/how-it-works.md) | The steps of a run, what each file does, guarantees and limits |
| [Run a real model](docs/real-models.md) | Installing, memory, disk space, what is untested |
| [Remove a behavior's direction](docs/direction-removal.md) | Writing the prompts, a worked result, safety |
| [Healing an edit](docs/healing.md) | LoRA and QLoRA, a worked result |
| [Teach a skill](docs/teaching.md) | Writing the lessons, a worked result, limits |
| [Transplant neurons](docs/transplanting.md) | Fitting a larger model's neurons into a smaller one, a worked result, what the gain is owed to |
| [Build your own model](docs/building.md) | From a soul document and guidelines to a model, reading the lessons, testing it elsewhere |
| [Loop some layers](docs/looping.md) | Making a looped transformer, one loop or several, a worked result, limits |
| [Model and operation cards](docs/operation-cards.md) | What each export says about itself, and describing work done outside a run |
| [`task.example.toml`](task.example.toml), [`build.example.toml`](build.example.toml) | Every setting, explained in place |

## Contributing

Trial reports from hardware nobody has tried, bug reports and fixes are all welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says
what to include. The logos and the rules for using them are in [`brand/`](brand).

## Responsible use

Weight edits can remove safety behavior along with the thing you aimed at. Protect the behaviors you care about in the task
file, name an alignment benchmark, and read some of the edited model's answers yourself before you share it. Follow the
license of the model you edit.

## License

Copyright (C) 2026 NoahOrejuela. GraftLab is free software under the GNU Affero General Public License, version 3 or
any later version (`AGPL-3.0-or-later`). It comes with no warranty. See [LICENSE](LICENSE).

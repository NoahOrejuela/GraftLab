# How it works

GraftLab treats a change to a model's weights like an experiment: it is written down first, tried on one set of items, and
judged on another.

1. **Set the terms.** A task file names the model, the behavior to improve, the behaviors that must not get worse, and
   every threshold. It becomes the first record in the run's ledger and is not changed afterwards.
   [`task.example.toml`](../task.example.toml) explains each setting.
2. **Rank.** GraftLab estimates which neurons hurt the task, and leaves out those the protected behaviors need.
3. **Try doses on dev.** It switches off a few of them, then more, and compares each dose with the base model.
4. **Heal, if asked.** A short training pass on other tensors can win back what the edit cost. See [Healing](healing.md).
5. **Face the gate.** The best edit is scored on held-out items. It is kept only if the lower bound of its gain, the
   protected behaviors, the drift on general text and the share of broken answers are all within their limits.
6. **Confirm once.** An edit that passes is scored on final items, which are read a single time.
7. **Export.** The model is written out with its [cards](operation-cards.md), report and ledger, tagged
   GraftLab-verified or In-Dev.

`python3 -m graftlab demo` runs all of this on a tiny model with no driver, apart from healing. The rules are the same when
a person or another model decides what to try: `harness.py` is the only way in.

## How the parts fit together

Each layer uses only the ones below it:

1. **Command line** (`__main__.py`) picks a procedure and exports what it leaves.
2. **Procedures** (`autopilot.py`, `removal.py`, `looping.py`, `teaching.py`) are ways to search for an edit. They share
   their steps in `procedure.py`. A new way to search is a new procedure, and the gate does not change for it.
3. **The run** (`harness.py`) holds the rules, the budgets and the order of steps. It makes every record a verdict rests
   on; a procedure can only add notes on how it searched.
4. **The parts** (`edits.py`, `gate.py`, `stats.py`, `ledger.py`, `splits.py`, `scorer.py`, `checkpoint.py`) know nothing
   of runs. The scorer works in a process of its own.
5. **Building** (`building.py`) stands beside the run, not on top of it. It makes a model from documents with no task and
   no gate, so what it makes is always In-Dev. See [Build your own model](building.md).
6. **Adapters** (`adapters/`) run a model. `answers` and `logprobs` are enough to score one; the rest is for searching.

## What each file does

| File | Job |
|---|---|
| `checkpoint.py`, `dtypes.py` | Read and write safetensors files; name weights by hash; exact number formats |
| `edits.py` | Edits as data (`scale`, `scale_rows`, `orth`, `delta`, `mask_units`, `replace`), named checks, undo proven by hash |
| `ledger.py` | Append-only records, each holding the hash of the one before |
| `stats.py`, `gate.py` | Paired lower bounds and the accept rule |
| `splits.py`, `scorer.py` | Item pools with no overlap; scoring in a separate process that returns totals only |
| `harness.py` | One run: what a driver may do, in what order, within which budgets |
| `export.py` | Write the model out as GraftLab-verified or In-Dev, and check an exported model |
| `cards.py`, `operation.schema.json` | Say what was done, as one JSON file, and write the model card and operation card from it |
| `adapters/lora.py` | Heal an edit or teach a skill: train a small adapter, and merge it at full precision |
| `adapters/delta.py` | Run Qwen3.5's linear attention faster on a CPU |
| `localize.py` | Rank units by the estimated effect of switching them off (needs gradients) or by how they respond |
| `procedure.py` | The steps the procedures share: begin, try an edit, heal it, take it through the gate |
| `autopilot.py` | Run the loop with no driver model |
| `removal.py` | Find a behavior's direction, search for how much of it to remove and where, and propose the best |
| `looping.py` | Repeat layers without changing an answer, search for the loop that helps, and open it as an edit |
| `bench.py`, `adapters/` | Toy models with planted faults, and how to run a model |
| `teaching.py` | Teach a skill from known answers, and take the result through the gate |
| `building.py`, `adapters/imprint.py` | Make a model from a soul document and guidelines: write lessons, train on them, write it out |
| `trial.py` | Try a real model, damage a copy, repair it, and write a report |

## Guarantees and limits

- **A stopped run goes on where it was.** A step that makes an edit is recorded together with the edit, or not at all, and
  final items are scored once even if the run stops before the verdict. If the base model was moved, give its new place:
  `Run(folder, base_path=...)`.
- **An export can be checked by whoever receives it.** `graftlab verify MODEL_FOLDER` compares the weights, the name, the
  status and the scores with the ledger that came with them. It does not check the text of the cards or the tokenizer, and
  cannot tell who wrote that ledger.
- **An export does not say where your files are.** The run keeps the base model's path in `base.json`, outside the
  ledger. Runs started before this change have it in their first record, and so in their exports.

- **Undo is bit for bit, healed or not.** Reverting restores the earlier weights and hashes every byte to prove it.
  Healed tensors are stored whole, by hash, so a healed model is rebuilt without training again.
- **A score belongs to a saved edit.** The scorer rebuilds the model from the base file and the op list.
- **The tag comes from the ledger.** A model is verified only if every required benchmark was run, met and scored by
  rule, and the task reached `task.target` on the final items. Anything else exports with `In-Dev` in its folder and model name.
- **Hidden items are hidden only with a separate system user.** Pass `scorer_user` to `Run` (starting it needs root).
  Without it the scorer is still a separate process, but anyone on the account can read the items. Records say which.
  Such a scorer does not see packages from `pip install --user`, so install PyTorch for the whole environment.
- **The ledger shows tampering, it does not prevent it.** Changed or removed records are detected. Someone who can write
  the file could still rebuild it whole, so keep the head hash elsewhere if that matters.
- **Your own task has no command for the neuron search yet.** `demo` and `trial` make up their tasks. To rank and switch off
  neurons for a task of yours, call `run_autopilot` from Python.
- **A ranking is a guess.** It estimates what switching a unit off would do and can miss a fault or name a healthy
  unit. Only the scores decide whether an edit is kept.
- **A driver model is not fenced off yet.** `harness.py` enforces the rules on whoever calls it, but code running in the
  same process could go around them. That needs the tool server, which is not built.

# Model and operation cards

Every exported model, In-Dev or verified, comes with three files that say what it is:

| File | Says |
|---|---|
| `README.md` | The model card: its status, why it is not verified, how it scored, what was not tested |
| `OPERATION_CARD.md` | The operation card: what changed in the weights, and every step in order with its ledger records |
| `graftlab-operation.json` | The same operation as data, with the settings of each step. Both cards are written from it. |

Steps that led nowhere stay in, marked "not used". If the base model came with an operation file of its own, and its hash
matches the weights the run started from, that operation is listed too.

## Check a model you were given

```
python3 -m graftlab verify MODEL_FOLDER
```

This hashes the weights again and compares them, the name, the status and the scores with the ledger in the folder. It
works after the weights were split into other files, but not after quantizing. It does not check the text of the two
cards, `config.json` or the tokenizer, and it cannot tell who made the model. If it says that a file is a Git LFS
placeholder, the weights were never downloaded.

## For a run you already have

```
python3 -m graftlab card RUN MODEL_FOLDER
```

This reads the ledger alone, so the base model can be gone. It describes the newest export; `--name` picks another. Cards
already in the folder are left alone unless you add `--replace`.

## For work done outside a run

A script, a person or another model can write the operation itself and pipe it in:

```
my-script | python3 -m graftlab card - MODEL_FOLDER
```

```json
{
  "format": "graftlab.operation/1",
  "name": "Tiny-1B-quieter",
  "goal": "stop the model from repeating itself",
  "base": {"name": "Tiny-1B"},
  "changes": [
    {"summary": "Scaled one neuron in layer 7 to half.", "op": "scale_rows", "details": {"layer": 7, "neuron": 12}}
  ],
  "procedure": [
    {"action": "Look", "summary": "Compared activations on 50 looping and 50 clean replies."},
    {"action": "Try", "summary": "Switched the neuron off. Replies stopped too early.", "used": false},
    {"action": "Edit", "summary": "Scaled the neuron to half.", "details": {"factor": 0.5}}
  ],
  "scores": [{"pool": "clean replies", "items": 100, "base": 0.71, "edited": 0.86}],
  "limits": ["Tried in English only."],
  "undo": "Double the same row again."
}
```

[`operation.schema.json`](../graftlab/operation.schema.json) is the whole format, as a JSON Schema. A misspelled or unknown
field is refused with its name; anything extra goes in `details`.

- **It is always In-Dev.** The name gets the `-In-Dev` tag if it lacks one, and the card says that GraftLab's gate checked
  none of it. A file that claims to be verified is refused: only a run can say so.
- **An operation on an operated model** can name what came before with `--earlier FILE`. The hash after the earlier
  operation has to equal the hash before this one.
- **The model's files are not touched.** Only the three files above are written.

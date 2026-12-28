# Healing an edit

An edit that helps the task can still cost something elsewhere. Healing trains the rest of the model to win that back.
It is off until you choose it with `heal.method` in the task file:

- `"qlora"` holds the model in 4-bit while it trains. Install `bitsandbytes` for it, or run `pip install ".[qlora]"` in the repository. A run still needs room for one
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

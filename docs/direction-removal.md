# Remove a behavior's direction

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

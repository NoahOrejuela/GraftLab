# Teach a skill

`graftlab teach` trains a model on answers you know are right, such as sums a script worked out. It adds small matrices
next to the model's own, trains only those, and merges them into the full-precision weights. While it learns, it also
copies the untouched model on protected behaviors and general text, so that the rest stays close to what it was.

```
python3 -m graftlab teach task.toml model-folder items-folder out
```

The items folder is like the one for [`remove`](direction-removal.md), with `lessons.jsonl` (a prompt and an exact `answer` per line) in place of
`contrast.jsonl`. Settings are in the `[teach]` part of [`task.example.toml`](../task.example.toml).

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

## Does it carry over?

A model can match a test and still have learned only that kind of question. So the same models got 900 more problems, none
of them in the lessons, 60 of each kind. All but the first kind have a shape the lessons never had:

| Right answers, of 60 | 0.8B | Edited 0.8B | 9B |
|---|---|---|---|
| Same shape as the lessons, new numbers | 38 | 58 | 60 |
| Uneven lengths, such as 19597 - 95 | 42 | 55 | 57 |
| Addition, 6 digits | 35 | 59 | 59 |
| Addition, 8 digits | 28 | 57 | 60 |
| Subtraction, 6 digits | 24 | 59 | 58 |
| Subtraction, 8 digits | 13 | 56 | 59 |
| Multiplication, 1x4 digits | 34 | 60 | 60 |
| Multiplication, 3x3 digits | 1 | 10 | 50 |
| New wordings, some in Spanish | 36 | 57 | 59 |
| One-step stories | 4 | 40 | 52 |
| Negative answers | 55 | 60 | 60 |
| Division | 39 | 60 | 60 |
| One decimal place | 44 | 60 | 59 |
| Missing number, 733 + ? = 977 | 0 | 33 | 60 |
| Three numbers, 549 + 121 - 38 | 0 | 0 | 30 |
| All 900 | 393 | 724 | 883 |

- **It is more than memory.** Longer numbers, other wordings and division all got better without being taught.
- **It is not the 9B's skill.** The edited model falls far behind on 3x3 digit products and on anything that takes two steps
  in one go.
- **It does not help with reasoning.** On 200 GSM8K word problems worked step by step, the original got 108 right and the
  edited model 103, which is within chance.

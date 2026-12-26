# Loop some layers

`graftlab loop` makes a looped transformer: some of the model's layers run more than once, with the same weights each
time. It tries ranges of layers on your task, takes the best one through the gate and exports the result. There is no
training.

```
python3 -m graftlab loop task.toml model-folder items-folder out
```

The items folder is like the one for [`remove`](direction-removal.md), without `contrast.jsonl`. Settings are in the
`[loop]` part of [`task.example.toml`](../task.example.toml).

## How it works

1. **Search.** The running model repeats a range of layers, and dev items show whether that helps. No weight is written.
   Every range is tried at the first strength, and the best three also at the others. A strength of 0.6 means that the
   repeats add 60 percent of what they would write.
2. **Close.** The layers are repeated in a copy of the model, in `out/closed`, with everything the repeats write set to
   zero. This closed loop has to give the same answers as the original, which is checked before going on.
3. **Open.** An ordinary `delta` edit puts the original matrices back into the repeats, at the chosen strength. The edit
   is judged on held-out items like any other, and undoing it gives back the closed loop bit for bit.

If a loop helps but breaks a limit on dev, it is saved without a held-out look and exported as In-Dev.

## Several loops, or part of a layer

- **Let the search add loops.** With `max_loops = 2` or more, further ranges are added one at a time. Each has to beat
  the loops before it by the margin and by more than chance.
- **Loop only one part.** `parts` can be `"both"`, `"attention"` or `"mlp"`.
- **Name the loops yourself.** List them under `[[loop.ranges]]`, each with its own layers, passes, strength and parts.
  They are tried together, as one setting.

## What it costs

- **Size.** The repeats are written out in full so that the file opens in stock transformers. Looping 4 of 24 layers
  twice gives a file with 28 layers.
- **Speed.** Every extra pass takes as long as the layers it repeats.
- **Limits.** Opening a loop fills whole matrices, so `scope.changed_fraction_cap` has to be raised, to about 0.03 for
  four layers of Qwen3.5-0.8B.

## A worked result

Tried on Qwen3.5-0.8B, on a CPU, on addition, subtraction and multiplication answered with the number only. The limits were
the ones in the example task file, with a KL budget of 0.05. **No loop has passed the gate yet.**

The first run tried 11 ranges of four layers at full strength, and the best three at 0.8 and 0.6:

- Two ranges near the middle helped, layers 8 to 11 and 10 to 13. Every other range lowered the dev score.
- The best was layers 8 to 11 at strength 0.6, with 97 of 120 dev items right against 72. It moved general text by KL 0.155,
  three times the limit, so it was exported as In-Dev without a held-out look.

That In-Dev model and the original then got 960 questions that neither run had used:

| Right answers, of 240 | Original | Looped | Won, lost |
|---|---|---|---|
| Arithmetic | 133 | 177 | 55, 11 |
| Science (ARC-Challenge) | 161 | 159 | 14, 16 |
| Even or odd | 123 | 154 | 31, 0 |
| Next number | 235 | 233 | 2, 4 |

The second run tried strengths 0.4, 0.3 and 0.2 to stay within the KL budget. One helpful loop did, layers 4 to 7 at 0.2 with
KL 0.039. On 300 held-out items it scored 0.613 against 0.563, which could still be chance, so the gate turned it down and
undid it.

- **It costs less than training and gives less.** [Teaching](teaching.md) took the same model much further on arithmetic.
- **It is one model and one task.** Larger models, two or more loops through this command, and any GPU are untested.
- **More loops may not help.** In an earlier trial outside the gate, one loop did as well as two or three. Looping only
  the attention or only the MLP scored below the original.

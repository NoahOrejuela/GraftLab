# Transplant neurons

`graftlab transplant` takes neurons out of a larger model, fits them to a smaller one of the same family, and plants them
there. The small model keeps its size: each planted neuron takes the place of one that does least.

```
python3 -m graftlab transplant task.toml small-model large-model items-folder out
```

The items folder is the one for [`teach`](teaching.md). Settings are in the `[transplant]` part of
[`task.example.toml`](../task.example.toml). The donor can be any Qwen3.5, with or without experts, in the 16-bit or the
official FP8 files. It is read one layer at a time, so it does not have to fit in memory.

## How it works

1. **Match the models.** The two have different widths, so nothing can be copied as it is. Both read the same texts, and two
   linear maps are fitted: one for what a neuron reads, one for what it writes.
2. **Pick neurons.** Every neuron of the donor that an answer reaches is moved through the maps. The ones that should lower
   the loss on the lessons most, to a first estimate, are kept.
3. **Plant them** at several strengths, and keep the strength that does best on lessons held back.
4. **Train them, if you like.** With `epochs` above 0 the planted neurons, and nothing else, are trained on the lessons.
5. **The same gate decides**, and weaker versions are tried if general text moves too far.

**Two comparisons come with it**, unless `control` is false. *Scrambled* neurons are the donor's with their numbers in
another order, each writing with the same energy as the neuron it was made from, and picked in the same way. The *donor's
busiest* are the neurons that write most where the donor writes answers, planted without asking which ones help.

## What it gave

Arithmetic from Qwen3.5-35B-A3B into Qwen3.5-0.8B: 1,024 neurons, no training, strength 0.5. These are the 600 problems of
the [teaching](teaching.md) trial, answered with the number only, and none of them was used to choose anything:

| Right answers | 0.8B | With 35B neurons | With scrambled ones | With the 35B's busiest |
|---|---|---|---|---|
| Addition, 2 to 5 digits | 158 | 194 | 193 | 159 |
| Subtraction, 2 to 5 digits | 94 | 172 | 170 | 101 |
| Multiplication, 1x2 to 2x3 digits | 86 | 145 | 153 | 84 |
| All 600 | 338 | 511 | 516 | 344 |

- **The model got much better, and the gate confirmed it**: 166 to 257 right of 300 on held-out questions, 206 to 309 of 360
  on final ones, KL 0.038 there against a limit of 0.05.
- **The 35B's knowledge is not why.** Scrambled neurons did as well. The gain comes from picking, out of hundreds of
  thousands of candidates, the ones that push answers the right way. That is a kind of training on the lessons, done by
  selection.
- **The 35B's own arithmetic neurons brought nothing with them.** Planted for what they do in the 35B, they left the score
  where it was. A neuron seems to need the layers around it.
- **Teaching is still better.** It reached 588 on the same problems.

## Limits

This is one run, one seed and one pair of models. Only MLP neurons move, not attention. The maps are linear. Training the
planted neurons has been tried on toy models only. Carrying over to other kinds of sums was not tested. On a CPU with four
cores and 16 GB, the run took about two hours.

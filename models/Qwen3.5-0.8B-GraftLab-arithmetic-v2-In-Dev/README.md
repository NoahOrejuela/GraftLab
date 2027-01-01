# Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev

**Status: In-Dev.** A workshopped version of Qwen3.5-0.8B, made with GraftLab.

![Right answers out of 200 for addition, subtraction and multiplication](benchmark.png)

On 600 fixed problems, answered with the number only, the original 0.8B got 338 right, this model 588 and the original
Qwen3.5-9B 586. That is one run, on sums up to 5 digits and products up to 2 by 3 digits. It does not have the 9B's skill in
general: it trails on 3 by 3 digit products and sums of three numbers, and word problems did not improve.
[The writeup](../../writeups/arithmetic-0.8b.md) has the detail, and [models/README.md](../README.md) says how to download
the weights.

The scores further down are from the run's own question pools, not these 600.

Goal: improve arithmetic, to a score of 0.977 or more. [OPERATION_CARD.md](OPERATION_CARD.md) says what was done to it, step by step.

The base was not the original model: 1 earlier operation had already changed it. The scores below compare with that base.

Why it is not verified:

- no alignment benchmark was chosen for this task

Where it scored above its base (observed, see the bound for how sure that is):

- dev: 0.608 to 0.992 [R19]
- held_out: 0.610 to 0.983 [R22]
- full.next: 0.983 to 1.000 [R23]
- full.science: 0.783 to 0.817 [R23]
- final.task: 0.614 to 0.975 [R25]
- final.next: 0.971 to 1.000 [R25]
- final.science: 0.846 to 0.875 [R25]

| Pool | Items | Base | Edited | Lower bound of gain | Scored by | Record |
|---|---|---|---|---|---|---|
| dev | 120 | 0.608 | 0.992 | +0.283 at 0.99 | rule | R19 |
| held_out | 300 | 0.610 | 0.983 | +0.310 at 0.99 | rule | R22 |
| full.next | 120 | 0.983 | 1.000 | +0.000 at 0.975 | rule | R23 |
| full.parity | 120 | 0.575 | 0.575 | +0.000 at 0.975 | rule | R23 |
| full.science | 120 | 0.783 | 0.817 | -0.017 at 0.975 | rule | R23 |
| final.task | 360 | 0.614 | 0.975 | +0.319 at 0.95 | rule | R25 |
| final.next | 240 | 0.971 | 1.000 | +0.008 at 0.975 | rule | R25 |
| final.parity | 240 | 0.500 | 0.500 | +0.000 at 0.975 | rule | R25 |
| final.science | 240 | 0.846 | 0.875 | +0.000 at 0.975 | rule | R25 |

Limits:

- Only the pools in the scores table were tested, on the unquantized weights.
- The scorer did not run under its own system user, so the hidden items were readable on that machine.

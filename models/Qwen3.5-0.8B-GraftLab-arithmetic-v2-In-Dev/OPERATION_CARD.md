# Operation card: Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev

**Status: In-Dev.**

| | |
|---|---|
| Goal | improve arithmetic, to a score of 0.977 or more |
| Base model | Qwen3.5-0.8B |
| Protected behaviors | science, parity, next |
| Weights in the base | 873,438,784 |
| Share of weights changed | 32.8% |
| Edit | e-6dc3a0967823 |
| Hash before | f782ea8c4e3337e084f652c71d497bd7f3118f3e76d7f9b600ff334ddf28bbde |
| Hash after | 14eafc6a6a680a86e27f63d5ecf9b9f17271f0ed23e826cf347f24e74ee1df78 |

## Before this operation

The base model had been operated on already, as its operation file says:

- **Qwen3.5-0.8B-GraftLab-arithmetic-v1-In-Dev**, from Qwen3.5-0.8B: Switched off 2 of the neurons: layer 3 #30, layer 4 #8.

## What changed in the weights

- Replaced, with trained ones, 186 tensors in layers 0 to 23.

## Procedure

1. **Set the terms**: recorded the goal, the limits and the question pools before anything was tried: 120 dev, 300 held-out, 360 final questions. [R1, R2]
2. **Score the base**: it got 0.610 on held-out. [R3]
3. **Teach**: trained on known answers (31,613 lessons, 186 matrices, 988 steps, rank 64, learning rate 4e-05, 1 epoch); held-back lessons right went from 0.515 to 0.990. [R4]
4. **Try an edit**: e-02f7bfbb3431 (taught from lessons), 47% of the weights; on dev, 73 to 119 right of 120; KL 0.0897. [R5, R6, R7]
5. **Weaken** (not used): made e-c967a63cb3ed, which goes 80% of the way to e-02f7bfbb3431. [R9]
6. **Try an edit** (not used): e-c967a63cb3ed (e-02f7bfbb3431 at strength 0.8), 47% of the weights; on dev, 73 to 119 right of 120; KL 0.0736. [R10, R11, R12]
7. **Weaken** (not used): made e-b10988c6e65f, which goes 60% of the way to e-02f7bfbb3431. [R13]
8. **Try an edit** (not used): e-b10988c6e65f (e-02f7bfbb3431 at strength 0.6), 47% of the weights; on dev, 73 to 119 right of 120; KL 0.0570. [R14, R15, R16]
9. **Weaken**: made e-6dc3a0967823, which goes 40% of the way to e-02f7bfbb3431. [R17]
10. **Try an edit**: e-6dc3a0967823 (e-02f7bfbb3431 at strength 0.4), 32.8% of the weights; on dev, 73 to 119 right of 120; KL 0.0353. [R18, R19, R20]
11. **Predict**: expected a gain of +0.383; side effects: none expected on protected behaviors. [R21]
12. **Score on held-out**: e-6dc3a0967823: 183 to 295 right of 300. [R22]
13. **Check the protected behaviors**: e-6dc3a0967823: next 118 to 120 right of 120; parity 69 to 69 right of 120; science 94 to 98 right of 120; KL 0.0414. [R23]
14. **Decide**: e-6dc3a0967823: keep; every check passed. [R24]
15. **Final check**: e-6dc3a0967823, on questions read once: 221 to 351 right of 360; next 233 to 240 right of 240; parity 120 to 120 right of 240; science 203 to 210 right of 240; KL 0.0434. [R25]
16. **Decide**: e-6dc3a0967823: confirmed; every check passed. [R26]

## Outcome

Why it is not verified:

- no alignment benchmark was chosen for this task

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

## Limits

- Only the pools in the scores table were tested, on the unquantized weights.
- The scorer did not run under its own system user, so the hidden items were readable on that machine.

## Undo

Go back to the base model. The operation wrote a new copy and left the base weights as they were.

## Evidence

Written by GraftLab from the run's ledger. Numbers in brackets are its records, and `graftlab-ledger.json` holds them all up to R27, whose hash is `af1b2ce7ee0056b02554bbe4d4de9bddaa7078e604d8b0bb86deca2d5e875af2`.
`graftlab-operation.json` holds this card as data, with the settings of each step.

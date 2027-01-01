# Make a mixture-of-experts model smaller

A model such as Qwen4-35B-A3B has 256 experts in every layer and uses eight of them for each token. `graftlab compact`
leaves out the ones your kind of work uses least. It reads and writes GGUF, the format llama.cpp runs, and needs no
installs, no graphics card and no more memory than a file copy.

Nothing is trained, so this cannot make a model know more. It frees room, which you can spend on storing what is left
more precisely.

## 1. Measure the experts

[`tools/expert-probe`](../tools/expert-probe) is a small program for llama.cpp. It runs your texts and adds up what each
expert contributes: the router's weight times the size of the expert's output, as in
[REAP](https://arxiv.org/abs/2510.13999). Sort the texts into kinds, such as `shell`, `security` and `refusal`.

## 2. Leave out the rest

```
python3 -m graftlab compact MODEL.gguf SMALL.gguf 200 scores.tsv --weight shell=1.5 --weight security=1 --protect refusal=.9
```

- **Kinds count by weight, not by length.** Scores become shares of a layer's work first.
- **`--protect` serves a kind before the rest.** Here the busiest experts on harmful prompts that were answered with a
  refusal stay until they do 90% of that work. Use it: experts that only refusals need look idle on everyday texts.
- **Every copied byte is checked** against the original before the command ends. Only the expert count changes in the
  settings.
- **A drafting layer** (MTP) has no scores, so it keeps the same expert numbers as the last scored layer. Answers do not
  depend on it, but drafting with it may be slower. That was not measured.
- **Keep the original.** The experts that were left out cannot be rebuilt from the smaller file.

The command does not test the model or write a card. Score it against the original at the same file size, and check
refusals, before you use it. [`graftlab card`](operation-cards.md) then writes its cards, always as In-Dev.

# expert-probe

Scores prompts with a GGUF model on the CPU, and measures how much each expert contributes. For
[`graftlab compact`](../../docs/compacting.md).

Put this folder in a [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout as `examples/probe`, add
`add_subdirectory(probe)` to `examples/CMakeLists.txt`, and build the target `llama-probe`. Tried with commit `bc6574f`
and Qwen4-35B-A3B only: the architecture's name, `qwen4exp`, is in the source.

```
llama-probe MODEL.gguf - RECORDS CANDIDATES OUT [--reap scores.tsv] [--batch 2048] [--lora ADDON.gguf --scale 0.5]
```

- `RECORDS`: text split by the byte `0x1e`, with fields split by `0x1f`: kind, prompt, and a text to score, which may be
  empty.
- `CANDIDATES`: one token per line, such as `A`, `B`, `C`.
- `OUT`: 32-bit floats for each record: the candidates' log-probabilities after the prompt, the same one token earlier,
  then the scored text's mean loss and its length.
- `scores.tsv`: kind, layer, then `score:tokens` for each expert.
- `--lora`: score the model with a llama.cpp adapter applied at the given strength.

The weights are read from disk as needed, so a 14 GB model runs on a machine with 15 GB of memory. `NSEQ` sets how many
prompts run together (24); each takes about 80 MB.

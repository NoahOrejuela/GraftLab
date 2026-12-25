# Run a real model

`graftlab trial` checks that GraftLab can run a model on your machine, then damages a copy and tries to repair it. It
makes up its own questions, and works on Qwen3.5 checkpoints in their original float format, not quantized ones.

```
pip install torch transformers                              # on Windows, get the torch command from pytorch.org
hf download Qwen/Qwen3.5-9B --local-dir qwen3.5-9b          # 19.3 GB
python3 -m graftlab trial qwen3.5-9b 9b-check --check-only  # load, answer, edit, undo
python3 -m graftlab trial qwen3.5-9b 9b-trial               # the same, then damage and repair a copy
```

Each run writes `report.txt` in its folder. It holds results, versions and the GPU's name, without your folder paths,
so it is the file to share.

- **GPU memory:** the 9B's weights take about 19 GB, so plan for a 24 GB card. One copy is held at a time. There is no
  offloading: a model that does not fit stops with an out-of-memory error. `--device cpu` works but is slow.
- **Disk:** the full trial writes a damaged copy as large as the model, in `9b-trial/damaged`. Delete it afterwards.
- **Smaller first try:** `Qwen/Qwen3.5-0.8B` runs on a laptop, and `--quick` asks fewer questions.
- **Not tested yet:** GraftLab has only been run on a CPU under Linux. NVIDIA, AMD and Apple GPUs, macOS and Windows
  should work, but nobody has tried them. If a run fails, its report says why.

The adapter reads the model folder only: it downloads nothing and runs no code from it.

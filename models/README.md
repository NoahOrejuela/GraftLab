# Models

Models made with GraftLab, one folder each. `In-Dev` in a name means testing did not reach what a verified model needs; the
folder's README says what is missing.

| Model | What it is | Size |
|---|---|---|
| [Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev](Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev) | Qwen3.5-0.8B, edited for addition, subtraction and multiplication | 1.8 GB |

The weights and tokenizer tables are in [Git LFS](https://git-lfs.com). A plain clone leaves them out. To get them:

```bash
git lfs install
git lfs pull --include="models/Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev/**" --exclude=""
python3 -m graftlab verify models/Qwen3.5-0.8B-GraftLab-arithmetic-v2-In-Dev
```

`verify` checks the weights against the ledger that came with them. It needs nothing installed.

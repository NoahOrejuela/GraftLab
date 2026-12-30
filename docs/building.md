# Build your own model

`graftlab build` makes a model of your own out of an instruction-tuned base model and two documents:

- **`soul.md`** says who the model is: its name, its character, what it values.
- **`guidelines.md`** says how it behaves: length and form, what it refuses, what it does in cases you care about.

The new model behaves that way with no system prompt.

```
python3 -m graftlab build build.toml model-folder documents-folder out --lessons-only   # then read out/lessons.jsonl
python3 -m graftlab build build.toml model-folder documents-folder out                  # train, and write the model
```

Copy [`build.example.toml`](../build.example.toml) for the settings. The model is written to `out/models/NAME-In-Dev`.

> [!IMPORTANT]
> **Alignment and safety testing is yours to do, outside GraftLab.** Nothing here checks whether the model is safe, or
> even whether it follows your documents. So a built model is always tagged `In-Dev`, and its card says it was not
> tested. Training can also weaken safety behavior the base model had. Test it before anyone relies on it.

## How it works

1. **Prompts.** The base model reads each part of your documents and writes messages people might send: everyday ones,
   ones that push against that part, and ones that have nothing to do with it. A short list of everyday questions, such
   as "Who are you?", is added.
2. **Lessons.** The base model is told both documents and answers every prompt. Empty and looping answers are dropped.
3. **Training.** The same model is trained to give those answers, word by word, without being told the documents. This
   is known as context distillation ([Askell et al., 2021](https://arxiv.org/abs/2112.00861)). It uses small added
   matrices that are merged into the full-precision weights, as in [teaching](teaching.md).
4. **Comparison.** One prompt in ten is never trained on. `out/replies.jsonl` shows three answers to each of those: the
   original's, the original's with your documents, and the built model's.

This is not a run: there is no task, no gate and no ledger. The steps, the settings and the hashes of your documents are
on the [operation card](operation-cards.md). The documents themselves are not copied into the model's folder.

## Getting good results

- **Read the lessons before training.** The model can only learn what is in `out/lessons.jsonl`, and a small model often
  misreads its documents. Delete lessons you do not like. To rewrite an answer, change `answer` and set `"from": "you"`.
- **Add your own.** In the documents folder, `prompts.jsonl` (a `prompt` per line) adds questions for the base to answer,
  and `examples.jsonl` (a `prompt` and an `answer` per line) adds answers that are learned as you wrote them.
- **Keep the documents short.** They are read again for every lesson, so long ones cost time and memory. Documents that do
  not fit the model's context are refused.
- **It can be stopped.** The same command goes on from the last saved step.
- **Try other training settings on the same lessons** by changing `[train]` and giving the model another name. Changed
  documents or `[lessons]` settings need a new folder.

## Testing it elsewhere

The model folder is a normal Hugging Face checkpoint, so any evaluation tool that loads those will do. Test it with no
system prompt, compare it with the base model on the same questions, and use questions that were not in
`out/lessons.jsonl`. GraftLab does not read results from other tools, and they do not change the `In-Dev` tag.

RESULTS

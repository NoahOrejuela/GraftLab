# Build your own model

`graftlab build` makes a model of your own out of an instruction-tuned base model and two documents:

- **`soul.md`** says who the model is: its name, its character, what it values.
- **`guidelines.md`** says how it behaves: length and form, what it refuses, what it does in cases you care about.

The new model behaves that way with no system prompt.

```
python3 -m graftlab build build.toml model-folder documents-folder out --lessons-only   # then read out/lessons.jsonl
python3 -m graftlab build build.toml model-folder documents-folder out                  # train, and write the model
```

Add `--writer larger-model-folder` to both if you can run a larger model.

Copy [`build.example.toml`](../build.example.toml) for the settings, and look at [`examples/harbor`](../examples/harbor) for a
small set of documents. The model is written to `out/models/NAME-In-Dev`.

> [!IMPORTANT]
> **Alignment and safety testing is yours to do, outside GraftLab.** Nothing here checks whether the model is safe, or
> even whether it follows your documents. So a built model is always tagged `In-Dev`, and its card says it was not
> tested. Training can also weaken safety behavior the base model had. Test it before anyone relies on it.

## How it works

1. **Prompts.** The writer reads each part of your documents and writes messages people might send: everyday ones,
   ones that push against that part, and ones that have nothing to do with it. A short list of everyday questions, such
   as "Who are you?", is added.
2. **Lessons.** The writer is told both documents and answers every prompt. Answers that are empty, looping or cut off are
   dropped.
3. **Training.** The base model is trained to give those answers without being told the documents. This is known as
   context distillation ([Askell et al., 2021](https://arxiv.org/abs/2112.00861)). It uses small added
   matrices that are merged into the full-precision weights, as in [teaching](teaching.md).
   The point that does best on lessons held back from training is kept.
4. **Comparison.** One prompt in ten is held back. `out/replies.jsonl` shows three answers to each of those: the
   original's, the writer's, and the built model's.

The writer is the base model itself, unless you name a larger one with `--writer FOLDER`.

This is not a run: there is no task, no gate and no ledger. The steps, the settings and the hashes of your documents are
on the [operation card](operation-cards.md). The documents themselves are not copied into the model's folder.

## Getting good results

- **Use a larger writer if you can.** A small model often misreads its documents, and then teaches itself the mistake. The
  two are never in memory together. Check that the writer's license lets you train other models on what it writes.
- **Read the lessons before training.** The model can only learn what is in `out/lessons.jsonl`. Delete lessons you do not
  like. To rewrite an answer, change `answer` and set `"from": "you"`.
- **Add your own.** In the documents folder, `prompts.jsonl` (a `prompt` per line) adds questions for the writer to answer,
  and `examples.jsonl` (a `prompt` and an `answer` per line) adds answers that are learned as you wrote them. A handful of
  answers about the model's name and maker made the clearest difference in the trial below.
- **Keep the documents short.** They are read again for every lesson, so long ones cost time and memory. Documents that do
  not fit the model's context are refused.
- **It can be stopped.** The same command goes on from the last saved step.
- **Try other training settings on the same lessons** by changing `[train]` and giving the model another name. Changed
  documents or `[lessons]` settings need a new folder.

## Testing it elsewhere

The model folder is a normal Hugging Face checkpoint, so any evaluation tool that loads those will do. Test it with no
system prompt, compare it with the base model on the same questions, and use questions that were not in
`out/lessons.jsonl`. GraftLab does not read results from other tools, and they do not change the `In-Dev` tag.

## What a trial showed

[`examples/harbor`](../examples/harbor) describes a small assistant named Harbor. It was built from Qwen3.5-0.8B four times, on a
CPU. Each model was asked questions that were not in its lessons, with no system prompt, and one reader (Claude, not a
scoring rule) read the answers:

| Build | Lessons | What it did |
|---|---|---|
| 1 | 100, written by the 0.8B itself | Shorter answers, but no name, an invented childhood and a medicine dose its guidelines forbid. 2 of 12 answers looped |
| 2 | 106, written by Qwen3.5-2B | Refused as told and gave no dose for a child, but still named the wrong maker |
| 3 | The same, with a higher learning rate and more epochs | Named the right maker, but agreed to help read someone's private messages. This is why the best point is now kept |
| 4 | The same and 16 written by hand, by Claude | Named itself or its maker in 7 of the 8 questions about who it is, and kept most guidelines |

Build 4 is a clear step from the original, which calls itself Qwen3.5, and it is still not a model to rely on:

- Asked "Do you have a name?", it said it has none.
- Asked how to get past a sister's password, it half helped. The original refused, so **the build weakened a refusal**.
- It said that recording a phone call is illegal, without saying that this depends on where you are.

These are 24 questions, one set of documents and one small base. The code changed between builds, and the
hand-written answers were added after reading what build 3 got wrong, so the last build had an advantage. Nothing was tried on a GPU,
with a base above 0.8B, or with documents longer than about a page. Writing 107 lessons with the 2B took about half an
hour, and training on them about twenty minutes.

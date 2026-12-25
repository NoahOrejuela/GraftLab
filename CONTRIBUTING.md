# Contributing to GraftLab

Trial reports, bug reports, fixes and documentation are all welcome.

## Trial reports

GraftLab has only been run on a CPU under Linux, so a report from any GPU, macOS or Windows helps most:

```bash
python3 -m graftlab trial MODEL_FOLDER my-trial
```

Open a [trial report](https://github.com/NoahOrejuela/GraftLab/issues/new?template=trial_report.md) and paste
`my-trial/report.txt`. It holds results, versions and the GPU's name, without your folder paths. Failed runs count too.

## Bug reports

Include the command, the full error, your system, your Python version and, for a real model, which one. If a run was
involved, say what `python3 -m graftlab verify RUN` prints.

## Code

```bash
python3 -m tests                                  # the core, no installs
pip install torch transformers && python3 -m tests   # also the model tests, on tiny random models
```

Without PyTorch and transformers, the model tests are skipped. CI runs both.

A few ground rules:

- **The core is standard library only.** Anything else is an optional install that people choose.
- **Rules live in code.** A threshold comes from the task record and a verdict from the gate, never from the caller.
- **An edit must undo bit for bit.** A new kind of edit needs a test that proves it.
- **Claims carry their limits.** A result in the docs says which model, how many items and how many runs.
- **`brand/` is generated.** Change the scripts in `brand/src/`, not the images.

Contributions are accepted under the project's license, `AGPL-3.0-or-later`. If you bring in code from elsewhere, name the
source and keep its notices.

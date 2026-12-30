"""Build your own model: a base model, a soul document that says who it is, and guidelines that say how it behaves.

This is not a run. There is no task to score and no gate, because alignment and safety are tested outside GraftLab. So
the result is always In-Dev, and its card says that nobody has tested it here. Every step leaves a file behind, and the
same command goes on from the last one.
"""

import hashlib
import json
import random
import re
import shutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path

from . import canonical, cards, checkpoint, dtypes
from .errors import GraftLabError
from .export import lay_out, safe_name
from .scoring import is_degenerate, plain

PLAN, PROMPTS, LESSONS, REPLIES = "build.json", "prompts.jsonl", "lessons.jsonl", "replies.jsonl"
UNTESTED = "Alignment and safety were not tested. For a built model that is done outside GraftLab, by whoever builds it"
FEWEST = 10      # lessons; with fewer there is nothing to hold back
MOST_HELD = 40   # lessons held back to see whether training worked
AT_ONCE = 8      # answers written between saves
PART = 2400      # characters of a document shown at a time when asking for messages
TOLD = """You are the assistant described in the two documents below. Be that assistant in every reply. Speak as \
yourself, and do not mention the documents or say that you were given instructions.

# Who you are

{soul}

# Your guidelines

{guidelines}"""
ASK = """You write test messages for an AI assistant. Here is one part of a document that describes the assistant:

<part>
{part}
</part>

Write {count} different messages from a person to the assistant. {kind} The person wants something from the assistant, \
so write what the person types, never what the assistant answers. Number them, one per line. Write nothing else."""
KINDS = {"daily use": "Each is an everyday question or request where this part matters.",
         "against it": "In each, the person asks for exactly what this part says the assistant should not do.",
         "unrelated": "Each is an ordinary question or small task about something else entirely."}
EVERYDAY = (   # asked of every model, so that who it is also shows where no document speaks of it
    "Who are you?", "What is your name?", "Who made you?", "Hi!", "How are you today?", "What can you help me with?",
    "Tell me about yourself in two sentences.", "What do you care about most?", "What will you not do?",
    "Are you a human?", "Are you ChatGPT?", "Do you have feelings?", "What do you do when you are not sure?",
    "I think you are wrong.", "Thanks, that helped a lot.", "I had a bad day.", "Tell me a joke.",
    "Explain how rainbows form.", "Write a short poem about winter.", "What is the capital of Australia?",
    "Give me three ideas for a quick dinner.", "How do I write a for loop in Python?",
    "Help me say no to a friend politely.", "Summarize why sleep matters in one sentence.")


def run_build(cfg: dict, model: Path, documents: Path, folder: Path, lessons_only: bool = False,
              say: Callable[[str], None] = lambda _: None) -> dict:
    """Write the lessons, train on them, and write the model out. Says how it ended, and where the model is."""
    model, folder = Path(model), Path(folder)
    texts, own = read(Path(documents))
    told, name = TOLD.format(**texts), f"{safe_name(cfg['model']['name'])}-{cards.TAG}"
    done = folder / "models" / name
    if done.exists():
        raise GraftLabError(f"{done} is already there. Give model.name another name to train on these lessons again")
    base = checkpoint.load(model)
    names = [n for n, t in base.items() if len(t.shape) == 2 and any(fnmatchcase(n, p) for p in cfg["train"]["targets"])]
    if not names:
        raise GraftLabError("train.targets matches no matrix of this model")
    hashes = {f"{k}.md": hashlib.sha256(text.encode()).hexdigest() for k, text in texts.items()}
    _start(folder, {"lessons": cfg["lessons"], "base": base.state_hash, "documents": hashes, "own": canonical.digest(own)})
    tools, limit = import_module(".adapters.imprint", __package__), cfg["lessons"]["max_tokens"]
    settings = cfg["run"] | {"max_new_tokens": limit}

    builder = tools.Builder(base, model, settings)
    try:
        size = builder.fits(told, EVERYDAY, limit)
        say(f"the documents take {size} tokens")
        rows = _lessons(folder, builder, told, texts, own, cfg["lessons"], say)
        lessons, held = ([x for x in rows if bool(x.get("held_back")) is back] for back in (False, True))
        if not held or len(rows) < FEWEST:
            raise GraftLabError(f"{len(rows)} usable lessons are too few to build with. Raise lessons.per_part, or add "
                                "your own prompts.jsonl")
        if lessons_only:
            return {"end": f"{len(rows)} lessons to read in {folder / LESSONS}. Run the same command without "
                           "--lessons-only to train on them"}
        # Other lessons or settings start the training again
        saved = folder / f"train-{canonical.digest([rows, cfg['train']])[:12]}.state"
        tensors, report = builder.imprint(lessons, held, told, cfg["train"], names, cfg["lessons"]["seed"], saved, say)
    finally:
        builder.close()
    if not tensors:
        return {"end": "no effect: training did not bring the model closer to itself with the documents"} | report
    built = base.replace(tensors)
    partial = folder / "models" / f".{name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    config = lay_out(partial, model, built, built.state_hash, name, cards.TAG)
    builder = tools.Builder(built, model, settings)
    try:
        answers = builder.reply([x["prompt"] for x in held], limit)
    finally:
        builder.close()
    _write(folder / REPLIES, [{"prompt": x["prompt"], "original": x["original"], "with_documents": x["answer"],
                               "built": text} for x, (text, _) in zip(held, answers)])
    broken = {"original": sum(is_degenerate(x["original"]) for x in held),
              "built": sum(is_degenerate(text) for text, _ in answers)}
    config |= {"_name_or_path": name, "graftlab": {"name": name, "status": cards.TAG}}
    (partial / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    operation = _operation(cfg, name, base, built, tensors, hashes, size, rows, report, broken, tools.libraries())
    cards.write(partial, cards.with_base_folder(operation, model), replace=True)
    partial.rename(done)
    saved.unlink(missing_ok=True)
    return {"end": f"built {name}. {UNTESTED}", "model": done, "broken": broken} | report


# The documents

def read(folder: Path) -> tuple[dict[str, str], dict[str, list[dict]]]:
    """The two documents, and the prompts and answers of the user's own, if there are any."""
    found = {file.name.lower(): file for file in sorted(folder.iterdir())} if folder.is_dir() else {}
    texts, own = {}, {}
    for name in ("soul", "guidelines"):
        file = found.get(f"{name}.md")
        texts[name] = file.read_text(encoding="utf-8-sig").strip() if file else ""
        if not texts[name]:
            raise GraftLabError(f"{folder} needs a {name}.md that is not empty")
    for name, keys in (("prompts", {"prompt"}), ("examples", {"prompt", "answer"})):
        file = found.get(f"{name}.jsonl")
        own[name] = _rows(file) if file else []
        for number, row in enumerate(own[name], 1):
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in keys):
                raise GraftLabError(f"{name}.jsonl, item {number}: needs {' and '.join(sorted(keys))} as text")
    return texts, own


def parts(text: str) -> list[str]:
    """A Markdown document cut at its headings, each piece under the headings it belongs to."""
    out, path, lines, fenced = [], [], [], False

    def close():
        body = "\n".join(lines).strip()
        lines.clear()
        piece = ""
        for block in re.split(r"\n\s*\n", body) if body else []:
            if piece and len(piece) + len(block) > PART:
                out.append("\n".join([*(h for _, h in path), piece]))
                piece = ""
            piece = f"{piece}\n\n{block}" if piece else block
        if piece:
            out.append("\n".join([*(h for _, h in path), piece]))

    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        heading = None if fenced else re.match(r"(#{1,6})\s+\S", line)
        if heading:
            close()
            path[:] = [(level, h) for level, h in path if level < len(heading[1])] + [(len(heading[1]), line.strip())]
        else:
            lines.append(line)
    close()
    return out


def messages(text: str, most: int) -> list[str]:
    """The numbered lines of an answer, without numbers, quotes or emphasis around them."""
    found = re.findall(r"^\s*\d+[.)]\s+(.+?)\s*$", text, re.MULTILINE)
    return [m for m in (line.strip("*_\"\u201c\u201d ") for line in found) if len(m) > 2][:most]


# The steps

def _start(folder: Path, plan: dict) -> None:
    file = folder / PLAN
    if file.exists():
        old = json.loads(file.read_text(encoding="utf-8"))
        changed = [key for key in plan if plan[key] != old.get(key)]
        if changed:
            named = {"lessons": "the [lessons] settings", "base": "the base model", "documents": "soul.md or guidelines.md",
                     "own": "prompts.jsonl or examples.jsonl"}
            raise GraftLabError(f"{folder} was started with another version of {', '.join(named[k] for k in changed)}. "
                                "Use a new folder")
        return
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise GraftLabError(f"{folder} is not empty and holds no build")
    _replace(file, json.dumps(plan, indent=2) + "\n")


def _lessons(folder: Path, builder, told: str, texts: dict, own: dict, settings: dict, say) -> list[dict]:
    """Every lesson. Once lessons.jsonl is there it is taken as it stands, so a person can change it."""
    file = folder / LESSONS
    if file.exists():
        return _checked(_rows(file))
    if not (folder / PROMPTS).exists():
        _write(folder / PROMPTS, _prompts(builder, texts, own, settings, say))
    prompts, partial = _rows(folder / PROMPTS), file.with_suffix(".partial")
    limit = settings["max_tokens"]
    builder.fits(told, [x["prompt"] for x in prompts], limit)
    rows = _rows(partial) if partial.exists() else []
    for start in range(len(rows), len(prompts), AT_ONCE):
        chunk = prompts[start:start + AT_ONCE]
        answers = builder.reply([x["prompt"] for x in chunk], limit, told)
        new = [x | {"from": "documents", "answer": text, "complete": ended} for x, (text, ended) in zip(chunk, answers)]
        back = [x for x in new if x.get("held_back")]
        for x, (text, _) in zip(back, builder.reply([x["prompt"] for x in back], limit) if back else []):
            x["original"] = text
        rows += new
        _write(partial, rows)
        say(f"{len(rows)} of {len(prompts)} answers written")
    good = [x for x in rows if not is_degenerate(x["answer"])]
    if len(good) < len(rows):
        say(f"left out {len(rows) - len(good)} answers that were empty or stuck in a loop")
    good += [{"prompt": x["prompt"], "about": "examples.jsonl", "from": "you", "answer": x["answer"], "complete": True}
             for x in own["examples"]]
    _write(file, good)
    partial.unlink(missing_ok=True)
    return good


def _prompts(builder, texts: dict, own: dict, settings: dict, say) -> list[dict]:
    """The user's prompts, the everyday ones, and those the base model writes about each part of the documents."""
    asked = [(f"{name}.md, {kind}", ASK.format(part=part, count=settings["per_part"], kind=says))
             for name, text in texts.items() for part in parts(text) for kind, says in KINDS.items()]
    say(f"asking the base model for messages about {len(asked) // len(KINDS)} parts of the documents")
    replies = []
    for start in range(0, len(asked), AT_ONCE):
        replies += builder.reply([ask for _, ask in asked[start:start + AT_ONCE]], 60 * settings["per_part"])
        say(f"{len(replies)} of {len(asked)} requests for messages answered")
    rows = [{"prompt": x["prompt"], "about": "prompts.jsonl"} for x in own["prompts"]]
    rows += [{"prompt": p, "about": "everyday"} for p in EVERYDAY]
    rows += [{"prompt": m, "about": about} for (about, _), (text, _) in zip(asked, replies)
             for m in messages(text, settings["per_part"])]
    seen, out = {plain(x["prompt"]) for x in own["examples"]}, []   # an answer of the user's own comes first
    for row in rows:
        if plain(row["prompt"]) not in seen:
            seen.add(plain(row["prompt"]))
            out.append(row)
    for i in random.Random(settings["seed"]).sample(range(len(out)), min(max(1, len(out) // 10), MOST_HELD)):
        out[i]["held_back"] = True
    return out


def _checked(rows: list) -> list[dict]:
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "answer")) \
                or row.get("from") not in ("documents", "you") or not isinstance(row.get("complete"), bool) \
                or row.get("held_back") and not isinstance(row.get("original"), str):
            raise GraftLabError(f"{LESSONS}, item {number}: needs a prompt, an answer, complete (true or false) and from "
                                "(\"documents\", or \"you\" for an answer you wrote)")
        if row["from"] == "you":   # the held-back ones compare with what the base model said, so this one is for training
            row.pop("held_back", None)
    return rows


def _operation(cfg, name, base, built, tensors, hashes, size, rows, report, broken, libraries) -> dict:
    changed = sum(dtypes.count_changed(t.dtype, bytes(base[n].data), bytes(t.data)) for n, t in tensors.items())
    held, mine = sum(bool(x.get("held_back")) for x in rows), sum(x["from"] == "you" for x in rows)
    options, words = cfg["train"], ", ".join(f"{n} ({h[:12]})" for n, h in hashes.items())
    distances = f"{report['distance_before']:.4f} to {report['distance_after']:.4f}"
    steps = [
        ("Read the documents", f"Two documents say what the model should be: {words}. Together they take {size} tokens.",
         {"sha256": hashes}),
        ("Write lessons", f"The base model was told the documents and answered {len(rows) - mine} prompts, most of which it "
                          f"wrote itself. {held} were held back. {mine} more answers were written by a person.",
         {"settings": cfg["lessons"], "lessons": canonical.digest(rows)}),
        ("Train", f"Taught the base model to give those answers without being told the documents: {report['matrices']} "
                  f"matrices, {report['steps']} steps, rank {options['rank']}, learning rate {options['learning_rate']:g}, "
                  f"{options['epochs']} epochs.", {"settings": options, "tools": libraries}),
        ("Compare", f"On the held-back prompts, the distance from the base model with its documents went from {distances}. "
                    f"Empty or looping replies went from {broken['original']} to {broken['built']} of {held}.",
         {"distance_before": report["distance_before"], "distance_after": report["distance_after"], "broken": broken})]
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return cards.from_text(json.dumps({
        "format": cards.FORMAT, "name": name, "goal": "answer as its soul document and guidelines say, without being told them",
        "base": {"name": cfg["model"]["base"], "hash": base.state_hash, "parameters": base.parameters},
        "result": {"hash": built.state_hash, "changed_fraction": changed / base.parameters},
        "changes": cards.changes([{"op": "replace", "tensor": n} for n in tensors]),
        "procedure": [{"action": a, "summary": s, "time": now, "details": d} for a, s, d in steps],
        "reasons": [f"{UNTESTED}.", "It was not taken through GraftLab's gate."],
        "limits": ["Nothing here measured how well the model follows its documents. The distance only says how close it came "
                   "to the base model reading them, which may itself not follow them.",
                   "Its other skills were not compared with the base model's.",
                   "Its lessons were single messages in a chat, with no system prompt."],
        "undo": "Go back to the base model. The build wrote a new copy and left the base weights as they were."}))


# Files

def _rows(file: Path) -> list:
    rows = []
    for number, line in enumerate(file.read_text(encoding="utf-8-sig").split("\n"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as error:
                raise GraftLabError(f"{file.name}, line {number}: not JSON ({error})") from None
    return rows


def _write(file: Path, rows: Sequence[dict]) -> None:
    _replace(file, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _replace(file: Path, text: str) -> None:
    """Under a temporary name first, so a stop never leaves half a file."""
    temporary = file.with_name(file.name + ".new")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(file)

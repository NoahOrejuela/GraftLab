"""Command line: python3 -m graftlab build | card | compact | demo | loop | remove | teach | trial | verify"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

from . import bench, cards, checkpoint, config
from .autopilot import run_autopilot
from .building import run_build
from .compact import carried, choose, compact, read_scores
from .errors import GraftLabError
from .export import LEDGER, export
from .export import verify as verify_export
from .harness import Run
from .ledger import Ledger
from .looping import run_looping
from .removal import run_removal
from .teaching import run_teaching
from .trial import run_trial


def main() -> int:
    parser = argparse.ArgumentParser(prog="graftlab", description="A small model neurosurgery suite.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="make your own model from a base model, a soul.md and a guidelines.md")
    build.add_argument("settings", type=Path, help="a build file, like build.example.toml")
    build.add_argument("model", type=Path, help="the base model's folder")
    build.add_argument("documents", type=Path, help="a folder with soul.md and guidelines.md, and if you like prompts.jsonl "
                                                    "and examples.jsonl")
    build.add_argument("folder", type=Path, help="a folder for the lessons and the model; an unfinished build in it goes on")
    build.add_argument("--writer", type=Path, help="the folder of a larger model that writes the lessons; the base model "
                                                   "writes its own if left out")
    build.add_argument("--lessons-only", action="store_true", help="stop when the lessons are written, so you can read them")
    small = commands.add_parser("compact", help="leave out the experts of a GGUF model that your kind of work uses least")
    small.add_argument("model", type=Path, help="the GGUF file that holds the experts; the first one, if there are more")
    small.add_argument("target", type=Path, help="the new GGUF file")
    small.add_argument("keep", type=int, help="how many experts to keep in each layer")
    small.add_argument("scores", type=Path, nargs="+", help="what each expert contributes, as tools/expert-probe writes it")
    small.add_argument("--weight", action="append", default=[], metavar="KIND=NUMBER",
                       help="how much a kind of text counts; 1 for each if none is given")
    small.add_argument("--protect", action="append", default=[], metavar="KIND=SHARE",
                       help="keep this kind's busiest experts first, until they do this share of its work")
    demo = commands.add_parser("demo", help="plant a fault in a tiny model, then find and repair it")
    demo.add_argument("folder", type=Path, help="a new folder for the model, the run and the export")
    demo.add_argument("--kind", choices=bench.KINDS, default="planted")
    demo.add_argument("--seed", type=int, default=0)
    loop = commands.add_parser("loop", help="run some of a model's layers more than once, where that helps a task")
    loop.add_argument("task", type=Path, help="a task file with a [loop] section")
    loop.add_argument("model", type=Path, help="a model folder")
    loop.add_argument("items", type=Path, help="a folder with task.jsonl, kl.jsonl and one file per protected behavior")
    loop.add_argument("folder", type=Path, help="a new folder for the closed loop, the run and the export")
    remove = commands.add_parser("remove", help="find and remove the direction behind a behavior")
    remove.add_argument("task", type=Path, help="a task file with a [removal] section")
    remove.add_argument("model", type=Path, help="a model folder")
    remove.add_argument("items", type=Path, help="a folder with task.jsonl, contrast.jsonl, kl.jsonl and one file per "
                                                 "protected behavior")
    remove.add_argument("folder", type=Path, help="a new folder for the run and the export")
    teach = commands.add_parser("teach", help="train a model on answers you know are right, and keep the rest as it was")
    teach.add_argument("task", type=Path, help="a task file with a [teach] section")
    teach.add_argument("model", type=Path, help="a model folder")
    teach.add_argument("items", type=Path, help="a folder with task.jsonl, lessons.jsonl, kl.jsonl and one file per "
                                                "protected behavior")
    teach.add_argument("folder", type=Path, help="a folder for the run and the export; an unfinished run in it goes on")
    trial = commands.add_parser("trial", help="try a real model, then damage and repair a copy")
    trial.add_argument("model", type=Path, help="a downloaded Hugging Face model folder")
    trial.add_argument("folder", type=Path, help="a new folder for the report, the damaged copy and the run")
    trial.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    trial.add_argument("--check-only", action="store_true", help="stop after load, edit and undo")
    trial.add_argument("--quick", action="store_true", help="fewer questions")
    trial.add_argument("--seed", type=int, default=0)
    check = commands.add_parser("verify", help="check a run, or an exported model against the ledger that came with it")
    check.add_argument("path", type=Path, help="a run folder or an exported model's folder")
    check.add_argument("--head", help="the last record's hash, if you kept it")
    card = commands.add_parser("card", help="write a model card and an operation card from a run or an operation file")
    card.add_argument("source", help="a run folder, an operation file (JSON), or - to read one from a pipe")
    card.add_argument("folder", type=Path, help="where to write the cards, such as the model's folder")
    card.add_argument("--name", help="which of the run's exports to describe; the newest if left out")
    card.add_argument("--earlier", type=Path, help="the operation file of the base model, if it was operated on before")
    card.add_argument("--replace", action="store_true", help="overwrite cards that are already there")
    args = parser.parse_args()
    try:
        return COMMANDS[args.command](args)
    except (GraftLabError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _tell(line: str) -> None:
    print(line, flush=True)


def _build(args) -> int:
    result = run_build(config.load_build(args.settings), args.model, args.documents, args.folder, args.writer,
                       args.lessons_only, _tell)
    print(result["end"])
    if "model" in result:
        print(f"written to {result['model']}")
    return 0


def _compact(args) -> int:
    scores = read_scores(*args.scores)
    protect = _numbers(args.protect)
    kept = choose(scores, _numbers(args.weight) or dict.fromkeys(scores, 1.0), args.keep, protect)
    done = compact(args.model, args.target, kept, _tell)
    for kind, share in carried(scores, kept).items():
        print(f"{kind}: the kept experts did {share:.1%} of the work")
    print(json.dumps(done))
    return 0


def _numbers(pairs: list[str]) -> dict[str, float]:
    try:
        return {kind: float(number) for kind, number in (pair.rsplit("=", 1) for pair in pairs)}
    except ValueError:
        raise GraftLabError("write --weight and --protect as KIND=NUMBER") from None


def _demo(args) -> int:
    args.folder.mkdir(parents=True)
    weights, planted = bench.model(args.kind, args.seed)
    checkpoint.save(weights, args.folder / "model.safetensors")
    run = Run.create(args.folder / "run", bench.task(), args.folder / "model.safetensors", bench.items(seed=args.seed))
    with closing(run):
        print(f"{args.kind} model with {len(planted)} faulty units")
        print(run_autopilot(run, _tell)["end"])
        if run.kept():
            print(f"exported to {export(run, args.folder / 'models')}")
    return 0


def _loop(args) -> int:
    return _finish(args, *run_looping(config.load(args.task), args.model, _sources(args.items), args.folder, _tell))


def _remove(args) -> int:
    run = Run.create(args.folder / "run", config.load(args.task), args.model, _sources(args.items))
    return _finish(args, run, run_removal)


def _teach(args) -> int:
    folder = args.folder / "run"
    if (folder / "ledger.sqlite").exists():   # the task file and the items are those the run started with
        run = Run(folder, base_path=args.model)
    else:
        run = Run.create(folder, config.load(args.task), args.model, _sources(args.items))
    return _finish(args, run, run_teaching)


def _finish(args, run: Run, result) -> int:
    """Carry out a procedure if it has not run yet, say how it ended, and export what it leaves."""
    with closing(run):
        if callable(result):
            result = result(run, _tell)
        print(result["end"])
        if "edit" in result:   # also when it was turned down: the tag then says so
            print(f"exported to {export(run, args.folder / 'models', result['edit'])}")
    return 0


def _sources(folder: Path) -> dict[str, list[dict]]:
    return {file.stem: [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
            for file in sorted(folder.glob("*.jsonl"))}


def _trial(args) -> int:
    done = run_trial(args.model, args.folder, args.device, args.quick, args.check_only, args.seed, _tell)
    print(f"report: {args.folder / 'report.txt'}")
    return 0 if done else 1


def _verify(args) -> int:
    if (args.path / LEDGER).exists():
        if args.head:
            raise GraftLabError("--head goes with a run folder; an exported model names the head itself")
        record = verify_export(args.path)
        print(f"{record['body']['name']}: {record['body']['status']}. The weights, the status and {record['id'][1:]} records "
              f"agree. Head: {record['hash']}")
        return 0
    path = args.path / "ledger.sqlite"
    if not path.exists():
        raise GraftLabError(f"there is no run and no exported model in {args.path}")
    with closing(Ledger(path)) as ledger:
        print(f"{ledger.verify(args.head)} records intact. Head: {ledger.head()}")
    return 0


def _card(args) -> int:
    cards.write(args.folder, _operation(args), args.replace)
    print(f"wrote {cards.MODEL_CARD}, {cards.OPERATION_CARD} and {cards.OPERATION} in {args.folder}")
    return 0


def _operation(args) -> dict:
    path = Path(args.source) / "ledger.sqlite"
    if args.source != "-" and Path(args.source).is_dir():
        if not path.exists():
            raise GraftLabError(f"there is no run in {args.source}")
        with closing(Ledger(path)) as ledger:
            ledger.verify()
            operation = cards.from_ledger(ledger, args.name)
    elif args.name:
        raise GraftLabError("--name goes with a run folder; an operation file has its own name")
    else:
        text = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
        operation = cards.from_text(text)
    if args.earlier:
        operation = cards.with_earlier(operation, json.loads(args.earlier.read_text(encoding="utf-8")))
    return operation


COMMANDS = {"build": _build, "card": _card, "compact": _compact, "demo": _demo, "loop": _loop, "remove": _remove,
            "teach": _teach, "trial": _trial, "verify": _verify}

if __name__ == "__main__":
    sys.exit(main())

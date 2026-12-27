"""Command line: python3 -m graftlab card | demo | loop | remove | teach | trial | verify"""

import argparse
import json
import sys
from pathlib import Path

from . import bench, cards, checkpoint, config
from .autopilot import run_autopilot
from .errors import GraftLabError
from .export import export
from .harness import Run
from .ledger import Ledger
from .looping import run_looping
from .removal import run_removal
from .teaching import run_teaching
from .trial import run_trial


def main() -> int:
    parser = argparse.ArgumentParser(prog="graftlab", description="A small model neurosurgery suite.")
    commands = parser.add_subparsers(dest="command", required=True)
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
    check = commands.add_parser("verify", help="check a run's ledger for changed or missing records")
    check.add_argument("run", type=Path)
    check.add_argument("--head", help="the last record's hash, if you kept it")
    card = commands.add_parser("card", help="write a model card and an operation card from a run or an operation file")
    card.add_argument("source", help="a run folder, an operation file (JSON), or - to read one from a pipe")
    card.add_argument("folder", type=Path, help="where to write the cards, such as the model's folder")
    card.add_argument("--name", help="which of the run's exports to describe; the newest if left out")
    card.add_argument("--earlier", type=Path, help="the operation file of the base model, if it was operated on before")
    card.add_argument("--replace", action="store_true", help="overwrite cards that are already there")
    args = parser.parse_args()

    def tell(line: str) -> None:
        print(line, flush=True)

    try:
        if args.command == "verify":
            path = args.run / "ledger.sqlite"
            if not path.exists():
                raise GraftLabError(f"there is no run in {args.run}")
            ledger = Ledger(path)
            print(f"{ledger.verify(args.head)} records intact. Head: {ledger.head()}")
            return 0
        if args.command == "card":
            cards.write(args.folder, _operation(args), args.replace)
            print(f"wrote {cards.MODEL_CARD}, {cards.OPERATION_CARD} and {cards.OPERATION} in {args.folder}")
            return 0
        if args.command in ("loop", "remove", "teach"):
            going_on = args.command == "teach" and (args.folder / "run" / "ledger.sqlite").exists()
            sources = {} if going_on else {
                file.stem: [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
                for file in sorted(args.items.glob("*.jsonl"))}
            if args.command == "loop":
                run, result = run_looping(config.load(args.task), args.model, sources, args.folder, tell)
            else:
                run = Run(args.folder / "run") if going_on else \
                    Run.create(args.folder / "run", config.load(args.task), args.model, sources)
                result = (run_removal if args.command == "remove" else run_teaching)(run, tell)
            print(result["end"])
            if "edit" in result:   # also when it was turned down: the tag then says so
                print(f"exported to {export(run, args.folder / 'models', result['edit'])}")
            return 0
        if args.command == "trial":
            done = run_trial(args.model, args.folder, args.device, args.quick, args.check_only, args.seed,
                             tell)
            print(f"report: {args.folder / 'report.txt'}")
            return 0 if done else 1
        args.folder.mkdir(parents=True)
        weights, planted = bench.model(args.kind, args.seed)
        checkpoint.save(weights, args.folder / "model.safetensors")
        run = Run.create(args.folder / "run", bench.task(), args.folder / "model.safetensors", bench.items(seed=args.seed))
        print(f"{args.kind} model with {len(planted)} faulty units")
        print(run_autopilot(run, print)["end"])
        if run.kept():
            print(f"exported to {export(run, args.folder / 'models')}")
        return 0
    except (GraftLabError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _operation(args) -> dict:
    path = Path(args.source) / "ledger.sqlite"
    if args.source != "-" and Path(args.source).is_dir():
        if not path.exists():
            raise GraftLabError(f"there is no run in {args.source}")
        ledger = Ledger(path)
        ledger.verify()
        operation = cards.from_ledger(ledger, args.name)
        ledger.close()
    elif args.name:
        raise GraftLabError("--name goes with a run folder; an operation file has its own name")
    else:
        text = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
        operation = cards.from_text(text)
    if args.earlier:
        operation = cards.with_earlier(operation, json.loads(args.earlier.read_text(encoding="utf-8")))
    return operation


sys.exit(main())

"""Command line: python3 -m graftlab demo | remove | trial | verify"""

import argparse
import json
import sys
from pathlib import Path

from . import bench, checkpoint, config
from .autopilot import run_autopilot
from .errors import GraftLabError
from .export import export
from .harness import Run
from .ledger import Ledger
from .removal import run_removal
from .trial import run_trial


def main() -> int:
    parser = argparse.ArgumentParser(prog="graftlab", description="A small model neurosurgery suite.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="plant a fault in a tiny model, then find and repair it")
    demo.add_argument("folder", type=Path, help="a new folder for the model, the run and the export")
    demo.add_argument("--kind", choices=bench.KINDS, default="planted")
    demo.add_argument("--seed", type=int, default=0)
    remove = commands.add_parser("remove", help="find and remove the direction behind a behavior")
    remove.add_argument("task", type=Path, help="a task file with a [removal] section")
    remove.add_argument("model", type=Path, help="a model folder")
    remove.add_argument("items", type=Path, help="a folder with task.jsonl, contrast.jsonl, kl.jsonl and one file per "
                                                 "protected behavior")
    remove.add_argument("folder", type=Path, help="a new folder for the run and the export")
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
    args = parser.parse_args()
    try:
        if args.command == "verify":
            path = args.run / "ledger.sqlite"
            if not path.exists():
                raise GraftLabError(f"there is no run in {args.run}")
            ledger = Ledger(path)
            print(f"{ledger.verify(args.head)} records intact. Head: {ledger.head()}")
            return 0
        if args.command == "remove":
            sources = {file.stem: [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]
                       for file in sorted(args.items.glob("*.jsonl"))}
            run = Run.create(args.folder / "run", config.load(args.task), args.model, sources)
            result = run_removal(run, lambda line: print(line, flush=True))
            print(result["end"])
            if "edit" in result:   # also when it was turned down: the tag then says so
                print(f"exported to {export(run, args.folder / 'models', result['edit'])}")
            return 0
        if args.command == "trial":
            done = run_trial(args.model, args.folder, args.device, args.quick, args.check_only, args.seed,
                             lambda line: print(line, flush=True))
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


sys.exit(main())

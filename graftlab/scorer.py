"""Score an edit in a separate process that owns the hidden items.

The harness sends a base model hash and an op list, never a model. The scorer rebuilds the edited model from the base
file, so a score is always for the saved edit and not for whatever is in someone's memory. It answers with totals only.
Give it its own system user and nobody else can read the items; `isolated` in each answer says whether that was done.
"""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from . import __version__, adapters, canonical, checkpoint, edits, scoring, splits
from .edits import Artifacts, UnitRule
from .errors import GraftLabError

PACKAGE = Path(__file__).resolve().parent.parent
START = "import sys; sys.path.insert(0, sys.argv[1]); from graftlab.scorer import main; main()"


class Scorer:
    """The harness side: starts one scorer process per request."""

    def __init__(self, folder: Path, user: int | None = None):
        self.folder, self.user = Path(folder), user

    def install(self, pools: dict[str, list[dict]]) -> None:
        """Hand the item pools to the scorer. Only its user can open the folder afterwards."""
        self.folder.mkdir(mode=0o700)
        (self.folder / "cache").mkdir(mode=0o700)
        for name, items in pools.items():
            path = self.folder / f"{name}.jsonl"
            path.write_bytes(splits.encode(items))
            path.chmod(0o400)
        if self.user is not None:
            for path in (*self.folder.iterdir(), self.folder):
                os.chown(path, self.user, self.user)

    def score(self, **request) -> dict:
        account = {} if self.user is None else {"user": self.user, "group": self.user, "extra_groups": []}
        done = subprocess.run([sys.executable, "-I", "-B", "-c", START, str(PACKAGE)], cwd="/", env={}, text=True,
                              input=json.dumps(request | {"folder": str(self.folder.resolve())}),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **account)
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            raise GraftLabError(f"the scorer stopped with exit status {done.returncode} and no answer") from None
        if "error" in answer:
            raise GraftLabError(f"the scorer failed: {answer['error']}")
        separate = self.user is not None and self.user != os.getuid()
        return answer | {"env": answer["env"] | {"isolated": separate}}


def main() -> None:
    """The scorer side: one JSON request on stdin, one JSON answer on stdout."""
    out, sys.stdout = sys.stdout, sys.stderr   # nothing a model adapter prints can reach the harness
    request = json.load(sys.stdin)
    try:
        answer = _score(request)
    except Exception as error:   # the message could quote a hidden item, so only our own errors are passed on
        with open(Path(request["folder"]) / "errors.log", "a") as log:
            traceback.print_exc(file=log)
        answer = {"error": str(error) if isinstance(error, GraftLabError) else type(error).__name__}
    json.dump(answer, out)


def _score(request: dict) -> dict:
    folder = Path(request["folder"])
    base = checkpoint.load(request["base"])
    if base.state_hash != request["base_hash"]:
        raise GraftLabError("the base model file is not the one this run started from")
    ops = request["ops"]
    units = {kind: UnitRule(*rule) for kind, rule in request["units"].items()}
    edited = edits.build(base, ops, units, Artifacts(request["artifacts"])) if ops else base
    models = {"base": None, "edited": adapters.get(request["adapter"], edited)}

    def base_model():
        models["base"] = models["base"] or adapters.get(request["adapter"], base)
        return models["base"]

    generations, results = 0, {}
    for pool, sha in request["pools"].items():
        items = splits.read(folder, pool, sha)
        key = canonical.digest([request["base_hash"], request["adapter"], pool, sha])
        cached = folder / "cache" / f"{key}.json"
        if cached.exists():
            before = json.loads(cached.read_text())
        else:
            before = _marks(base_model(), items)
            generations += len(items)
            partial = cached.with_suffix(".partial")
            partial.write_text(json.dumps(before))
            partial.replace(cached)
        after = _marks(models["edited"], items)
        generations += len(items)
        results[pool] = {
            "n": len(items),
            "improved": sum(a[0] and not b[0] for a, b in zip(after, before)),
            "worsened": sum(b[0] and not a[0] for a, b in zip(after, before)),
            "flipped_text": sum(a[2] != b[2] for a, b in zip(after, before)),
            "base_correct": sum(b[0] for b in before), "edited_correct": sum(a[0] for a in after),
            "base_degenerate": sum(b[1] for b in before), "edited_degenerate": sum(a[1] for a in after)}
    divergence = {}
    for pool, sha in request["kl"].items():
        prompts = [item["prompt"] for item in splits.read(folder, pool, sha)]
        pairs = zip(base_model().logprobs(prompts), models["edited"].logprobs(prompts), strict=True)
        values = [scoring.kl(p, q) for p, q in pairs]
        divergence[pool] = {"n": len(values), "mean": sum(values) / len(values)}
    return {"state_hash": edited.state_hash, "pools": results, "kl": divergence, "generations": generations,
            "env": {"python": sys.version.split()[0], "platform": sys.platform, "graftlab": __version__,
                    "adapter": request["adapter"], "decode": "greedy", "batch_size": 1}}


def _marks(model, items: list[dict]) -> list[list]:
    """For each item: correct, degenerate, and a hash of the text to spot any flip."""
    texts = model.answers([item["prompt"] for item in items])
    if len(texts) != len(items):
        raise GraftLabError("the model did not answer every item")
    return [[scoring.is_correct(t, item["answer"]), scoring.is_degenerate(t), canonical.digest(t)]
            for t, item in zip(texts, items)]

"""Score an edit in a separate process that owns the hidden items.

The harness sends a base model hash and an op list, never a model. The scorer rebuilds the edited model from the base
file, so a score is always for the saved edit and not for whatever is in someone's memory. It answers with totals only.
Give it its own system user and nobody else can read the items; `isolated` in each answer says whether that was done.
"""

import json
import os
import site
import subprocess
import sys
import traceback
from array import array
from importlib import metadata
from pathlib import Path

from . import __version__, adapters, canonical, checkpoint, edits, scoring, splits
from .edits import Artifacts, UnitRule
from .errors import GraftLabError

PACKAGE = Path(__file__).resolve().parent.parent
PASSED_ON = ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
             "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION")
START = "import site, sys; sys.path.insert(0, sys.argv[1]); [site.addsitedir(p) for p in sys.argv[2:]]; " \
        "from graftlab.scorer import main; main()"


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
        done = subprocess.run([sys.executable, "-I", "-B", "-c", START, str(PACKAGE), *self._packages()], cwd="/",
                              env=self._env(), text=True, input=json.dumps(request | {"folder": str(self.folder.resolve())}),
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **account)
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            raise GraftLabError(f"the scorer stopped with exit status {done.returncode} and no answer") from None
        if "error" in answer:
            raise GraftLabError(f"the scorer failed: {answer['error']}")
        separate = self.user is not None and self.user != os.getuid()
        return answer | {"env": answer["env"] | {"isolated": separate}}

    def _packages(self) -> list[str]:
        """Where `pip install --user` put PyTorch, which -I hides. Not for a scorer with its own user: the driver could
        put code there that reads the hidden items."""
        return [site.getusersitepackages()] if self.user is None and site.ENABLE_USER_SITE else []

    def _env(self) -> dict[str, str]:
        """Little of the caller's environment, and no network use by model libraries."""
        kept = {name: os.environ[name] for name in PASSED_ON if name in os.environ}
        return kept | {"HOME": str(self.folder.resolve()), "HF_HUB_OFFLINE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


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
    ops, settings, source = request["ops"], request["eval"], checkpoint.folder_of(request["base"])
    units = {kind: UnitRule(*rule) for kind, rule in request["units"].items()}
    edited = edits.build(base, ops, units, Artifacts(request["artifacts"])) if ops else base
    items = {pool: splits.read(folder, pool, sha) for pool, sha in request["pools"].items()}
    prompts = {pool: [item["prompt"] for item in splits.read(folder, pool, sha)] for pool, sha in request["kl"].items()}

    # One model at a time: everything the base must answer first, then the edited model, so memory holds one copy.
    # An answer of the base holds only for the library versions that gave it: a run may go on after an upgrade.
    setup = [request["base_hash"], settings, __version__, _installed()]
    cache = {pool: folder / "cache" / f"{canonical.digest([*setup, pool, sha])}.json"
             for pool, sha in request["pools"].items()}
    fresh = [pool for pool in items if not cache[pool].exists()]
    generations = sum(len(items[pool]) for pool in [*items, *fresh])
    expected = {}
    if fresh or prompts:
        model = adapters.get(settings["adapter"], base, source, settings)
        for pool in fresh:
            partial = cache[pool].with_suffix(".partial")
            partial.write_text(json.dumps(_marks(model, items[pool])))
            partial.replace(cache[pool])
        expected = {pool: [array("d", row) for row in model.logprobs(rows)] for pool, rows in prompts.items()}
        model.close()
    model = adapters.get(settings["adapter"], edited, source, settings)
    results = {}
    for pool, rows in items.items():
        before, after = json.loads(cache[pool].read_text()), _marks(model, rows)
        results[pool] = {
            "n": len(rows),
            "improved": sum(a[0] and not b[0] for a, b in zip(after, before)),
            "worsened": sum(b[0] and not a[0] for a, b in zip(after, before)),
            "flipped_text": sum(a[2] != b[2] for a, b in zip(after, before)),
            "base_correct": sum(b[0] for b in before), "edited_correct": sum(a[0] for a in after),
            "base_degenerate": sum(b[1] for b in before), "edited_degenerate": sum(a[1] for a in after)}
    divergence = {}
    for pool, rows in prompts.items():
        values = [scoring.kl(p, q) for p, q in zip(expected[pool], model.logprobs(rows), strict=True)]
        divergence[pool] = {"n": len(values), "mean": sum(values) / len(values)}
    return {"state_hash": edited.state_hash, "pools": results, "kl": divergence, "generations": generations,
            "env": {"python": sys.version.split()[0], "platform": sys.platform, "graftlab": __version__,
                    **settings, **_libraries()}}


def _installed() -> dict:
    found = {}
    for name in ("torch", "transformers"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def _libraries() -> dict:
    """Versions and device of whatever the adapter loaded, since they can change an answer."""
    found = {name: sys.modules[name].__version__ for name in ("torch", "transformers") if name in sys.modules}
    if "torch" in found and sys.modules["torch"].cuda.is_available():
        cuda = sys.modules["torch"].cuda
        found |= {"gpu": cuda.get_device_name(), "gpu_peak_gib": round(cuda.max_memory_reserved() / 2 ** 30, 1)}
    return found


def _marks(model, items: list[dict]) -> list[list]:
    """For each item: correct, degenerate, and a hash of the text to spot any flip."""
    texts = model.answers([item["prompt"] for item in items])
    if len(texts) != len(items):
        raise GraftLabError("the model did not answer every item")
    return [[scoring.is_right(t, item), scoring.is_degenerate(t), canonical.digest(t)]
            for t, item in zip(texts, items)]

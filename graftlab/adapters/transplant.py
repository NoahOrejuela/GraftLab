"""Take neurons out of a larger model and plant them in a smaller one of the same family.

The two models have different widths, so a neuron cannot be copied as it is. Both models read the same texts, and two
maps are fitted on what they hold at each token: one from the small model's states to the large one's, for what a neuron
reads, and one back, for what it writes. No map sees an answer key. A neuron goes through them and keeps its own
pattern, and it takes the place of one of the small model's least used neurons.

A planted neuron has no router in front of it. Its strength is the one at which it comes closest to what it did in the
donor, where most tokens never reached it.

Two comparisons say what a gain is owed to. One does the same with scrambled neurons: the same numbers in another order, each writing with the energy of the
neuron it was made from, and picked the same way. What they reach as well is not owed to what the donor knows, but to having many neurons to pick from. The other plants
the donor's own neurons for the task, those that write most where answers are written, without asking which of them help.
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from ..checkpoint import Tensor, Weights
from ..errors import GraftLabError
from .donor import Donor, Neurons, fire
from .lora import Course, Trainee, fit, libraries, line, rounded, stored  # noqa: F401

RIDGES = (1e-3, 1e-2, 1e-1)   # strengths of the pull toward zero to choose from, as a share of the mean variance
CHECKED = 8                   # one text in this many is kept out of the maps, to see how well they carry over
OTHERS = 1000                 # tokens outside the answers on which a neuron's firing is compared as well
ROWS = 8                      # texts run together while slopes are worked out, which takes memory
PARTS = ("gate", "up", "down")
KINDS = ("scrambled", "role", "real")   # the last one is the transplant, the others are what it is compared with


@dataclass
class Graft:
    """Neurons for one layer of the small model. `gate`, `up` and `down` hold one neuron per row."""
    slots: torch.Tensor   # the neurons they replace
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


@dataclass
class Found:
    """Candidates from one donor layer, already in the small model's terms, best first."""
    layer: int
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    score: torch.Tensor     # the estimated fall in the lessons' loss, or for `role` how much more it writes in answers
    match: torch.Tensor     # how closely it fires as it did in the donor, as a correlation
    origin: list            # donor layer, expert, neuron


class Reading:
    """What the small model held at each token, and which way would lower the loss on the lessons."""

    def __init__(self, model: Trainee, lessons: Sequence[tuple[list[int], int]], others: Sequence[list[int]], seed: int):
        texts = [tokens for tokens, _ in lessons] + list(others)
        order = random.Random(seed).sample(range(len(texts)), len(texts))
        self.texts = [texts[i] for i in order]
        starts = [lessons[i][1] if i < len(lessons) else None for i in order]
        seen, kept, text_of, useful = set(), [], [], []
        flat = 0
        for t, tokens in enumerate(self.texts):
            for at in range(len(tokens)):   # a start that two texts share, such as the chat template, counts once
                start = hash(tuple(tokens[:at + 1]))
                if at and start not in seen:
                    seen.add(start)
                    kept.append(flat + at)
                    text_of.append(t)
                    useful.append(starts[t] is not None and at >= starts[t] - 1)
            flat += len(tokens)
        self.kept, self.checked = torch.tensor(kept), torch.tensor(text_of) % CHECKED == 0
        self.useful = torch.tensor(useful)   # where an answer is being written
        self.layers = mlps(model)
        self.reads, self.after = ([torch.empty(len(kept), width(model), dtype=torch.bfloat16) for _ in self.layers]
                                  for _ in range(2))
        self.slopes = [torch.zeros(int(self.useful.sum()), width(model)) for _ in self.layers]   # a row per useful token
        row_of, useful_row = torch.full((flat,), -1), self.useful.cumsum(0) - 1
        row_of[self.kept] = torch.arange(len(kept))
        offsets = torch.tensor([0, *(len(t) for t in self.texts)]).cumsum(0)
        caught = {}

        def read(layer):
            def hook(_module, inputs):
                caught["reads", layer] = inputs[0]
            return hook

        def write(layer):
            def hook(_module, _inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                if torch.is_grad_enabled():
                    if not state.requires_grad:
                        state.requires_grad_()
                    state.retain_grad()
                caught["after", layer] = state
            return hook

        hooks = [h for i, (layer, mlp) in enumerate(self.layers)
                 for h in (mlp.register_forward_pre_hook(read(i)), layer.register_forward_hook(write(i)))]
        by_size = sorted(range(len(self.texts)), key=lambda t: (starts[t] is None, len(self.texts[t])))
        try:
            for at in range(0, len(by_size), ROWS):
                rows = by_size[at:at + ROWS]
                longest = max(len(self.texts[t]) for t in rows)
                filled = torch.tensor([self.texts[t] + [model.ends[0]] * (longest - len(self.texts[t])) for t in rows])
                real = torch.arange(longest)[None] < torch.tensor([len(self.texts[t]) for t in rows])[:, None]
                places = torch.cat([torch.arange(offsets[t], offsets[t + 1]) for t in rows])
                asked = [(r, i) for r, t in enumerate(rows) if starts[t] is not None
                         for i in range(starts[t], len(self.texts[t]))]
                with torch.set_grad_enabled(bool(asked)):   # a text without an answer needs no slopes, and far less memory
                    last = model.model.model(input_ids=filled.to(model.device), use_cache=False).last_hidden_state
                    if asked:
                        r, i = torch.tensor(asked).T
                        logits = model.model.get_output_embeddings()(last[r, i - 1]).float()
                        torch.nn.functional.cross_entropy(logits, filled[r, i].to(model.device), reduction="sum").backward()
                row = row_of[places]
                mine, row = row >= 0, row[row >= 0]
                helps = self.useful[row]
                for i in range(len(self.layers)):
                    after = caught["after", i]
                    self.reads[i][row] = caught["reads", i].detach()[real][mine].cpu().to(torch.bfloat16)
                    self.after[i][row] = after.detach()[real][mine].cpu().to(torch.bfloat16)
                    if after.grad is not None:
                        self.slopes[i][useful_row[row[helps]]] = after.grad[real][mine][helps].cpu().float()
                        after.grad = None
                last = logits = after = None   # or the next batch is worked out while this one is still held
                caught.clear()
        finally:
            for hook in hooks:
                hook.remove()


def mlps(model: Trainee) -> list[tuple[torch.nn.Module, torch.nn.Module]]:
    layers = model.model.get_submodule(home(model.model)).children()
    return [(layer, layer.mlp) for layer in layers]


def home(model) -> str:
    """The name of the list of layers, which is also how the checkpoint names them."""
    found = [name for name, module in model.named_modules() if name.endswith("layers") and "visual" not in name
             and isinstance(module, torch.nn.ModuleList) and all(hasattr(m, "mlp") for m in module)]
    if len(found) != 1:
        raise GraftLabError("neurons can only be planted in a model with one stack of layers that each have an MLP")
    return found[0]


def width(model: Trainee) -> int:
    return model.model.config.get_text_config().hidden_size


def ridge(x: torch.Tensor, y: torch.Tensor, checked: torch.Tensor, center: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The linear map from x to y (one row per token), and the share of each y dimension's spread it explains elsewhere.

    The pull toward zero is the one of RIDGES that carries over best to the tokens held out.
    """
    x, y = x.float(), y.float()
    if center:
        x, y = x - x[~checked].mean(0), y - y[~checked].mean(0)
    fit, test = ~checked, checked
    square, cross = x[fit].T @ x[fit], x[fit].T @ y[fit]
    size, spread = square.diagonal().mean(), y[test].square().sum(0)
    best = None
    for share in RIDGES:
        lower = torch.linalg.cholesky(square + share * size * torch.eye(len(square)))
        solved = torch.cholesky_solve(cross, lower)
        left = (y[test] - x[test] @ solved).square().sum(0)
        if best is None or left.sum() < best[1].sum():
            best = solved, left
    return best[0], 1 - best[1] / spread.clamp(min=1e-9)


def search(donor: Donor, seen: Reading, most: int, seed: int, saved: Path, say: Callable[[str], None] = lambda _: None,
           ) -> tuple[dict[str, list[Found]], list[dict]]:
    """Read every donor layer once. Returns the best candidates of each kind, and how well each layer fits.

    A donor layer speaks to the layer at the same relative depth. Choosing by fit instead sent half of a 35B's layers to
    one layer of a 0.8B, though most fitted others nearly as well. Each layer's result is kept in the folder `saved`, and a
    call with the same arguments only has to run the donor through the layers that are done.
    """
    pick = torch.Generator().manual_seed(seed)
    useful = seen.useful.nonzero()[:, 0]
    rest = (~seen.useful).nonzero()[:, 0]
    rest = rest[torch.randperm(len(rest), generator=pick)[:OTHERS]].sort().values
    rows = torch.cat([useful, rest])   # the slopes belong to the first of these
    found, fits = {kind: [] for kind in KINDS}, []
    for layer in donor.run(seen.texts):
        file = saved / f"layer-{layer.number}.pt"
        if file.exists():
            fit_, kept = torch.load(file, weights_only=True)
            fits.append(fit_)
            for kind, parts in kept.items():
                found[kind].append(Found(*parts))
            continue
        with torch.inference_mode():
            number = round(layer.number * (len(seen.after) - 1) / max(1, donor.layers - 1))
            back, explained = ridge(layer.after[seen.kept], seen.after[number], seen.checked, center=True)
            heard = float(explained.mean())
            there, read = ridge(seen.reads[number], layer.reads[seen.kept], seen.checked, center=False)
            fits.append({"donor_layer": layer.number, "layer": number, "writes": heard, "reads": float(read.mean())})
            place = torch.full((len(layer.reads),), -1)
            place[seen.kept[rows]] = torch.arange(len(rows))
            # Mapping what the small model holds once is the same as mapping every neuron, and far less work
            reads, slopes = seen.reads[number][rows].float() @ there, seen.slopes[number] @ back.T
            lengths, loud = back @ back.T, layer.after[seen.kept].float().square().sum(1).mean()
            judged = {kind: [] for kind in found}
            for group, tokens, share in layer.groups():
                at = place[tokens]
                tokens, share, at = tokens[at >= 0], share[at >= 0], at[at >= 0]
                if not (at < len(useful)).any():
                    continue   # no answer ever reached this expert
                did = torch.zeros(len(rows), len(group.gate))
                did[at] = fire(group, layer.reads[tokens]).float() * share[:, None]
                row, energy = _judge(group, did, reads, slopes, lengths)
                judged["real"].append((group.expert, *row))
                mixed = _version(group, "scrambled", layer.number, seed)
                judged["scrambled"].append((group.expert, *_judge(mixed, did, reads, slopes, lengths, energy)[0]))
                busy = did.square() * group.down.float().square().sum(1)   # how much more it writes where answers are written
                role = (busy[:len(useful)].mean(0) - busy[len(useful):].mean(0)) / loud
                judged["role"].append((group.expert, *row[:2], role))
            for kind, rows_ in judged.items():
                if rows_:
                    found[kind].append(_best(donor, layer.number, number, kind, seed, rows_, there, back, most))
        kept = {kind: [getattr(found[kind][-1], f.name) for f in fields(Found)] for kind in KINDS if judged[kind]}
        torch.save([fits[-1], kept], file.with_suffix(".partial"))
        file.with_suffix(".partial").replace(file)
        say(f"donor layer {layer.number} explains {heard:.0%} of the states of layer {number}"
            + "".join(f"; best {kind} effect {float(found[kind][-1].score[0]):.2f}" for kind in ("real", "scrambled")
                      if judged[kind]))
    return found, fits


def _judge(neurons: Neurons, did: torch.Tensor, reads: torch.Tensor, slopes: torch.Tensor, lengths: torch.Tensor,
           energy: torch.Tensor | None = None) -> tuple[tuple, torch.Tensor]:
    """For each neuron its strength, how closely it fires as the donor's did, and what it would do to the lessons' loss.

    Without `energy` the strength is the one that comes closest to what the donor's neuron did. With it, the neuron gets
    the strength at which it writes with that energy. Also returns the energy.
    """
    down = neurons.down.float()
    fired = fire(Neurons(neurons.gate.float(), neurons.up.float(), down, None), reads)
    overlap, power = (did * fired).sum(0), fired.square().sum(0).clamp(min=1e-12)
    match = overlap / (power * did.square().sum(0).clamp(min=1e-12)).sqrt()
    size = power * ((down @ lengths) * down).sum(1).clamp(min=1e-12)   # of what it writes here, at strength one
    strength = overlap / power if energy is None else (energy / size).sqrt()
    effect = -((slopes @ down.T) * fired[:len(slopes)]).sum(0) * strength
    return (strength, match, effect), strength.square() * size


def _best(donor: Donor, source: int, layer: int, kind: str, seed: int, judged: list[tuple], there: torch.Tensor,
          back: torch.Tensor, count: int) -> Found:
    """The candidates with the best score, written in the small model's terms."""
    strength, match, score = (torch.cat([row[i] for row in judged]) for i in (1, 2, 3))
    origin = [(source, row[0], n) for row in judged for n in range(len(row[1]))]
    rows = score.argsort(descending=True, stable=True)[:count].tolist()
    gate, up, down = (torch.empty(len(rows), len(there.T)) for _ in PARTS)
    for expert in dict.fromkeys(origin[row][1] for row in rows):   # one expert at a time, since a layer has hundreds
        places = [i for i, row in enumerate(rows) if origin[row][1] == expert]
        group, picked = _version(donor.neurons(source, expert), kind, source, seed), [origin[rows[i]][2] for i in places]
        for new, old in zip((gate, up, down), (group.gate, group.up, group.down)):
            new[places] = old[picked].float()
    return Found(layer, gate @ there.T, up @ there.T, down @ back * strength[rows][:, None], score[rows], match[rows],
                 [origin[row] for row in rows])


def _version(group: Neurons, kind: str, layer: int, seed: int) -> Neurons:
    """The neurons as they are, or the same numbers in another order, each matrix in its own."""
    if kind != "scrambled":
        return group
    pick = torch.Generator().manual_seed(hash((seed, layer, -1 if group.expert is None else group.expert)) % 2 ** 62)
    return Neurons(*(m[:, torch.randperm(m.shape[1], generator=pick)] for m in (group.gate, group.up, group.down)),
                   group.expert)


def _top(old: Found | None, new: Found, count: int) -> Found:
    both = new if old is None else Found(new.layer, *(torch.cat([getattr(old, k), getattr(new, k)]) for k in
                                                      ("gate", "up", "down", "score", "match")),
                                         old.origin + new.origin)
    return _take(both, both.score.argsort(descending=True, stable=True)[:count])


def _take(found: Found, rows: torch.Tensor) -> Found:
    return Found(found.layer, *(getattr(found, k)[rows] for k in ("gate", "up", "down", "score", "match")),
                 [found.origin[i] for i in rows.tolist()])


def choose(found: list[Found], seen: Reading, settings: dict) -> tuple[dict[int, Graft], dict[int, list]]:
    """The best candidates, at most `per_layer` in a layer, in the places of the neurons there that do least.

    Returns the grafts and where in the donor each neuron comes from, both by layer.
    """
    merged: dict[int, Found] = {}
    for one in found:
        merged[one.layer] = _top(merged.get(one.layer), one, settings["per_layer"])
    ranked = sorted(((float(e), layer, i) for layer, one in merged.items() for i, e in enumerate(one.score) if e > 0),
                    key=lambda row: (-row[0], *row[1:]))[:settings["neurons"]]
    grafts, origins = {}, {}
    for layer in sorted({layer for _, layer, _ in ranked}):
        one = _take(merged[layer], torch.tensor(sorted(i for _, where, i in ranked if where == layer)))
        mlp, reads = seen.layers[layer][1], seen.reads[layer].float()
        with torch.no_grad():
            weights = [getattr(mlp, f"{part}_proj").weight.detach().cpu().float() for part in PARTS]
            own = Neurons(weights[0], weights[1], weights[2].T, None)
            slots = (fire(own, reads).square().mean(0) * own.down.square().sum(1)).argsort()[:len(one.score)]
        usual = weights[1].norm(dim=1).median()   # the same neuron, with its strength where this model keeps it
        size = one.up.norm(dim=1, keepdim=True).clamp(min=1e-9) / usual
        up, down = one.up / size, one.down * size
        origins[layer] = one.origin
        grafts[layer] = Graft(slots, one.gate.clone(), up, down)
    return grafts, origins


class planted:
    """While open, the model runs with the grafts in place. `parts` are the tensors that training may change."""

    def __init__(self, model: Trainee, grafts: dict[int, Graft], strength: float = 1.0):
        self.layers, self.grafts, self.hooks, self.old = mlps(model), grafts, [], {}
        self.parts = {layer: tuple((t * (strength if part == "down" else 1)).to(model.device).requires_grad_()
                                   for part, t in zip(PARTS, (g.gate, g.up, g.down))) for layer, g in grafts.items()}

    def __enter__(self):
        for layer, graft in self.grafts.items():
            mlp, (gate, up, down) = self.layers[layer][1], self.parts[layer]
            self.old[layer] = mlp.down_proj.weight.data
            silent = self.old[layer].clone()
            silent[:, graft.slots] = 0
            mlp.down_proj.weight.data = silent

            def add(_module, inputs, output, parts=Neurons(gate, up, down, None)):
                return output + (fire(parts, inputs[0].float()) @ parts.down).to(output.dtype)

            self.hooks.append(mlp.register_forward_hook(add))
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()
        for layer, weight in self.old.items():
            self.layers[layer][1].down_proj.weight.data = weight


def merged(base: Weights, names: str, grafts: dict[int, Graft], parts: dict[int, tuple]) -> dict[str, Tensor]:
    """The small model's matrices with the grafts written into their slots. Nothing else in them changes."""
    out = {}
    for layer, graft in grafts.items():
        for part, value in zip(PARTS, parts[layer]):
            name = f"{names}.{layer}.mlp.{part}_proj.weight"
            new = stored(base[name]).float()
            if part == "down":
                new[:, graft.slots] = value.detach().cpu().T
            else:
                new[graft.slots] = value.detach().cpu()
            out[name] = rounded(name, base[name], new)
    return out


def transplant(base: Weights, folder: Path, donor: Path, settings: dict, options: dict, allowed: Sequence[str], seed: int,
               lessons: Sequence[dict], protected: Sequence[dict], general: Sequence[dict], saved: Path,
               say: Callable[[str], None] = lambda _: None) -> tuple[dict[str, Tensor], dict]:
    """Plant the donor's neurons that should help most. Returns the changed tensors (none if nothing helped) and a report.

    `saved` is a folder for progress. A call with the same arguments picks up from it.
    """
    source = Donor(donor)
    model, rng = Trainee(base, folder, settings, four_bit=False), random.Random(seed)
    try:
        course = Course(model, options, rng, lessons, protected, general)
        before = course.measure()
        say(f"before: {line(before)}")
        saved.mkdir(exist_ok=True)
        if not (saved / "choice.pt").exists():
            partial = saved / "choice.partial"
            torch.save(_choice(model, source, course, options, seed, saved, say), partial)
            partial.replace(saved / "choice.pt")
            for file in saved.glob("layer-*.pt"):
                file.unlink()
        choice = torch.load(saved / "choice.pt", weights_only=True)
        grafts = {kind: {layer: Graft(*g) for layer, g in choice[kind].items()} for kind in KINDS}
        names, out, parts = home(model.model), {}, {}
        for kind in KINDS if options["control"] else KINDS[-1:]:
            if grafts[kind]:
                # Only what the scrambled ones reach has to be compared after training as well
                plan = options | ({"epochs": 0} if kind == "role" else {})
                out[kind], parts[kind] = _try(model, course, kind, grafts[kind], plan, seed, saved, say)
        report = course.counts() | {"before": before, "fits": choice["fits"], "origins": choice["origins"], **out,
                                    "layers": sorted(grafts["real"]), "generations": len(protected) + len(general),
                                    "neurons": sum(len(g.slots) for g in grafts["real"].values())}
        last = out["real"].get("trained", out["real"]["planted"]) if "real" in out else before
        tensors = merged(base, names, grafts["real"], parts["real"]) if last["loss"] < before["loss"] else {}
        if barred := sorted(set(tensors) - set(allowed)):
            raise GraftLabError(f"the transplant would change {barred[0]}, which the task protects")
    finally:
        model.close()
    return {name: t for name, t in tensors.items() if t.digest != base[name].digest}, report


def _choice(model: Trainee, source: Donor, course: Course, options: dict, seed: int, saved: Path, say) -> dict:
    """Which neurons go where, for the donor's own and for the scrambled ones."""
    lessons = course.train[:options["read"]]
    others = [lesson["tokens"][0].tolist() for lesson in course.kept]
    for tokens in [tokens for tokens, _ in lessons[:20]] + others[:20]:
        text = model.tokenizer.decode(tokens)
        if source.tokenizer(text, add_special_tokens=False).input_ids != \
                model.tokenizer(text, add_special_tokens=False).input_ids:
            raise GraftLabError("the two models do not split text into the same tokens, so their states cannot be matched")
    seen = Reading(model, lessons, others, seed)
    say(f"both models read {len(seen.texts)} texts")
    found, fits = search(source, seen, options["per_layer"], seed, saved, say)
    chosen = {kind: choose(found[kind], seen, options) for kind in KINDS}
    return {"fits": fits, "origins": {str(layer): [list(o) for o in rows] for layer, rows in chosen["real"][1].items()}} | {
        kind: {layer: [g.slots, g.gate, g.up, g.down] for layer, g in grafts.items()} for kind, (grafts, _) in chosen.items()}


def _try(model: Trainee, course: Course, kind: str, grafts: dict[int, Graft], options: dict, seed: int, saved: Path, say):
    """Plant one set at each strength, keep the best, and train it there if asked. Returns scores and the grafts' values."""
    trials = []
    for strength in options["strengths"]:
        with planted(model, grafts, strength):
            trials.append(course.measure() | {"strength": strength})
        say(f"{kind} neurons at strength {strength:g}: {line(trials[-1])}")
    best = min(trials, key=lambda t: t["loss"])
    out = {"planted": best, "trials": trials}
    with planted(model, grafts, best["strength"]) as plant:
        if options["epochs"]:
            steps = fit(plant.parts, len(course.train), options, random.Random(seed), course.push, saved / f"{kind}.pt",
                        lambda: line(course.measure()), say, "transplant")
            out |= {"trained": course.measure(), "steps": steps}
            say(f"{kind} neurons after training: {line(out['trained'])}")
        return out, {layer: tuple(t.detach().cpu() for t in parts) for layer, parts in plant.parts.items()}

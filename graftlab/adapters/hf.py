"""Run a Hugging Face model with GraftLab's own copy of its weights. Needs PyTorch and transformers installed.

The folder supplies config.json and the tokenizer; every weight comes from the checked, possibly edited, set handed in.
Nothing is downloaded and no code from a model folder is run.
"""

import copy
import gc
import os
import re
import warnings
from array import array
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

from .. import adapters
from ..errors import GraftLabError

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # repeatable matrix products; read when CUDA starts
try:
    import torch
    import transformers
except ImportError as error:
    raise GraftLabError("this adapter needs PyTorch and transformers: pip install torch transformers") from error

from . import PARTS, delta, schedule

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "BOOL": torch.bool,
          "I16": torch.int16, "I32": torch.int32, "I64": torch.int64, "U16": torch.uint16, "U32": torch.uint32,
          "U64": torch.uint64}


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def describe(device: str) -> dict[str, str]:
    found = {"torch": torch.__version__, "transformers": transformers.__version__, "device": device}
    if device == "cuda" and torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        found |= {"gpu": gpu.name, "gpu memory": f"{gpu.total_memory / 2 ** 30:.1f} GiB"}
    return found


class Adapter(adapters.Adapter):
    def __init__(self, weights, folder=None, settings=None):
        if folder is None or not (folder / "config.json").exists():
            raise GraftLabError("a transformers model needs a folder with config.json, weights and tokenizer")
        self.settings, self.system = settings, None   # `system` is a text the model is given before every prompt
        self.device = torch.device(settings["device"])
        if self.device.type not in ("cpu", best_device()):
            raise GraftLabError(f"PyTorch {torch.__version__} finds no {self.device.type} device on this machine")
        torch.use_deterministic_algorithms(True, warn_only=True)
        if self.device.type == "cpu":
            delta.install()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = self._place(_load(weights, folder)).eval()
        ends = self.model.generation_config.eos_token_id
        ends = ends if isinstance(ends, list) else [ends]
        self.ends = sorted({e for e in (*ends, self.tokenizer.eos_token_id) if e is not None})
        if not self.ends:
            raise GraftLabError("the model names no end-of-text token")

    def close(self):
        self.model = None
        gc.collect()
        if self.device.type != "cpu":
            getattr(torch, self.device.type).empty_cache()   # or PyTorch keeps it from the scorer's process

    def answers(self, prompts):
        return [self.decode(tokens) for tokens in self.continuations(prompts)]

    def decode(self, tokens):
        return self.tokenizer.decode(tokens[:-1] if tokens and tokens[-1] in self.ends else tokens,
                                     skip_special_tokens=True)

    def continuations(self, prompts, limit=None):
        """Greedy tokens for each prompt, with the end token if the model stopped by itself."""
        out = [[]] * len(prompts)
        with torch.inference_mode():
            for places, tokens in self._batches(prompts):
                made = self.model.generate(
                    input_ids=tokens, attention_mask=torch.ones_like(tokens), do_sample=False, num_beams=1,
                    temperature=None, top_p=None, top_k=None, eos_token_id=self.ends, pad_token_id=self.ends[0],
                    max_new_tokens=limit or self.settings["max_new_tokens"])[:, tokens.shape[1]:]
                for place, row in zip(places, made.tolist()):
                    out[place] = row[:next((i for i, token in enumerate(row) if token in self.ends), len(row)) + 1]
        return out

    def logprobs(self, prompts) -> Iterator[array]:
        for prompt in prompts:   # one at a time: a real vocabulary has hundreds of thousands of entries
            with torch.inference_mode():
                logits = self.model(input_ids=self._encode(prompt), use_cache=False).logits[0, -1]
                yield array("d", torch.log_softmax(logits.cpu().double(), -1).numpy().tobytes())

    def state_means(self, layers, prompts):
        modules, seen = self._layers(layers), {}

        def watch(layer):
            def hook(_module, _inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                seen[layer] = state[0, -1].float().cpu().double()
            return hook

        hooks = [m.register_forward_hook(watch(i)) for i, m in enumerate(modules)]
        total = 0
        try:
            with torch.inference_mode():
                for prompt in prompts:
                    self.model(input_ids=self._encode(prompt), use_cache=False)
                    total = total + torch.stack([seen[i] for i in range(len(modules))])
        finally:
            for hook in hooks:
                hook.remove()
        return [row.tolist() for row in total / len(prompts)]

    @contextmanager
    def removing(self, removals):
        """Correct what each matrix puts out. The same as editing the matrix, up to rounding, and much faster."""
        named, hooks = dict(self.model.named_modules()), []
        try:
            with torch.inference_mode():
                for r in removals:
                    module = named.get(r.tensor.removesuffix(".weight"))
                    if not isinstance(module, torch.nn.Linear):
                        raise GraftLabError(f"{r.tensor} is not the weight of a linear layer")
                    hooks.append(module.register_forward_hook(self._correction(module, r)))
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def _correction(self, module, removal):
        d = torch.tensor(removal.direction, dtype=torch.float32, device=self.device)
        reads, writes, scale = d / d.norm(), removal.strength * d / d.norm(), None
        if removal.keep_norms:   # the formula of the `orth` op, applied to the output instead of the rows
            matrix = module.weight.float()
            norms = matrix.norm(dim=1)
            reads = torch.where(norms > 0, reads / norms, 0)
            writes = writes * norms
            now = (matrix - torch.outer(writes, reads @ matrix)).norm(dim=1)
            scale = torch.where(now > 0, norms / now, 1)

        def hook(_module, _inputs, output):
            out = output.float() if module.bias is None else output.float() - module.bias
            out = out - (out @ reads)[..., None] * writes
            out = out if scale is None else out * scale
            return (out if module.bias is None else out + module.bias).to(output.dtype)
        return hook

    @contextmanager
    def looping(self, loops, writes):
        """Give the running model more layers. A repeat shares its weights but has its own place in the cache."""
        prefix = (writes["attention"] + writes["mlp"])[0].partition("{layer}")[0]
        layers, home = self._layers(prefix + "{layer}"), prefix.removesuffix(".")
        steps, stack = schedule(len(layers), loops), self.model.get_submodule(home.rpartition(".")[0])
        configs = {id(c): c for c in (self.model.config.get_text_config(), stack.config)}.values()
        kept, before = getattr(stack, home.rpartition(".")[2]), [(c.num_hidden_layers, _types(c)) for c in configs]

        def strengths(i, loop):
            return {pattern.partition("{layer}.")[2]: getattr(loop, part) for part in PARTS
                    for pattern in writes[part]} if loop else {}
        try:
            views = [self._view(layers[i], place, strengths(i, loop)) for place, (i, loop) in enumerate(steps)]
            setattr(stack, home.rpartition(".")[2], torch.nn.ModuleList(views))
            for config, (_, types) in zip(configs, before):
                config.num_hidden_layers = len(steps)
                if types:
                    config.layer_types = [types[i] for i, _ in steps]
            yield
        finally:
            setattr(stack, home.rpartition(".")[2], kept)
            for config, (count, types) in zip(configs, before):
                config.num_hidden_layers = count
                if types:
                    config.layer_types = types

    def _view(self, module, place, strengths, path=""):
        """The same module at another place in the model, writing more weakly where `strengths` names a matrix."""
        view = copy.copy(module)
        view._modules = {name: self._view(child, place, strengths, f"{path}{name}.")
                         for name, child in module._modules.items()}
        if hasattr(module, "layer_idx"):
            view.layer_idx = place
        strength = strengths.get(path + "weight", 1)
        if strength != 1:
            weaker = (module.weight.to(self._wide()) * strength).to(module.weight.dtype)
            view._parameters = module._parameters | {"weight": torch.nn.Parameter(weaker, requires_grad=False)}
        return view

    def _layers(self, pattern):
        """The model's layers in order, from a name with {layer}."""
        named, found = dict(self.model.named_modules()), []
        while (module := named.get(pattern.format(layer=len(found)))) is not None:
            found.append(module)
        if not found:
            raise GraftLabError(f"the model has no layers named like {pattern}")
        return found

    def unit_sums(self, rule, prompts, groups):
        """A unit's activation is the mean size, over the prompt's tokens, of what it feeds into its output matrix."""
        if rule.axis != 1:
            raise GraftLabError("activations can be read only for units that are columns of an output matrix")
        modules = self._modules(rule)
        seen: dict[int, torch.Tensor] = {}

        def watch(layer):
            def hook(_module, inputs):
                size = inputs[0].abs().to(self._wide()).mean(dim=tuple(range(inputs[0].dim() - 1)))
                seen[layer] = size.view(-1, rule.block).mean(dim=1)
            return hook

        member = torch.zeros(len(groups), len(prompts), dtype=torch.float64)
        for g, places in enumerate(groups):
            for p in places:
                member[g, p] += 1
        hooks = [m.register_forward_pre_hook(watch(layer)) for layer, m in modules.items()]
        total = None
        try:
            with torch.inference_mode():
                for p, prompt in enumerate(prompts):
                    self.model(input_ids=self._encode(prompt), use_cache=False)
                    row = torch.cat([seen[layer] for layer in modules]).cpu().double()
                    total = torch.zeros(len(groups), len(row), dtype=torch.float64) \
                        if total is None else total
                    total += member[:, p, None] * row
        finally:
            for hook in hooks:
                hook.remove()
        return self._units(modules, rule), [array("d", row.numpy().tobytes()) for row in total]

    def unit_effects(self, rule, items, weights):
        """First-order estimate: activation times the loss's slope on it, added up over the item's tokens."""
        if rule.axis != 1:
            raise GraftLabError("effects can be estimated only for units that are columns of an output matrix")
        modules, seen = self._modules(rule), {}

        def watch(layer):
            def hook(_module, inputs):
                x = inputs[0] if inputs[0].requires_grad else inputs[0].detach().requires_grad_()
                x.retain_grad()
                seen[layer] = x
                return (x,)
            return hook

        weights = torch.tensor(weights, dtype=torch.float64)
        self.model.requires_grad_(False)
        hooks = [m.register_forward_pre_hook(watch(layer)) for layer, m in modules.items()]
        total = None
        try:
            with torch.enable_grad():
                for i, item in enumerate(items):
                    prompt = self._encode(item["prompt"])
                    answer = self.tokenizer(item["answer"], add_special_tokens=False, return_tensors="pt").input_ids
                    if not answer.numel():
                        raise GraftLabError("the tokenizer turned an answer into nothing")
                    tokens = torch.cat([prompt, answer.to(self.device)], dim=1)
                    logits = self.model(input_ids=tokens, use_cache=False).logits[0, prompt.shape[1] - 1:-1]
                    torch.nn.functional.cross_entropy(logits.float(), tokens[0, prompt.shape[1]:],
                                                      reduction="sum").backward()
                    wide = self._wide()
                    row = torch.cat([(x.detach().to(wide) * x.grad.to(wide)).flatten(0, -2).sum(0)
                                     .view(-1, rule.block).sum(1) for x in (seen[layer] for layer in modules)])
                    row = row.cpu().double()
                    total = torch.zeros(len(weights), len(row), dtype=torch.float64) \
                        if total is None else total
                    total += weights[:, i, None] * row
        finally:
            for hook in hooks:
                hook.remove()
        return self._units(modules, rule), [array("d", row.numpy().tobytes()) for row in total]

    def _wide(self):
        """Apple GPUs have no 64-bit floats."""
        return torch.float32 if self.device.type == "mps" else torch.float64

    @staticmethod
    def _units(modules, rule):
        return [(layer, i) for layer, m in modules.items() for i in range(m.weight.shape[1] // rule.block)]

    def _modules(self, rule):
        """The matrix each layer's units write through. Hybrid models may have it in some layers only."""
        found, named = {}, dict(self.model.named_modules())
        for layer in range(self.model.config.get_text_config().num_hidden_layers):
            module = named.get(rule.tensor.format(layer=layer, unit=0).removesuffix(".weight"))
            if module is not None:
                found[layer] = module
        if not found:
            raise GraftLabError(f"the model has no tensor named like {rule.tensor}")
        return found

    def _place(self, model):
        return (model.float() if self.settings.get("wide") else model).to(self.device)

    def _encode(self, prompt):
        if self.tokenizer.chat_template:
            told = [{"role": "system", "content": self.system}] if self.system else []
            text = self.tokenizer.apply_chat_template([*told, {"role": "user", "content": prompt}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
            tokens = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        else:
            if self.system:
                raise GraftLabError("the model has no chat template, so it cannot be told anything before a prompt")
            tokens = self.tokenizer(prompt, return_tensors="pt").input_ids
        if not tokens.numel():
            raise GraftLabError("the tokenizer turned a prompt into nothing")
        return tokens.to(self.device)

    def _batches(self, prompts):
        """Prompts of equal length together, so no padding ever reaches the model."""
        by_length: dict[int, list] = {}
        for place, prompt in enumerate(prompts):
            tokens = self._encode(prompt)
            by_length.setdefault(tokens.shape[1], []).append((place, tokens))
        size = self.settings["batch_size"]
        for _, rows in sorted(by_length.items()):
            for start in range(0, len(rows), size):
                chunk = rows[start:start + size]
                yield [place for place, _ in chunk], torch.cat([tokens for _, tokens in chunk])


def _types(config):
    return list(getattr(config, "layer_types", None) or [])


def _load(weights, folder):
    config = transformers.AutoConfig.from_pretrained(folder, local_files_only=True)
    names = config.architectures or []
    kind = getattr(transformers, names[0], None) if len(names) == 1 else None
    if kind is None or not hasattr(kind, "generate"):
        raise GraftLabError(f"transformers has no text-generating model named {names}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        state = {name: torch.frombuffer(t.data, dtype=DTYPES[t.dtype]).view(t.shape) for name, t in weights.items()}
    # Qwen3.5 stores a few small tensors in 32 bits and the rest in 16. transformers runs all of them in one format.
    sizes = Counter()
    for t in state.values():
        if t.is_floating_point():
            sizes[t.dtype] += t.numel()
    main = sizes.most_common(1)[0][0]
    model, info = kind.from_pretrained(None, config=config, state_dict=state, dtype=main,
                                       output_loading_info=True)
    problems = {k: sorted(map(str, v))[:3] for k, v in info.items() if v}
    if problems:
        raise GraftLabError(f"the weights do not fit the model: {problems}")
    # A loader that renamed, converted or skipped a tensor would make edits land somewhere else, so compare them all.
    # Rounding to the model's one format is the only change allowed.
    # Parts the class leaves out on purpose, such as Qwen3.5's extra prediction head, are the exception.
    loaded, unused = model.state_dict(), kind._keys_to_ignore_on_load_unexpected or []
    def same(name, stored):
        stored = stored.to(main) if stored.is_floating_point() else stored
        return name in loaded and loaded[name].dtype == stored.dtype and torch.equal(loaded[name].cpu(), stored)

    wrong = [n for n, t in state.items() if not same(n, t)
             and (n in loaded or not any(re.search(pattern, n) for pattern in unused))]
    if wrong:
        raise GraftLabError(f"{len(wrong)} tensors were not loaded as stored, for example {wrong[0]}")
    return model

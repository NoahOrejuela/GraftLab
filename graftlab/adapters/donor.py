"""Read a large model one layer at a time, to take neurons out of it. It never has to fit in memory as a whole.

Made for Qwen3.5, with dense layers or with experts, in the official 16-bit or FP8 files. Nothing here writes to the donor.
"""

import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from torch.nn import functional
from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as sparse

from ..errors import GraftLabError
from . import delta

ROWS = 48          # texts run together
FP8_BLOCK = 128    # Qwen's FP8 files hold one scale per block of this many rows and columns
FP8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
KINDS = {"qwen3_5_text": (dense.Qwen3_5DecoderLayer, dense.Qwen3_5TextRotaryEmbedding),
         "qwen3_5_moe_text": (sparse.Qwen3_5MoeDecoderLayer, sparse.Qwen3_5MoeTextRotaryEmbedding)}


@dataclass
class Neurons:
    """Some neurons of one MLP. Each reads with a row of `gate` and of `up`, and writes with a row of `down`."""
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    expert: int | None   # None for a neuron every token reaches


class Layer:
    """What one donor layer did with the texts. Rows are the texts' tokens, one text after the other."""

    def __init__(self, donor: "Donor", number: int, reads: torch.Tensor, after: torch.Tensor, chosen, shares, always):
        self.donor, self.number, self.reads, self.after = donor, number, reads, after
        self._chosen, self._shares, self._always = chosen, shares, always

    def groups(self) -> Iterator[tuple[Neurons, torch.Tensor, torch.Tensor]]:
        """Each expert's neurons, the tokens that reached it, and how much of its output each of them took."""
        everyone = torch.arange(len(self.reads))
        if self._chosen is None:
            yield self.donor.neurons(self.number, None), everyone, torch.ones(len(everyone))
            return
        yield self.donor.neurons(self.number, None), everyone, self._always
        for expert in self._chosen.unique().tolist():
            token, place = torch.where(self._chosen == expert)
            yield self.donor.neurons(self.number, expert), token, self._shares[token, place]


class Donor:
    def __init__(self, folder: str | Path, dtype: torch.dtype = torch.bfloat16):
        self.folder, self.dtype = Path(folder), dtype
        config = transformers.AutoConfig.from_pretrained(self.folder, local_files_only=True)
        self.config = config.get_text_config()
        if self.config.model_type not in KINDS:
            raise GraftLabError(f"no neurons can be taken from a {self.config.model_type} model; there are {', '.join(KINDS)}")
        self.config._attn_implementation = "sdpa"
        self._kind, rotary = KINDS[self.config.model_type]
        self._rotary = rotary(config=self.config)
        self._files = {}
        for path in sorted(self.folder.glob("*.safetensors")):
            file = safe_open(path, "pt")
            self._files |= dict.fromkeys(file.keys(), file)
        found = [name.removesuffix("embed_tokens.weight") for name in self._files if name.endswith("embed_tokens.weight")]
        if len(found) != 1:
            raise GraftLabError(f"{self.folder} holds no model whose layers can be found")
        self.prefix, self.layers = found[0], self.config.num_hidden_layers
        self.fused = f"{self.prefix}layers.0.mlp.experts.down_proj" in self._files
        delta.install()

    @cached_property
    def tokenizer(self):
        return transformers.AutoTokenizer.from_pretrained(self.folder, local_files_only=True)

    def tensor(self, name: str) -> torch.Tensor:
        if name not in self._files:
            raise GraftLabError(f"the donor has no tensor {name}")
        value = self._files[name].get_tensor(name)
        if value.dtype != torch.float8_e4m3fn:
            return value.to(self.dtype)
        scales = self._files[f"{name}_scale_inv"].get_tensor(f"{name}_scale_inv").float()
        rows, width = value.shape
        if scales.shape != (math.ceil(rows / FP8_BLOCK), math.ceil(width / FP8_BLOCK)):
            raise GraftLabError(f"{name} is stored in an FP8 layout this reader does not know")
        scales = scales.repeat_interleave(FP8_BLOCK, 0)[:rows].repeat_interleave(FP8_BLOCK, 1)[:, :width]
        return FP8[value.view(torch.uint8).int()].mul_(scales).to(self.dtype)

    def neurons(self, layer: int, expert: int | None) -> Neurons:
        mlp = f"{self.prefix}layers.{layer}.mlp."
        if expert is None:
            mlp += "shared_expert." if "moe" in self.config.model_type else ""
        elif self.fused:
            both = self._files[f"{mlp}experts.gate_up_proj"].get_slice(f"{mlp}experts.gate_up_proj")[expert]
            down = self._files[f"{mlp}experts.down_proj"].get_slice(f"{mlp}experts.down_proj")[expert]
            return Neurons(*both.to(self.dtype).chunk(2), down.to(self.dtype).T, expert)
        else:
            mlp += f"experts.{expert}."
        gate, up, down = (self.tensor(f"{mlp}{part}_proj.weight") for part in ("gate", "up", "down"))
        return Neurons(gate, up, down.T, expert)

    def run(self, texts: Sequence[Sequence[int]], last: int | None = None) -> Iterator[Layer]:
        """Run the texts through the layers up to `last`, and hand out what each layer did."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        starts = torch.tensor([0, *(len(t) for t in texts)]).cumsum(0)
        batches = []
        for at in range(0, len(order), ROWS):
            rows = order[at:at + ROWS]
            width = max(len(texts[i]) for i in rows)   # filled up at the end only, which nothing before it can see
            tokens = torch.tensor([[*texts[i], *[0] * (width - len(texts[i]))] for i in rows])
            real = torch.arange(width)[None] < torch.tensor([len(texts[i]) for i in rows])[:, None]
            places = torch.cat([torch.arange(starts[i], starts[i + 1]) for i in rows])
            batches.append((tokens, real, places))
        with torch.inference_mode():
            table = self.tensor(f"{self.prefix}embed_tokens.weight")
            states = [table[tokens] for tokens, _, _ in batches]
            del table
            for number in range(self.layers if last is None else last + 1):
                yield self._step(number, batches, states, int(starts[-1]))

    def _step(self, number: int, batches, states: list[torch.Tensor], count: int) -> Layer:
        name = f"{self.prefix}layers.{number}."
        with torch.device("meta"):
            layer = self._kind(self.config, number)
        experts = hasattr(layer.mlp, "experts")
        if experts:
            layer.mlp.experts = torch.nn.Module()   # read one by one instead
        layer.load_state_dict({key.removeprefix(name): self.tensor(key) for key in self._files if key.startswith(name)
                               and ".experts." not in key and not key.endswith("_scale_inv")}, assign=True)
        width = self.config.hidden_size
        reads, after = (torch.empty(count, width, dtype=self.dtype) for _ in range(2))
        for states_, (tokens, real, places) in zip(states, batches, strict=True):
            length = tokens.shape[1]
            x = layer.input_layernorm(states_)
            if hasattr(layer, "linear_attn"):
                mixed = layer.linear_attn(x)
            else:
                at = torch.arange(length)[None, None].expand(3, 1, -1)
                mask = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
                mixed = layer.self_attn(x, position_embeddings=self._rotary(states_, at), attention_mask=mask)[0]
            states_ += mixed
            reads[places] = layer.post_attention_layernorm(states_)[real]
        chosen = shares = always = None
        if experts:
            odds = functional.linear(reads.float(), layer.mlp.gate.weight.float()).softmax(-1)
            shares, chosen = odds.topk(self.config.num_experts_per_tok, -1)
            shares = shares / shares.sum(-1, keepdim=True)
            always = layer.mlp.shared_expert_gate(reads).float().sigmoid()[:, 0]
        seen = Layer(self, number, reads, after, chosen, shares, always)
        wrote = torch.zeros(count, width)
        for group, tokens, share in seen.groups():
            wrote.index_add_(0, tokens, (fire(group, reads[tokens]) @ group.down).float() * share[:, None])
        for states_, (_, real, places) in zip(states, batches, strict=True):
            states_[real] = (states_[real].float() + wrote[places]).to(self.dtype)
            after[places] = states_[real]
        return seen


def fire(neurons: Neurons, reads: torch.Tensor) -> torch.Tensor:
    """How strongly each neuron answers to each row."""
    return functional.silu(reads @ neurons.gate.T) * (reads @ neurons.up.T)

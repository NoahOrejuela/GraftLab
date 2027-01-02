"""A faster way for a CPU to run Qwen3.5's linear attention on short texts. The numbers are the same up to rounding.

Without an optional GPU library, transformers walks through the text token by token and carries a 128 by 128 state per
head, or pads every text to 64 tokens. For a text of T tokens the same sums need only T by T matrices: the correction
each token writes depends on the earlier ones through a triangular system, which is solved in one step.
"""

import torch

try:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen_moe
except ImportError:
    qwen = qwen_moe = None

LONGEST = 256   # tokens; beyond this the T by T matrices stop being the cheaper way
_original = getattr(qwen, "torch_chunk_gated_delta_rule", None)


def install() -> None:
    """Use it for every Qwen3.5 model in this process. Texts it does not suit still take transformers' own way."""
    for module in (qwen, qwen_moe):   # a later transformers may name it differently, and is then left alone
        if hasattr(module, "torch_chunk_gated_delta_rule"):
            module.torch_chunk_gated_delta_rule = gated_delta_rule


def gated_delta_rule(query, key, value, g, beta, initial_state=None, output_final_state=False,
                     use_qk_l2norm_in_kernel=False, **kwargs):
    length = query.shape[1]
    if query.device.type != "cpu" or query.dtype == torch.float64 or not 0 < length <= LONGEST \
            or kwargs.get("cu_seqlens") is not None:   # 64-bit is for checking numbers, so nothing is swapped there
        return _original(query, key, value, g=g, beta=beta, initial_state=initial_state,
                         output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
    kind, shared = query.dtype, value.shape[2] // key.shape[2]
    if shared > 1:   # one query and key head may serve several value heads
        query, key = (x.repeat_interleave(shared, dim=2) for x in (query, key))
    query, key, value, beta, g = (x.transpose(1, 2).float() for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        query, key = qwen.l2norm(query, dim=-1, eps=1e-6), qwen.l2norm(key, dim=-1, eps=1e-6)
    query, beta, faded = query / query.shape[-1] ** 0.5, beta[..., None], g.cumsum(-1)
    # What is left at token t (row) of something written at token i (column)
    left = (faded[..., :, None] - faded[..., None, :]).tril().exp().tril()
    target = value
    if initial_state is not None:
        state = initial_state.to(value)
        target = value - faded.exp()[..., None] * (key @ state)
    system = (beta * (key @ key.transpose(-1, -2)) * left).tril(-1) + torch.eye(length)
    written = torch.linalg.solve_triangular(system, beta * target, upper=False, unitriangular=True)
    out, final = ((query @ key.transpose(-1, -2)) * left) @ written, None
    if initial_state is not None:
        out = out + faded.exp()[..., None] * (query @ state)
    if output_final_state:
        final = (key * left[..., -1, :, None]).transpose(-1, -2) @ written
        if initial_state is not None:
            final = final + faded[..., -1].exp()[..., None, None] * state
    return out.transpose(1, 2).contiguous().to(kind), final

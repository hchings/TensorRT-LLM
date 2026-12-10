# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Helix block decode's query / key norm and RoPE in one kernel launch per layer
(``ops/spec/dspark_drafter.fused_block_norm_rope``, on the family's ``k31_gqa_qk_norm_rope_append`` kernel) against
the PyTorch chain it replaces: two ``rms_norm_rope`` calls and the concatenation of the block rows ``[K | V]``.

Both normalize in FP32 and rotate the same half-split pairs by the same cosines and sines. The kernel rounds the
normalized vector to BF16 before the rotation (FlashInfer's RMSNorm then RoPE); the chain rounds once, after it. So
the two are not bit for bit, and the bound is the rounding's: the kernel's intermediate rounding moves a rotated
value by at most one BF16 half step of the pair's magnitude (``2^-8`` of ``hypot(first, second)``), and each side's
final rounding by one more, three in all. The V half of a row is a copy, bit for bit.

The option also replaces the layer's three projections by one GEMM over the stacked ``[q | k | v]`` rows: the same
dot products from a GEMM of another shape, which may accumulate in another order. Q, K and V of the stacked
projection are held to the three projections' within the BF16 band of the family's GEMM tests
(``assert_within_ulp``: 2 ULP of the row's scale per element, 0.5 ULP relative RMS).

GPU (one GPU): the kernel at the drafter's head counts, for one request to a full batch of blocks, eagerly and in
a replayed CUDA graph; the stacked projection against the three projections at the K3.1 drafter's widths; and the
drafter's compile at load is the one every decode step launches. CPU: the same function on the kernel's PyTorch
reference, the switch, and the drafter's handling of the option (the head counts and hidden states it takes, its
stacks at a first and a second load).
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import k31_dspark_gqa_ops
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.bf16_linear import bf16_linear
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    K31DSparkDraftModel,
    fused_block_norm_rope,
    rms_norm_rope,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above
from _validating import assert_within_ulp  # noqa: E402

gpu = on_sm(103, reason="the one-launch norm and RoPE is the sm_103 Helix target's")
cpu_only = pytest.mark.cpu_only

_EPS = 1e-6
_POSITIONS = 4096
#: One BF16 half step, relative to the value: BF16 keeps 8 significant bits.
_HALF_STEP = 2.0**-8


def _inputs(tokens: int, heads: int, kv_heads: int, head_dim: int, device, seed: int = 0):
    """A layer's ``[q | k | v]`` rows, its norm weights and each token's rotation."""
    gen = torch.Generator().manual_seed(seed)
    width = (heads + 2 * kv_heads) * head_dim
    qkv = (3.0 * torch.randn((tokens, width), generator=gen)).to(torch.bfloat16).to(device)
    q_weight = (1.0 + 0.2 * torch.randn(head_dim, generator=gen)).to(torch.bfloat16).to(device)
    k_weight = (1.0 + 0.2 * torch.randn(head_dim, generator=gen)).to(torch.bfloat16).to(device)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(_POSITIONS, dtype=torch.float32), inv_freq)
    table = torch.polar(torch.ones_like(angles), angles).to(device)
    positions = torch.randint(0, _POSITIONS, (tokens,), generator=gen).to(device)
    return qkv, q_weight, k_weight, table.index_select(0, positions)


def _chain(qkv, q_weight, k_weight, rotation, heads: int, kv_heads: int, head_dim: int):
    """The drafter's PyTorch chain: ``(query, block_rows)``."""
    tokens = qkv.shape[0]
    q_size, kv_size = heads * head_dim, kv_heads * head_dim
    rotation = rotation[:, None]
    query = rms_norm_rope(
        qkv[:, :q_size].reshape(tokens, heads, head_dim), q_weight, _EPS, rotation
    )
    keys = rms_norm_rope(
        qkv[:, q_size : q_size + kv_size].reshape(tokens, kv_heads, head_dim),
        k_weight,
        _EPS,
        rotation,
    )
    return query, torch.cat((keys.reshape(tokens, -1), qkv[:, q_size + kv_size :]), dim=-1)


def _fused(qkv, q_weight, k_weight, rotation, heads: int, kv_heads: int, head_dim: int):
    tokens = qkv.shape[0]
    return fused_block_norm_rope(
        qkv,
        q_weight,
        _EPS,
        k_weight,
        _EPS,
        torch.cat((rotation.real, rotation.imag), dim=-1),
        torch.arange(tokens, dtype=torch.int32, device=qkv.device),
        torch.zeros(tokens, dtype=torch.int32, device=qkv.device),
        heads,
        kv_heads,
        head_dim,
    )


def _pair_magnitude(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``hypot(first, second)`` of each rotated pair of the FP32 normalized vectors, at both of its elements."""
    head_dim = x.shape[-1]
    normed = F.rms_norm(x.float(), (head_dim,), eps=_EPS) * weight.float()
    magnitude = torch.hypot(normed[..., : head_dim // 2], normed[..., head_dim // 2 :])
    return torch.cat((magnitude, magnitude), dim=-1)


def _assert_matches_the_chain(qkv, q_weight, k_weight, rotation, heads, kv_heads, head_dim, got):
    tokens = qkv.shape[0]
    q_size, kv_size = heads * head_dim, kv_heads * head_dim
    query, rows = got
    want_query, want_rows = _chain(qkv, q_weight, k_weight, rotation, heads, kv_heads, head_dim)
    assert query.shape == want_query.shape and query.dtype == want_query.dtype
    assert rows.shape == want_rows.shape and rows.dtype == want_rows.dtype
    # V: a copy.
    assert torch.equal(rows[:, kv_size:], want_rows[:, kv_size:])
    equal = total = 0
    for name, out, want, source, weight in (
        ("query", query, want_query, qkv[:, :q_size].reshape(tokens, heads, head_dim), q_weight),
        (
            "key",
            rows[:, :kv_size].reshape(tokens, kv_heads, head_dim),
            want_rows[:, :kv_size].reshape(tokens, kv_heads, head_dim),
            qkv[:, q_size : q_size + kv_size].reshape(tokens, kv_heads, head_dim),
            k_weight,
        ),
    ):
        diff = (out.float() - want.float()).abs()
        bound = 3.0 * _HALF_STEP * _pair_magnitude(source, weight) * 1.001 + 1e-6
        worst = (diff / bound).max().item()
        assert worst <= 1.0, f"{name}: {worst:.3f} of the rounding bound"
        equal += (out == want).sum().item()
        total += out.numel()
    print(
        f"norm+rope tokens={tokens} heads={heads}/{kv_heads}x{head_dim}: "
        f"{100.0 * equal / total:.2f}% of the query and key elements equal the chain's"
    )


@gpu
@pytest.mark.parametrize("tokens", [5, 40, 320], ids=["1req", "8req", "64req"])
@pytest.mark.parametrize(
    "heads, kv_heads, head_dim",
    [(96, 16, 128), (96, 16, 64), (8, 2, 32)],
    ids=["drafter-128", "drafter-64", "small"],
)
def test_kernel_matches_the_pytorch_chain(tokens, heads, kv_heads, head_dim):
    args = _inputs(tokens, heads, kv_heads, head_dim, torch.device("cuda"), seed=tokens + head_dim)
    got = _fused(*args, heads, kv_heads, head_dim)
    _assert_matches_the_chain(*args, heads, kv_heads, head_dim, got)


@gpu
def test_replays_in_a_cuda_graph():
    heads, kv_heads, head_dim, tokens = 96, 16, 128, 40
    device = torch.device("cuda")
    first = _inputs(tokens, heads, kv_heads, head_dim, device, seed=1)
    second = _inputs(tokens, heads, kv_heads, head_dim, device, seed=2)
    # Compile, then capture over buffers and replay on other values in them.
    _fused(*first, heads, kv_heads, head_dim)
    buffers = [t.clone() for t in first]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        query, rows = _fused(*buffers, heads, kv_heads, head_dim)
    for buffer, value in zip(buffers, second):
        buffer.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    eager_query, eager_rows = _fused(*second, heads, kv_heads, head_dim)
    assert torch.equal(query, eager_query)
    assert torch.equal(rows, eager_rows)
    _assert_matches_the_chain(*second, heads, kv_heads, head_dim, (query, rows))


@gpu
@pytest.mark.parametrize("tokens", [5, 40, 320], ids=["1req", "8req", "64req"])
def test_stacked_projection_against_the_three_projections_in_bf16(tokens):
    """The option's one GEMM over ``[q | k | v]`` rows against the three GEMMs it replaces, at the K3.1 drafter's
    widths (hidden size 7,168; 96 query and 16 KV heads of 64). V goes to the block rows as the GEMM gives it."""
    hidden, heads, kv_heads, head_dim = 7168, 96, 16, 64
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(tokens)
    weights = [
        (0.02 * torch.randn((rows, hidden), generator=gen)).to(torch.bfloat16).to(device)
        for rows in (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
    ]
    x = torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16).to(device)
    stacked = bf16_linear(x, torch.cat(weights, 0), False)
    start = 0
    for name, weight in zip("qkv", weights):
        separate = bf16_linear(x, weight, False)
        part = stacked[:, start : start + weight.shape[0]]
        start += weight.shape[0]
        assert_within_ulp(part, separate, element_ulp=2.0, rms_ulp=0.5)
        equal = (part == separate).float().mean().item()
        print(
            f"stacked projection tokens={tokens} {name}: {100.0 * equal:.2f}% of the elements equal the "
            f"separate projection's"
        )


def _compiled_variants(forget: bool = False) -> int:
    """The variants of the kernel that Triton holds compiled in this process (its per-device kernel caches), after
    dropping them when ``forget``."""
    caches = k31_dspark_gqa_ops._k31_gqa_qk_norm_rope_append_kernel.device_caches
    if forget:
        caches.clear()
    return sum(len(cache[0]) for cache in caches.values())


@gpu
def test_the_drafter_compiles_the_kernel_at_load_for_every_decode_step():
    """The load's compile, over one block of zeros, is the one a decode step launches at any batch: Triton compiles
    the kernel by the head counts and by the dtypes and strides of its tensors, not by the token count."""
    heads, kv_heads, head_dim, block = 96, 16, 64, 5
    device = torch.device("cuda")
    q_weight = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    k_weight = torch.ones(head_dim, dtype=torch.bfloat16, device=device)
    attn = SimpleNamespace(
        num_heads_tp=heads,
        q_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        q_norm=SimpleNamespace(weight=q_weight, variance_epsilon=_EPS),
        k_norm=SimpleNamespace(weight=k_weight, variance_epsilon=_EPS),
    )
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    drafter.head_dim, drafter.num_kv_heads, drafter.block_size = head_dim, kv_heads, block
    # The stacks are another test's: none to build here.
    drafter._fused_qkv_weight = [None]
    assert _compiled_variants(forget=True) == 0
    drafter._prewarm_fused_norm_rope(device)
    assert _compiled_variants() == 1
    for requests in (1, 2, 8, 64):
        tokens = requests * block
        qkv, _, _, rotation = _inputs(tokens, heads, kv_heads, head_dim, device, seed=requests)
        got = fused_block_norm_rope(
            qkv,
            q_weight,
            _EPS,
            k_weight,
            _EPS,
            torch.cat((rotation.real, rotation.imag), dim=-1),
            *drafter._block_row_slots(tokens, device),
            heads,
            kv_heads,
            head_dim,
        )
        _assert_matches_the_chain(qkv, q_weight, k_weight, rotation, heads, kv_heads, head_dim, got)
    assert _compiled_variants() == 1, "a decode step compiled the kernel again"


@cpu_only
def test_reference_matches_the_pytorch_chain_on_a_cpu():
    heads, kv_heads, head_dim, tokens = 8, 2, 32, 10
    args = _inputs(tokens, heads, kv_heads, head_dim, torch.device("cpu"), seed=3)
    got = _fused(*args, heads, kv_heads, head_dim)
    _assert_matches_the_chain(*args, heads, kv_heads, head_dim, got)


@cpu_only
@pytest.mark.parametrize("value, enabled", [(None, True), ("1", True), ("0", False)])
def test_switch(monkeypatch, value, enabled):
    name = "TRTLLM_K31_DSPARK_HELIX_NORM_ROPE_KERNEL"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert dspark_drafter.dspark_norm_rope_kernel_enabled() is enabled


@cpu_only
def test_the_drafter_keeps_the_pytorch_chain_for_hidden_states_the_kernel_does_not_take():
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter._helix_fused_norm_rope = True
    drafter._helix_mapping = type("Mapping", (), {"cp_rank": 5})()
    assert not drafter._report_helix_fused_norm_rope(torch.zeros((2, 5, 8), dtype=torch.bfloat16))
    assert drafter._helix_fused_norm_rope_reported and not drafter._helix_fused_norm_rope


@cpu_only
def test_the_drafter_keeps_the_pytorch_chain_for_query_heads_that_are_no_whole_groups(monkeypatch):
    warned = []
    monkeypatch.setattr(dspark_drafter.logger, "warning", warned.append)
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter.num_kv_heads = 16
    assert drafter._fused_norm_rope_takes_heads(96) and drafter._fused_norm_rope_takes_heads(48)
    assert not warned
    # 96 query heads over an attention TP group of 4 and of 8.
    assert not drafter._fused_norm_rope_takes_heads(24)
    assert not drafter._fused_norm_rope_takes_heads(12)
    assert len(warned) == 2 and "24 query heads over 16 KV heads" in warned[0]


@cpu_only
def test_block_row_slots_are_kept_per_token_count():
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    index, zero = drafter._block_row_slots(10, torch.device("cpu"))
    assert index.tolist() == list(range(10)) and zero.tolist() == [0] * 10
    assert index.dtype == zero.dtype == torch.int32
    again = drafter._block_row_slots(10, torch.device("cpu"))
    assert again[0] is index and again[1] is zero
    other = drafter._block_row_slots(5, torch.device("cpu"))
    assert other[0].numel() == 5 and drafter._block_row_slots(10, torch.device("cpu"))[0] is index


@cpu_only
def test_the_stacked_projection_gives_the_three_projections():
    torch.manual_seed(4)
    hidden, q_size, kv_size = 24, 32, 8
    layers = []
    for _ in range(2):
        attn = type("Attention", (), {})()
        attn.q_proj = torch.nn.Linear(hidden, q_size, bias=False).requires_grad_(False)
        attn.k_proj = torch.nn.Linear(hidden, kv_size, bias=False).requires_grad_(False)
        attn.v_proj = torch.nn.Linear(hidden, kv_size, bias=False).requires_grad_(False)
        layers.append(type("Layer", (), {"self_attn": attn})())
    separate = [
        torch.cat([p.weight.detach().clone() for p in (a.q_proj, a.k_proj, a.v_proj)])
        for a in (layer.self_attn for layer in layers)
    ]
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter.model = type("Backbone", (), {"layers": layers})()

    drafter._build_fused_qkv_weights()
    stacks = drafter._fused_qkv_weight
    drafter._build_fused_qkv_weights()
    assert drafter._fused_qkv_weight is stacks
    x = torch.randn(5, hidden)
    for layer, stack, want in zip(layers, stacks, separate):
        attn = layer.self_attn
        assert torch.equal(stack, want)
        # q_proj reads its rows of the stack.
        assert attn.q_proj.weight.data_ptr() == stack.data_ptr()
        assert torch.equal(attn.q_proj.weight, want[:q_size])
        projected = torch.cat((attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)), dim=-1)
        torch.testing.assert_close(F.linear(x, stack), projected, rtol=1e-5, atol=1e-6)

    # A second load copies into the projections' weights: the stacks follow, in place.
    for layer in layers:
        attn = layer.self_attn
        for projection in (attn.q_proj, attn.k_proj, attn.v_proj):
            projection.weight.data.copy_(torch.randn_like(projection.weight))
    drafter._refresh_fused_qkv_weights()
    assert drafter._fused_qkv_weight is stacks
    for layer, stack in zip(layers, stacks):
        attn = layer.self_attn
        assert attn.q_proj.weight.data_ptr() == stack.data_ptr()
        assert torch.equal(
            stack, torch.cat((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight))
        )


@cpu_only
def test_a_load_without_stacks_refreshes_nothing():
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter.model = type("Backbone", (), {"layers": [object()]})()
    drafter._refresh_fused_qkv_weights()
    assert drafter._fused_qkv_weight is None

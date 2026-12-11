# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's opt-in MXFP8 MLA ``q_b`` projection (``TRTLLM_K31_MLA_Q_MXFP8_MAX_ROWS``), on one MLA layer's
query projection as a Helix rank holds it (all 96 heads: a [18432, 1536] weight) and one sm_103 GPU.

Off (the default) the layer builds no MXFP8 copy and the query chain's ``q_b`` is the call Op 1 makes. On,
generation-only steps of up to the row bound run the family's MXFP8 projection on a copy quantized from the BF16
weight: the same shape, within the MXFP8 tolerance of the BF16 projection; larger steps, the ``q_b`` that Op 2 runs
for the other steps and the BF16 weight itself keep their bits. The copy's kernels compile when it is built, and
where they are switched off the layer keeps no copy.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (  # noqa: E402
    mxfp8_lowm_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (  # noqa: E402
    k31_low_m_linear,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (  # noqa: E402
    mxfp8_prewarm_project,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (  # noqa: E402
    dequantize_mxfp8,
    mxfp8_scales_to_r128c4,
    quantize_mxfp8_reference,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

ENV = modeling.ENV_MLA_Q_MXFP8_MAX_ROWS
# K3.1's MLA query: 96 heads x (128 nope + 64 rope) from the 1536-wide latent query; 512-wide KV latents.
HEADS, NOPE, ROPE, Q_LORA, KV_LORA = 96, 128, 64, 1536, 512
N = HEADS * (NOPE + ROPE)
BF = torch.bfloat16
BOUND = 32
# Rows up to the bound (decode rows, one, two and four verify blocks) and above it.
ROWS_ON, ROWS_ABOVE = (1, 6, 12, 24), 48
# Relative error of the MXFP8 projection: against the BF16 projection (weight and input rows both rounded to
# E4M3), and against the product of the two dequantized operands (the BF16 rounding of the output).
TOL_VS_BF16, TOL_VS_DEQUANTIZED = 0.06, 0.02


def _mla(bound: int = 0):
    """A ``K31MLA`` with the state its generation query chain reads, without the constructor; ``bound`` is the row
    bound its constructor would have read from the switch. The weights are seeded and the load's last step ran."""
    gen = torch.Generator(device="cuda").manual_seed(2026)
    mla = modeling.K31MLA.__new__(modeling.K31MLA)
    nn.Module.__init__(mla)
    mla.num_heads_tp = HEADS
    mla.num_heads_attn = modeling.padded_attention_heads(HEADS)
    mla.q_lora_rank, mla.kv_lora_rank = Q_LORA, KV_LORA
    mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.qk_head_dim = NOPE, ROPE, NOPE + ROPE
    # An FP8 latent pool, the only one the query chain runs over: how the chain pads ``q_pe`` depends on it.
    mla.mqa = SimpleNamespace(has_fp8_kv_cache=True)
    mla.q_b_proj = SimpleNamespace(
        weight=nn.Parameter(
            torch.randn((N, Q_LORA), device="cuda", dtype=BF, generator=gen) * 0.05,
            requires_grad=False,
        )
    )
    mla.k_b_proj_trans = nn.Parameter(
        torch.randn((HEADS, KV_LORA, NOPE), device="cuda", dtype=BF, generator=gen) * 0.05,
        requires_grad=False,
    )
    if bound:
        mla._q_b_mxfp8_max_rows = bound
    mla.finalize_decode_weights()
    return mla


def _rows(rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, Q_LORA), device="cuda", dtype=BF, generator=gen) * 0.5


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)).item()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _no_mxfp8(*_args, **_kwargs):
    raise AssertionError("the MXFP8 projection ran")


def test_a_layer_built_without_init_is_off() -> None:
    # As the tests of other parts build it.
    bare = modeling.K31MLA.__new__(modeling.K31MLA)
    assert bare._q_b_mxfp8_max_rows == 0
    assert bare._q_b_mxfp8_weight is None and bare._q_b_mxfp8_scale is None


def test_off_keeps_the_bf16_call(monkeypatch) -> None:
    mla = _mla()
    assert mla._q_b_mxfp8_max_rows == 0
    assert mla._q_b_mxfp8_weight is None and mla._q_b_mxfp8_scale is None
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    weight = mla.q_b_proj.weight
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _rows(rows, rows)
        ref = k31_low_m_linear(x, weight, None, True)
        assert torch.equal(_bits(mla._k31_gen_q_b(x)), _bits(ref))
        assert torch.equal(_bits(mla._k31_q_b(x)), _bits(ref))


def test_on_builds_the_copy_and_keeps_the_bf16_weight() -> None:
    off, on = _mla(), _mla(BOUND)
    assert on._q_b_mxfp8_weight.dtype == torch.float8_e4m3fn
    assert on._q_b_mxfp8_weight.shape == on.q_b_proj.weight.shape == (N, Q_LORA)
    assert on._q_b_mxfp8_scale.dtype == torch.uint8
    assert on._q_b_mxfp8_scale.numel() == N * (Q_LORA // 32)
    # The BF16 weight (Op 1, Op 2 and steps above the bound read it) is today's.
    assert torch.equal(_bits(on.q_b_proj.weight), _bits(off.q_b_proj.weight))
    # The copy is the reference quantization of that weight.
    ref_values, ref_scales = quantize_mxfp8_reference(on.q_b_proj.weight.data)
    assert torch.equal(on._q_b_mxfp8_weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(on._q_b_mxfp8_scale, mxfp8_scales_to_r128c4(ref_scales))
    # A second weight load builds the copy of the weight as it is then (twice the first: the same E4M3 values, other
    # scales), not the first load's.
    copy, scale = on._q_b_mxfp8_weight, on._q_b_mxfp8_scale
    on.q_b_proj.weight.data.mul_(2)
    on.finalize_decode_weights()
    assert on._q_b_mxfp8_weight is not copy and on._q_b_mxfp8_scale is not scale
    ref_values, ref_scales = quantize_mxfp8_reference(on.q_b_proj.weight.data)
    assert torch.equal(on._q_b_mxfp8_weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(on._q_b_mxfp8_scale, mxfp8_scales_to_r128c4(ref_scales))
    assert not torch.equal(on._q_b_mxfp8_scale, scale)


def test_no_copy_where_its_kernels_do_not_serve(monkeypatch) -> None:
    # TRTLLM_K31_MXFP8_LOWM=0: the MXFP8 projection would quantize the rows and run the general MXFP8 GEMM, with
    # nothing compiled at load. The layer keeps no copy and its BF16 call, and a load under it drops the copy of an
    # earlier load.
    on = _mla(BOUND)
    assert on._q_b_mxfp8_weight is not None
    monkeypatch.setenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM, "0")
    on.finalize_decode_weights()
    assert on._q_b_mxfp8_weight is None and on._q_b_mxfp8_scale is None
    mla = _mla(BOUND)
    assert mla._q_b_mxfp8_max_rows == BOUND
    assert mla._q_b_mxfp8_weight is None and mla._q_b_mxfp8_scale is None
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    x = _rows(6, 6)
    assert torch.equal(_bits(mla._k31_gen_q_b(x)), _bits(mla._k31_q_b(x)))
    # A weight off the GPU: no copy, and nothing is quantized for one.
    monkeypatch.delenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM)
    monkeypatch.setattr(modeling, "mxfp8_quantize_weight", _no_mxfp8)
    mla.q_b_proj = SimpleNamespace(
        weight=nn.Parameter(mla.q_b_proj.weight.data.cpu(), requires_grad=False)
    )
    mla.finalize_decode_weights()
    assert mla._q_b_mxfp8_weight is None and mla._q_b_mxfp8_scale is None


def test_on_generation_matches_shape_and_tolerance(monkeypatch) -> None:
    off, on = _mla(), _mla(BOUND)
    w_dq = dequantize_mxfp8(on._q_b_mxfp8_weight, on._q_b_mxfp8_scale)
    for rows in ROWS_ON:
        x = _rows(rows, rows)
        ref, out = off._k31_gen_q_b(x), on._k31_gen_q_b(x)
        assert out.shape == ref.shape == (rows, N) and out.dtype == ref.dtype == BF
        assert _rel_err(out, ref) < TOL_VS_BF16, f"rows={rows}"
        assert not torch.equal(_bits(out), _bits(ref))
        xq, xs = quantize_mxfp8_reference(x)
        exact = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xs)) @ w_dq.t()
        assert _rel_err(out, exact) < TOL_VS_DEQUANTIZED, f"rows={rows}"
    # Above the bound the step is the BF16 call's, bit for bit, and so is the q_b Op 2 runs for the other steps
    # (``DeferredQB.project``) at any row count.
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    x = _rows(ROWS_ABOVE, ROWS_ABOVE)
    assert torch.equal(_bits(on._k31_gen_q_b(x)), _bits(off._k31_gen_q_b(x)))
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _rows(rows, 300 + rows)
        assert torch.equal(_bits(on._k31_q_b(x)), _bits(off._k31_q_b(x)))


@pytest.mark.parametrize("rows, within", [(6, True), (ROWS_ABOVE, False)], ids=["bound", "above"])
def test_on_the_query_chain_reads_the_copy(monkeypatch, rows: int, within: bool) -> None:
    """The generation path with the query chain beside the indexer (run on one stream here): the latent query the
    attention call gets is the W_UK absorption of the MXFP8 ``q_b`` up to the bound, of the BF16 one above it."""
    seen = {}

    def fake_rope(fused_q, q_pe, latent_cache, md, cu_q, cu_kv, counter, bmm1, bmm2, q8):
        seen["q_pe"] = q_pe.clone()

    def fake_attention(fused_q, md, **kwargs):
        # The value exchange served the step: the output buffer is the result.
        seen["latent_query"] = fused_q.view(rows, -1, KV_LORA + ROPE)[:, :HEADS, :KV_LORA].clone()
        return None

    monkeypatch.setattr(modeling, "helix_mla_predict", lambda *_a, **_kw: None)
    step = SimpleNamespace(num_contexts=0, num_tokens=rows, num_seqs=1, is_ragged_verify=False)
    x = _rows(rows, 400 + rows)
    got = {}
    for name, bound in (("off", 0), ("on", BOUND)):
        mla = _mla(bound)
        mla.aux_stream = None
        mla.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        mla._rope_generation = fake_rope
        mla._attn_forward_gen = fake_attention
        output = torch.zeros((rows, 8), device="cuda", dtype=BF)
        assert mla._forward_generation_beside_indexer(x, step, output, None, {}) is output
        got[name] = (seen.pop("latent_query"), seen.pop("q_pe"), mla)
    (off_latent, off_pe, _), (on_latent, on_pe, on) = got["off"], got["on"]
    assert on_latent.shape == off_latent.shape == (rows, HEADS, KV_LORA)
    if not within:
        assert torch.equal(_bits(on_latent), _bits(off_latent))
        assert torch.equal(_bits(on_pe), _bits(off_pe))
        return
    # The rope half is the MXFP8 projection's columns themselves.
    projected = on._k31_gen_q_b(x).view(rows, HEADS, NOPE + ROPE)
    assert torch.equal(_bits(on_pe[:, :HEADS]), _bits(projected[..., NOPE:]))
    assert not on_pe[:, HEADS:].any()
    assert not torch.equal(_bits(on_latent), _bits(off_latent))
    assert _rel_err(on_latent, off_latent) < TOL_VS_BF16


def test_on_replays_in_a_cuda_graph() -> None:
    on = _mla(BOUND)
    x = _rows(6, 1)
    eager = on._k31_gen_q_b(x).clone()
    torch.cuda.synchronize()
    g_in = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = on._k31_gen_q_b(g_in)
    g_in.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(g_out), _bits(eager))


def _compiled_kernels() -> list:
    """How many kernels each builder of the MXFP8 few-row GEMM has compiled in this process."""
    return [
        builder.cache_info().currsize
        for builder in (
            mxfp8_lowm_gemm._compiled_low_kernel,
            mxfp8_lowm_gemm._compiled_mid_kernel,
            mxfp8_lowm_gemm._compiled_mid_quant,
        )
    ]


def test_on_compiles_its_kernels_at_load() -> None:
    bound = 3 * BOUND  # past the few-row kernel's rows: the bound also covers the two-kernel tactic
    mla = _mla(bound)
    compiled = _compiled_kernels()
    assert all(compiled), compiled
    for rows in range(1, bound + 1):
        mla._k31_gen_q_b(_rows(rows, rows))
    torch.cuda.synchronize()
    assert _compiled_kernels() == compiled
    # Warming the same weight again compiles nothing.
    assert mxfp8_prewarm_project(mla._q_b_mxfp8_weight, mla._q_b_mxfp8_scale, bound) > 0
    assert _compiled_kernels() == compiled

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's opt-in MXFP8 KDA [q | k | v | g] projection (``TRTLLM_K31_KDA_QKVG_MXFP8_MAX_ROWS``), on one
KDA layer of the TP 8 layout and one sm_103 GPU.

Off (the default) the layer builds no MXFP8 copy and its decode and verify projections are the bits of the layout's
low-M plan. On, steps of up to the row bound run the family's MXFP8 projection on a copy quantized from the BF16
weight: the same shapes, within the MXFP8 tolerance of the BF16 projection; larger steps, the gate pair and the BF16
weight itself keep their bits. The copy's kernels compile when it is built, so no step compiles one.

On the copy, the verify's GEMM at the row counts whose few-row tactic keeps a shallower weight ring than the kernel's
shared memory holds (6 and 12 rows of this weight) passes the tactic with the deepest ring
(``TRTLLM_K31_KDA_QKVG_MXFP8_DEEP_RING``, on unless 0, false, no or off) and launches its kernel: the tactic of the row
counts beside them, and the same bits. The one-token decode's GEMM passes no tactic, and a call of the family's
projection that passes no tactic launches the kernel's own.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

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
    k31_planned_projection,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (  # noqa: E402
    mxfp8_deep_ring_tactics,
    mxfp8_prewarm_project,
    mxfp8_project,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (  # noqa: E402
    dequantize_mxfp8,
    mxfp8_scales_to_r128c4,
    quantize_mxfp8_reference,
)
from tensorrt_llm.mapping import Mapping  # noqa: E402

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

ENV = modeling.ENV_KDA_QKVG_MXFP8_MAX_ROWS
DEEP_RING_ENV = modeling.ENV_KDA_QKVG_MXFP8_DEEP_RING
HIDDEN, TP, HEADS, HEAD_DIM = 7168, 8, 96, 128
LOCAL_D = HEADS // TP * HEAD_DIM
BF = torch.bfloat16
BOUND = 32
# Rows up to the bound (decode rows, one and two verify blocks) and above it.
ROWS_ON, ROWS_ABOVE = (1, 6, 12, 24), 48
# Relative error of the MXFP8 projection: against the BF16 projection (weight and input rows both rounded to
# E4M3), and against the product of the two dequantized operands (the BF16 rounding of the output).
TOL_VS_BF16, TOL_VS_DEQUANTIZED = 0.06, 0.02
# The row counts of this weight whose own few-row tactic keeps a shallower weight ring than fits, each with that
# ring's depth and the deepest one.
DEEP_RING_DEPTHS = {6: (6, 12), 12: (6, 11)}
# Verify batches (requests, rows of a request) of 6, 12 and 24 rows.
VERIFY_ON = ((1, 6), (2, 6), (4, 6))


def _kda(monkeypatch, env_value=None, deep_ring=None):
    """One finalized KDA layer of the TP 8 layout with seeded weights; ``env_value`` sets the switch for its
    construction only, ``deep_ring`` the deepest-ring switch for its build only (None: unset, its default)."""
    monkeypatch.setattr(modeling, "tp_allreduce", lambda *_a, **_kw: None)
    if env_value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env_value)
    if deep_ring is None:
        monkeypatch.delenv(DEEP_RING_ENV, raising=False)
    else:
        monkeypatch.setenv(DEEP_RING_ENV, deep_ring)
    cfg = SimpleNamespace(
        hidden_size=HIDDEN,
        rms_norm_eps=1e-6,
        linear_attn_config={
            "num_heads": HEADS,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
        },
    )
    kda = modeling.K31KDALinearAttention(
        cfg,
        layer_idx=1,
        mapping=Mapping(world_size=TP, rank=0, tp_size=TP),
        aux_stream=torch.cuda.Stream(),
    ).to("cuda")
    monkeypatch.delenv(ENV, raising=False)
    gen = torch.Generator(device="cuda").manual_seed(2026)
    for proj in (
        kda.q_proj,
        kda.k_proj,
        kda.v_proj,
        kda.g_proj,
        kda.f_a_proj,
        kda.b_proj,
        kda.f_b_proj,
        kda.o_proj,
    ):
        proj.weight.data.copy_(
            torch.randn(proj.weight.shape, device="cuda", dtype=BF, generator=gen) * 0.05
        )
    kda.finalize_decode_weights()
    monkeypatch.delenv(DEEP_RING_ENV, raising=False)
    return kda


def _rows(rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, HIDDEN), device="cuda", dtype=BF, generator=gen) * 0.5


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)).item()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def test_a_layer_built_without_init_is_off() -> None:
    # As the tests of other parts build it.
    bare = modeling.K31KDALinearAttention.__new__(modeling.K31KDALinearAttention)
    assert bare._qkvg_mxfp8_max_rows == 0
    assert bare._qkvg_mxfp8_weight is None and bare._qkvg_mxfp8_scale is None
    assert bare._qkvg_mxfp8_verify_tactics == {}


def test_off_keeps_the_bf16_plan(monkeypatch) -> None:
    kda = _kda(monkeypatch)
    assert kda._qkvg_mxfp8_max_rows == 0
    assert kda._qkvg_mxfp8_weight is None and kda._qkvg_mxfp8_scale is None
    assert kda._qkvg_mxfp8_verify_tactics == {}

    def _no_mxfp8(*_args, **_kwargs):
        raise AssertionError("the MXFP8 projection ran with the switch off")

    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    weight, plan = kda._qkvg_proj_weight, kda._k31_low_m_plan
    assert weight.dtype == BF and weight.shape == (4 * LOCAL_D, HIDDEN)
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _rows(rows, rows)
        assert torch.equal(
            _bits(kda._decode_qkvg(x)), _bits(k31_low_m_linear(x, weight, plan, True))
        )
    for batch, block in ((2, 6), (2, 24)):
        x = _rows(batch * block, 100 + block).view(batch, block, HIDDEN)
        q, k, v, _fg, _beta, og = kda._project_verify_inputs(x, batch * block)
        ref = k31_planned_projection(x, weight, plan, True)
        assert torch.equal(_bits(torch.cat((q, k, v, og), dim=-1)), _bits(ref))


def test_on_builds_the_copy_and_keeps_the_bf16_weight(monkeypatch) -> None:
    off = _kda(monkeypatch)
    on = _kda(monkeypatch, str(BOUND))
    assert on._qkvg_mxfp8_max_rows == BOUND
    n = 4 * LOCAL_D
    assert on._qkvg_mxfp8_weight.dtype == torch.float8_e4m3fn
    assert on._qkvg_mxfp8_weight.shape == on._qkvg_proj_weight.shape == (n, HIDDEN)
    assert on._qkvg_mxfp8_scale.dtype == torch.uint8
    assert on._qkvg_mxfp8_scale.numel() == n * (HIDDEN // 32)
    # The BF16 weight (prefill and steps above the bound read it) and the projections' row views are today's.
    assert torch.equal(_bits(on._qkvg_proj_weight), _bits(off._qkvg_proj_weight))
    assert on.q_proj.weight.data_ptr() == on._qkvg_proj_weight.data_ptr()
    # The copy is the reference quantization of that weight.
    ref_values, ref_scales = quantize_mxfp8_reference(on._qkvg_proj_weight)
    assert torch.equal(on._qkvg_mxfp8_weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(on._qkvg_mxfp8_scale, mxfp8_scales_to_r128c4(ref_scales))


def test_no_copy_where_the_few_row_kernels_are_off(monkeypatch) -> None:
    # TRTLLM_K31_MXFP8_LOWM=0: the MXFP8 projection would quantize the rows and run the general MXFP8 GEMM, with
    # nothing compiled at load. The layer keeps no copy and its calls are the BF16 plan's.
    monkeypatch.setenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM, "0")
    kda = _kda(monkeypatch, str(BOUND))
    assert kda._qkvg_mxfp8_max_rows == BOUND
    assert kda._qkvg_mxfp8_weight is None and kda._qkvg_mxfp8_scale is None
    assert kda._qkvg_mxfp8_verify_tactics == {}

    def _no_mxfp8(*_args, **_kwargs):
        raise AssertionError("the MXFP8 projection ran without a copy")

    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    weight, plan = kda._qkvg_proj_weight, kda._k31_low_m_plan
    for rows in ROWS_ON:
        x = _rows(rows, rows)
        assert torch.equal(
            _bits(kda._decode_qkvg(x)), _bits(k31_low_m_linear(x, weight, plan, True))
        )


def test_on_decode_matches_shapes_and_tolerance(monkeypatch) -> None:
    off = _kda(monkeypatch)
    on = _kda(monkeypatch, str(BOUND))
    w_dq = dequantize_mxfp8(on._qkvg_mxfp8_weight, on._qkvg_mxfp8_scale)
    for rows in ROWS_ON:
        x = _rows(rows, rows)
        ref, out = off._decode_qkvg(x), on._decode_qkvg(x)
        assert out.shape == ref.shape == (rows, 4 * LOCAL_D) and out.dtype == ref.dtype == BF
        assert _rel_err(out, ref) < TOL_VS_BF16, f"rows={rows}"
        xq, xs = quantize_mxfp8_reference(x)
        exact = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xs)) @ w_dq.t()
        assert _rel_err(out, exact) < TOL_VS_DEQUANTIZED, f"rows={rows}"
    # Above the bound the step is the BF16 plan's, bit for bit.
    x = _rows(ROWS_ABOVE, ROWS_ABOVE)
    assert torch.equal(_bits(on._decode_qkvg(x)), _bits(off._decode_qkvg(x)))


def test_on_verify_matches_shapes_and_tolerance(monkeypatch) -> None:
    off = _kda(monkeypatch)
    on = _kda(monkeypatch, str(BOUND))
    for batch, block, within in ((1, 6, True), (2, 6, True), (4, 8, True), (2, 24, False)):
        rows = batch * block
        x = _rows(rows, 200 + rows).view(batch, block, HIDDEN)
        ref = off._project_verify_inputs(x, rows)
        out = on._project_verify_inputs(x, rows)
        for got, want in zip(out, ref, strict=True):
            assert got.shape == want.shape and got.dtype == want.dtype
        q, k, v, fg, beta, og = out
        rq, rk, rv, rfg, rbeta, rog = ref
        # The gate pair is not part of the switch.
        assert torch.equal(_bits(fg), _bits(rfg)) and torch.equal(_bits(beta), _bits(rbeta))
        qkvg, rqkvg = torch.cat((q, k, v, og), dim=-1), torch.cat((rq, rk, rv, rog), dim=-1)
        if within:
            assert _rel_err(qkvg, rqkvg) < TOL_VS_BF16, f"rows={rows}"
            assert not torch.equal(_bits(qkvg), _bits(rqkvg))
        else:
            assert torch.equal(_bits(qkvg), _bits(rqkvg))


def test_on_replays_in_a_cuda_graph(monkeypatch) -> None:
    on = _kda(monkeypatch, str(BOUND))
    x = _rows(6, 1)
    eager = on._decode_qkvg(x).clone()
    eager_verify = torch.cat(on._project_verify_inputs(x.view(1, 6, HIDDEN), 6)[:3], dim=-1).clone()
    torch.cuda.synchronize()
    g_in = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = on._decode_qkvg(g_in)
        g_verify = torch.cat(on._project_verify_inputs(g_in.view(1, 6, HIDDEN), 6)[:3], dim=-1)
    g_in.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(g_out), _bits(eager))
    assert torch.equal(_bits(g_verify), _bits(eager_verify))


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


def test_on_compiles_its_kernels_at_load(monkeypatch) -> None:
    bound = 2 * BOUND  # past the few-row kernel's rows: the bound also covers the two-kernel tactic
    kda = _kda(monkeypatch, str(bound))
    compiled = _compiled_kernels()
    assert all(compiled), compiled
    for rows in range(1, bound + 1):
        kda._decode_qkvg(_rows(rows, rows))
    torch.cuda.synchronize()
    assert _compiled_kernels() == compiled
    # Warming the same weight again compiles nothing.
    assert mxfp8_prewarm_project(kda._qkvg_mxfp8_weight, kda._qkvg_mxfp8_scale, bound) > 0
    assert _compiled_kernels() == compiled


def _verify_qkvg(kda, x: torch.Tensor) -> torch.Tensor:
    """The [q | k | v | g] outputs of the layer's verify projections over ``x`` [B, T, hidden]."""
    q, k, v, _fg, _beta, og = kda._project_verify_inputs(x, x.shape[0] * x.shape[1])
    return torch.cat((q, k, v, og), dim=-1)


def _own_tactics(kda) -> dict:
    """The few-row kernel's own tactic for the layer's MXFP8 copy at each row count up to the bound."""
    n, k = kda._qkvg_mxfp8_weight.shape
    return {rows: mxfp8_lowm_gemm.select_lowm_tactic(rows, n, k) for rows in range(1, BOUND + 1)}


def _passed_tactics(monkeypatch, kda) -> dict:
    """The tactic each of the layer's decode and verify [q | k | v | g] GEMMs on the copy passes to the family's
    MXFP8 projection, by row count: the decodes of ``ROWS_ON``, then the verifies of ``VERIFY_ON``."""
    passed = {}
    project = modeling.mxfp8_project

    def _spy(x, weight, scale, *, tactic=None):
        passed.setdefault(x.numel() // x.shape[-1], []).append(tactic)
        return project(x, weight, scale, tactic=tactic)

    monkeypatch.setattr(modeling, "mxfp8_project", _spy)
    for rows in ROWS_ON:
        kda._decode_qkvg(_rows(rows, rows))
    for batch, block in VERIFY_ON:
        rows = batch * block
        kda._project_verify_inputs(_rows(rows, rows).view(batch, block, HIDDEN), rows)
    monkeypatch.setattr(modeling, "mxfp8_project", project)
    return passed


def _launched(monkeypatch, weight: torch.Tensor) -> list:
    """Spy on the few-row kernel's builder; the list returned collects, from here on and in launch order, the
    tactic of every kernel launched for a weight of the shape of ``weight``."""
    launched = []
    compiled = mxfp8_lowm_gemm._compiled_low_kernel
    shape = tuple(weight.shape)

    def _spy(n, k, tactic, use_pdl, preq):
        if (n, k) == shape:
            launched.append(tactic)
        return compiled(n, k, tactic, use_pdl, preq)

    monkeypatch.setattr(mxfp8_lowm_gemm, "_compiled_low_kernel", _spy)
    return launched


def test_no_tactic_launches_the_kernels_own(monkeypatch) -> None:
    # What every other caller of the family's projection does: with no tactic passed, the kernel launched is the
    # one of the few-row kernel's own tactic for the row count, the very object of its selection.
    kda = _kda(monkeypatch, str(BOUND))
    weight, scale = kda._qkvg_mxfp8_weight, kda._qkvg_mxfp8_scale
    own = _own_tactics(kda)
    launched = _launched(monkeypatch, weight)
    for rows, (depth, _deepest) in DEEP_RING_DEPTHS.items():
        launched.clear()
        mxfp8_project(_rows(rows, rows), weight, scale)
        assert len(launched) == 1 and launched[0] is own[rows], f"rows={rows}"
        assert own[rows].a_stages == depth, f"rows={rows}"


def test_a_passed_tactic_is_the_launched_kernels(monkeypatch) -> None:
    # The tactic passed to the family's projection is the one of the kernel it launches. So the layer's verify
    # launches the deepest ring; its one-token decode launches the few-row kernel's own for the row count (the
    # very object of its selection), as both do with the switch off.
    on = _kda(monkeypatch, str(BOUND))
    off = _kda(monkeypatch, str(BOUND), deep_ring="0")
    weight, scale = on._qkvg_mxfp8_weight, on._qkvg_mxfp8_scale
    own, deep = _own_tactics(on), on._qkvg_mxfp8_verify_tactics
    launched = _launched(monkeypatch, weight)
    for rows, (depth, deepest) in DEEP_RING_DEPTHS.items():
        assert (own[rows].a_stages, deep[rows].a_stages) == (depth, deepest), f"rows={rows}"
        x = _rows(rows, rows)
        launched.clear()
        mxfp8_project(x, weight, scale, tactic=deep[rows])
        assert launched == [deep[rows]], f"rows={rows}"
        launched.clear()
        _verify_qkvg(on, x.view(rows // 6, 6, HIDDEN))
        assert launched == [deep[rows]], f"rows={rows}"
        launched.clear()
        on._decode_qkvg(x)
        off._decode_qkvg(x)
        _verify_qkvg(off, x.view(rows // 6, 6, HIDDEN))
        assert len(launched) == 3 and all(t is own[rows] for t in launched), f"rows={rows}"


def test_deep_ring_tactics_are_the_neighbouring_rows(monkeypatch) -> None:
    on = _kda(monkeypatch, str(BOUND))
    own, deep = _own_tactics(on), on._qkvg_mxfp8_verify_tactics
    assert sorted(deep) == sorted(DEEP_RING_DEPTHS)
    for rows, (depth, deepest) in DEEP_RING_DEPTHS.items():
        assert (own[rows].a_stages, deep[rows].a_stages) == (depth, deepest), f"rows={rows}"
        # The depth of the weight ring alone differs from the row count's own tactic, and the result is the
        # tactic the row counts beside it run: no kernel of its own.
        assert deep[rows] == dataclasses.replace(own[rows], a_stages=deepest), f"rows={rows}"
        assert deep[rows] == own[rows - 1] == own[rows + 1], f"rows={rows}"
    # The same row counts at the largest bound the switch takes: the two-kernel tactic's rows keep their own.
    weight, scale = on._qkvg_mxfp8_weight, on._qkvg_mxfp8_scale
    assert mxfp8_deep_ring_tactics(weight, scale, mxfp8_lowm_gemm.MAX_M) == deep


def test_the_verify_passes_the_deep_ring_tactics(monkeypatch) -> None:
    on = _kda(monkeypatch, str(BOUND))
    deep = on._qkvg_mxfp8_verify_tactics
    assert sorted(deep) == sorted(DEEP_RING_DEPTHS)
    # One decode at 1 row; a decode, then a verify at 6, 12 and 24 rows. The decode passes no tactic.
    assert _passed_tactics(monkeypatch, on) == {
        1: [None],
        6: [None, deep[6]],
        12: [None, deep[12]],
        24: [None] * 2,
    }


def test_deep_ring_switch_off_passes_no_tactic(monkeypatch) -> None:
    own = _kda(monkeypatch, str(BOUND), deep_ring="0")
    assert own._qkvg_mxfp8_weight is not None and own._qkvg_mxfp8_verify_tactics == {}
    assert _passed_tactics(monkeypatch, own) == {
        1: [None],
        6: [None] * 2,
        12: [None] * 2,
        24: [None] * 2,
    }


@pytest.mark.parametrize(
    "value, on", ((None, True), ("", True), ("1", True), ("0", False), ("off", False))
)
def test_deep_ring_switch_values(monkeypatch, value, on) -> None:
    # Unset, empty and 1 are on; 0 and off (as false and no) are off.
    kda = _kda(monkeypatch, str(BOUND), deep_ring=value)
    assert kda._qkvg_mxfp8_weight is not None
    assert sorted(kda._qkvg_mxfp8_verify_tactics) == (sorted(DEEP_RING_DEPTHS) if on else [])
    # On or off, a dict of the layer's own: the read-only mapping is the class-level default alone.
    assert type(kda._qkvg_mxfp8_verify_tactics) is dict


def test_deep_ring_keeps_the_bits(monkeypatch) -> None:
    on = _kda(monkeypatch, str(BOUND))
    own = _kda(monkeypatch, str(BOUND), deep_ring="0")
    assert sorted(on._qkvg_mxfp8_verify_tactics) == sorted(DEEP_RING_DEPTHS)
    assert own._qkvg_mxfp8_verify_tactics == {}
    weight, scale = on._qkvg_mxfp8_weight, on._qkvg_mxfp8_scale
    assert torch.equal(weight.view(torch.uint8), own._qkvg_mxfp8_weight.view(torch.uint8))
    assert torch.equal(scale, own._qkvg_mxfp8_scale)
    for rows in range(1, BOUND + 1):
        x = _rows(rows, 300 + rows)
        ref = own._decode_qkvg(x)
        assert torch.equal(_bits(on._decode_qkvg(x)), _bits(ref)), f"rows={rows}"
        # The projection itself, with the tactic the layer's verify passes at the row count and without one.
        tactic = on._qkvg_mxfp8_verify_tactics.get(rows)
        with_tactic = mxfp8_project(x, weight, scale, tactic=tactic)
        assert torch.equal(_bits(with_tactic), _bits(ref)), f"rows={rows}"
        assert torch.equal(_bits(mxfp8_project(x, weight, scale)), _bits(ref)), f"rows={rows}"
    for batch, block in VERIFY_ON:
        rows = batch * block
        x = _rows(rows, 400 + rows).view(batch, block, HIDDEN)
        got = on._project_verify_inputs(x, rows)
        want = own._project_verify_inputs(x, rows)
        for out, ref in zip(got, want, strict=True):
            assert torch.equal(_bits(out), _bits(ref)), f"rows={rows}"


@pytest.mark.parametrize("rows", sorted(DEEP_RING_DEPTHS))
def test_deep_ring_keeps_the_bits_in_a_cuda_graph(monkeypatch, rows) -> None:
    on = _kda(monkeypatch, str(BOUND))
    own = _kda(monkeypatch, str(BOUND), deep_ring="0")
    assert rows in on._qkvg_mxfp8_verify_tactics and own._qkvg_mxfp8_verify_tactics == {}
    batch = rows // 6
    # The graph's input stays alive for its replays.
    g_in = torch.zeros((rows, HIDDEN), device="cuda", dtype=BF)
    on._decode_qkvg(g_in)
    _verify_qkvg(on, g_in.view(batch, 6, HIDDEN))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_decode = on._decode_qkvg(g_in)
        g_verify = _verify_qkvg(on, g_in.view(batch, 6, HIDDEN))
    for seed in (500, 501, 502):
        x = _rows(rows, seed + rows)
        ref_decode = own._decode_qkvg(x)
        ref_verify = _verify_qkvg(own, x.view(batch, 6, HIDDEN))
        g_in.copy_(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(g_decode), _bits(ref_decode)), f"seed={seed}"
        assert torch.equal(_bits(g_verify), _bits(ref_verify)), f"seed={seed}"

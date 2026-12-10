# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 oproj_allreduce_push entry on one GB300 tray (four MPI ranks).

Every rank builds the engine `AllReduce` module the target builds for the attention TP group (bf16,
MNNVL forced: one tray).

On a sample of its cells (``sample_cells``; sm_103, sm_107), every rank regenerates every rank's
o_proj input and weight shard from the cell's seed, calls the entry and gates it against the
reference over all four ranks. Where the push does not serve the call, the result is the current
target path (`F.linear` + `allreduce_module`) bit for bit.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx
environment.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the push chain is a CuTe DSL kernel pair", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.oproj_allreduce_push import (  # noqa: E402, E501
    oproj_allreduce_push,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    bf16_deviation,
    on_ranks,
    pickle_by_value,
    run_per_rank,
    sample_cells,
    tray_allreduce,
)
from _validating import validating  # noqa: E402 — needs the path declared above

pickle_by_value(__name__)

WORLD = 4


def _marks(marks):
    """Apply a list of marks (``on_ranks``) to one test."""

    def apply(fn):
        for mark in marks:
            fn = mark(fn)
        return fn

    return apply


# Gate in bf16 ulps against the fp32 sum of the fp32 products rounded once. The op rounds each
# rank's partial to bf16 before the sum (as the target's o_proj + all-reduce does): up to half an
# ulp of each partial, which is at most the row's scale, plus the final rounding.
ELEMENT_ULP, RMS_ULP = 0.5 * WORLD + 1.0, 1.0


def _inputs(spec: dict, seed: int):
    """Every rank's input and weight shard, in rank order: identical on every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, k, hidden = spec["rows"], spec["k"], spec["hidden"]
    xs = [
        torch.randn(rows, k, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(WORLD)
    ]
    ws = [
        (torch.randn(hidden, k, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
        for _ in range(WORLD)
    ]
    return xs, ws


def _rank_cell(spec: dict, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm import oproj_allreduce_push as opm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
        allreduce_module,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    _, ar = tray_allreduce(rank, WORLD, gpus_per_node=4)
    assert ar.mnnvl_allreduce is not None, "MNNVL was not built on this tray"

    xs, ws = _inputs(spec, seed)
    x, w = xs[rank], ws[rank]
    with torch.inference_mode():
        with validating(oproj_allreduce_push):
            out = oproj_allreduce_push(x, w, ar)
        current = allreduce_module(torch.nn.functional.linear(x, w), ar, 0, None, None)
        ref = oproj_allreduce_push.reference(xs, ws, ar)
        element, rms = bf16_deviation(out, ref)
    return dict(
        rank=rank,
        shape=tuple(out.shape),
        served=opm.push_serves(x, w, ar),
        element_ulp=element,
        rms_ulp=rms,
        current_equal=bool(torch.equal(out.view(torch.int16), current.view(torch.int16))),
    )


CELLS = sample_cells(oproj_allreduce_push.CELLS, size_key="rows")[:2]


@_marks(on_ranks(WORLD, 103, 107))
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "cell",
    CELLS,
    ids=[c.why[4:72] for c in CELLS],
)
def test_certified_cells(cell, mpi_pool_executor) -> None:
    spec = cell.spec
    assert spec["world"] == WORLD
    seed = zlib.crc32(cell.why.encode()) % 2**31
    results = run_per_rank(mpi_pool_executor, _rank_cell, spec, seed, world=WORLD)
    for r in results:
        assert r["shape"] == (spec["rows"], spec["hidden"]), r
        assert r["element_ulp"] <= ELEMENT_ULP and r["rms_ulp"] <= RMS_ULP, r
        # The fallback is the current target path itself.
        assert r["served"] or r["current_equal"], r


_SPLITK_SPECS = (
    ("tp16_m8_splitk2", dict(world=4, rows=8, k=768, hidden=7168)),
    ("tp8_m54_splitk2", dict(world=4, rows=54, k=1536, hidden=7168)),
    ("dense_l0_tp8_m8", dict(world=4, rows=8, k=4224, hidden=7168)),
    ("dense_l0_tp8_m16", dict(world=4, rows=16, k=4224, hidden=7168)),
    ("dense_l0_tp8_m48", dict(world=4, rows=48, k=4224, hidden=7168)),
    ("dense_l0_tp16_m8", dict(world=4, rows=8, k=2112, hidden=7168)),
    ("dense_l0_tp16_m16", dict(world=4, rows=16, k=2112, hidden=7168)),
    ("dense_l0_tp32_m8", dict(world=4, rows=8, k=1056, hidden=7168)),
)


@_marks(on_ranks(WORLD, 103, 107))
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("name,spec", _SPLITK_SPECS, ids=[s[0] for s in _SPLITK_SPECS])
def test_splitk_push_cells(name, spec, mpi_pool_executor) -> None:
    seed = zlib.crc32(name.encode()) % 2**31
    results = run_per_rank(mpi_pool_executor, _rank_cell, spec, seed, world=WORLD)
    for r in results:
        assert r["served"], r
        assert r["shape"] == (spec["rows"], spec["hidden"]), r
        assert r["element_ulp"] <= ELEMENT_ULP and r["rms_ulp"] <= RMS_ULP, r


# The push chain on an MXFP8 weight (the copy a target quantizes from its BF16 o_proj weight): K of the attention
# TP 8 shard, over the row counts of the MXFP8 push GEMM's tactics and one past its last row.
_MXFP8_SPECS = (
    ("tp8_m1_mxfp8", dict(world=4, rows=1, k=1536, hidden=7168)),
    ("tp8_m8_mxfp8", dict(world=4, rows=8, k=1536, hidden=7168)),
    ("tp8_m24_mxfp8", dict(world=4, rows=24, k=1536, hidden=7168)),
    ("tp8_m48_mxfp8", dict(world=4, rows=48, k=1536, hidden=7168)),
    ("tp8_m96_mxfp8", dict(world=4, rows=96, k=1536, hidden=7168)),
    ("tp8_m128_mxfp8", dict(world=4, rows=128, k=1536, hidden=7168)),
    ("tp8_m129_mxfp8_fallback", dict(world=4, rows=129, k=1536, hidden=7168)),
)
# Relative error of the MXFP8 chain: against the sum of the products of the dequantized operands (the BF16
# rounding of each rank's partial and of the sum), and against the BF16 chain (weight and input rows rounded to E4M3).
MXFP8_TOL_VS_DEQUANTIZED, MXFP8_TOL_VS_BF16 = 0.02, 0.06


def _rank_mxfp8_cell(spec: dict, seed: int) -> dict:
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm import oproj_allreduce_push as opm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
        allreduce_module,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        mxfp8_project,
        mxfp8_quantize_weight,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    _, ar = tray_allreduce(rank, WORLD, gpus_per_node=4)
    assert ar.mnnvl_allreduce is not None, "MNNVL was not built on this tray"

    def rel(got: torch.Tensor, want: torch.Tensor) -> float:
        return ((got.float() - want.float()).norm() / (want.float().norm() + 1e-6)).item()

    def bits(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.contiguous().view(torch.int16)

    def compiled() -> list:
        return [
            builder.cache_info().currsize
            for builder in (
                mxfp8_lowm_gemm._compiled_low_ar_push_kernel,
                mxfp8_lowm_gemm._compiled_mid_ar_push_kernel,
                mxfp8_lowm_gemm._compiled_mid_quant,
                lamport_ar._compiled_finish,
            )
        ]

    xs, ws = _inputs(spec, seed)
    quantized = [mxfp8_quantize_weight(w) for w in ws]
    x, (w8, scale) = xs[rank], quantized[rank]
    # What a target does when it builds the copy: the chain's kernels compile here, for every row count.
    warmed = opm.prewarm_mxfp8_push(w8, scale, ar, opm.MXFP8_PUSH_MAX_ROWS)
    at_load = compiled()
    with torch.inference_mode():
        with validating(oproj_allreduce_push):
            out = oproj_allreduce_push(x, w8, ar, scale)
        again = oproj_allreduce_push(x, w8, ar, scale)
        compiled_at_load = compiled() == at_load
        current = allreduce_module(mxfp8_project(x, w8, scale), ar, 0, None, None)
        bf16_chain = oproj_allreduce_push(x, ws[rank], ar)
        acc = None
        with true_fp32_matmul():
            for x_r, (w_r, s_r) in zip(xs, quantized):
                x_values, x_scales = quantize_mxfp8_reference(x_r)
                x_dq = dequantize_mxfp8(x_values, mxfp8_scales_to_r128c4(x_scales))
                part = x_dq @ dequantize_mxfp8(w_r, s_r).t()
                acc = part if acc is None else acc + part
    return dict(
        rank=rank,
        shape=tuple(out.shape),
        dtype=str(out.dtype),
        served=opm.push_serves(x, w8, ar, scale),
        warmed=warmed,
        compiled_at_load=compiled_at_load,
        rel_dequantized=rel(out, acc),
        rel_bf16=rel(out, bf16_chain),
        repeat_equal=bool(torch.equal(bits(out), bits(again))),
        current_equal=bool(torch.equal(bits(out), bits(current))),
        crc=zlib.crc32(bits(out).cpu().numpy().tobytes()),
    )


@_marks(on_ranks(WORLD, 103, cutedsl=True))
@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("name,spec", _MXFP8_SPECS, ids=[s[0] for s in _MXFP8_SPECS])
def test_mxfp8_weight_push_cells(name, spec, mpi_pool_executor) -> None:
    seed = zlib.crc32(name.encode()) % 2**31
    results = run_per_rank(mpi_pool_executor, _rank_mxfp8_cell, spec, seed, world=WORLD)
    for r in results:
        assert r["shape"] == (spec["rows"], spec["hidden"]) and r["dtype"] == "torch.bfloat16", r
        # The MXFP8 push GEMM serves up to 128 rows; past them the op is the MXFP8 projection and the engine
        # all-reduce, bit for bit.
        assert r["served"] == (spec["rows"] <= 128), r
        assert r["served"] or r["current_equal"], r
        # The warm-up compiled the push GEMM and the finish the served call launched.
        assert r["warmed"] > 0, r
        assert r["compiled_at_load"] or not r["served"], r
        assert r["rel_dequantized"] <= MXFP8_TOL_VS_DEQUANTIZED, r
        assert r["rel_bf16"] <= MXFP8_TOL_VS_BF16, r
        assert r["repeat_equal"], r
    # Every rank holds the same bits.
    assert len({r["crc"] for r in results}) == 1, results

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU check of the family's ``mxfp8_quantize_weight``: a BF16 weight as the MXFP8 operands of ``mxfp8_project``.

No GPU and no kernel: the helper is the reference quantizer run a bounded number of rows at a time, with the scales
relaid to R128c4. ``mxfp8_prewarm_project`` compiles nothing for a weight off the GPU, and
``mxfp8_deep_ring_tactics`` names no tactic for it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
    mxfp8_deep_ring_tactics,
    mxfp8_prewarm_project,
    mxfp8_quantize_weight,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
    dequantize_mxfp8,
    mxfp8_scales_to_r128c4,
    quantize_mxfp8_reference,
)

pytestmark = pytest.mark.cpu_only


def _weight(n: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=gen) / k**0.5).to(torch.bfloat16)


@pytest.mark.parametrize("n, k, rows_per_chunk", [(300, 256, 128), (48, 512, 1024), (130, 96, 1)])
def test_is_the_reference_quantizer_in_r128c4(n, k, rows_per_chunk) -> None:
    weight = _weight(n, k, n + k)
    values, scales = mxfp8_quantize_weight(weight, rows_per_chunk=rows_per_chunk)

    assert values.dtype == torch.float8_e4m3fn and values.shape == (n, k)
    assert scales.dtype == torch.uint8 and scales.dim() == 1
    # R128c4: rows pad to 128 and the K / 32 scale columns to 4.
    assert scales.numel() == -(-n // 128) * 128 * -(-(k // 32) // 4) * 4
    ref_values, ref_scales = quantize_mxfp8_reference(weight)
    assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(scales, mxfp8_scales_to_r128c4(ref_scales))


def test_dequantizes_within_e4m3_rounding() -> None:
    n, k = 200, 512
    weight = _weight(n, k, 7)
    # Blocks of very different magnitude: each 32 inputs of a row carry their own scale.
    weight[:, 64:96] *= 1024.0
    weight[:, 128:160] /= 1024.0
    values, scales = mxfp8_quantize_weight(weight)
    restored = dequantize_mxfp8(values, scales)

    exact = weight.float()
    block_amax = exact.view(n, k // 32, 32).abs().amax(dim=-1, keepdim=True).expand(-1, -1, 32)
    # E4M3 keeps 3 mantissa bits (half an ulp is 2^-4 of the value); below its smallest normal the step is
    # 2^-9 of a scale that is under 2 * amax / 448.
    bound = exact.abs() * 2.0**-4 + block_amax.reshape(n, k) * 2.0**-17
    assert torch.all((restored - exact).abs() <= bound)
    assert ((restored - exact).norm() / exact.norm()).item() < 0.03


def test_leaves_the_weight_untouched_and_rejects_other_shapes() -> None:
    weight = _weight(40, 64, 3)
    before = weight.clone()
    mxfp8_quantize_weight(weight)
    assert torch.equal(weight.view(torch.int16), before.view(torch.int16))

    with pytest.raises(ValueError, match="multiple of 32"):
        mxfp8_quantize_weight(_weight(8, 48, 1))
    with pytest.raises(ValueError, match="multiple of 32"):
        mxfp8_quantize_weight(torch.zeros(64, dtype=torch.bfloat16))


def test_prewarm_compiles_nothing_off_the_gpu() -> None:
    values, scales = mxfp8_quantize_weight(_weight(128, 256, 7))
    assert mxfp8_prewarm_project(values, scales, 64) == 0


def test_no_deep_ring_tactics_off_the_gpu() -> None:
    values, scales = mxfp8_quantize_weight(_weight(128, 256, 7))
    assert mxfp8_deep_ring_tactics(values, scales, 64) == {}

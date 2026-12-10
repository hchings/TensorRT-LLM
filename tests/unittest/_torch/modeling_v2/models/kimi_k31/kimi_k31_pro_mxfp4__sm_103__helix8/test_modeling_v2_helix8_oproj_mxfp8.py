# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's opt-in MXFP8 attention output projection (``TRTLLM_K31_OPROJ_MXFP8_MAX_ROWS``), on one KDA
layer of the TP 8 layout, the MLA layer's output projection and one sm_103 GPU.

Off (the default) a layer builds no MXFP8 copy and hands the push chain its BF16 ``o_proj`` weight, as before the
switch. On, the layer keeps an MXFP8 copy quantized from the BF16 weight and hands the push chain that copy with
its scales at steps without a context request of up to the row bound; prefill and mixed steps, larger steps and the
BF16 weight itself are unchanged. The copy's push GEMMs and the chain's finish kernel compile when it is built.

One GPU: the push chain itself is not launched here (the all-reduce is a stand-in that only names the eight-rank
group). ``ops/comm/test_modeling_v2_oproj_allreduce_push.py`` and
``ops/norm/test_modeling_v2_oproj_push_attn_res_add_rmsnorm.py`` run it on an MXFP8 weight over four ranks.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (  # noqa: E402
    mxfp8_lowm_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.oproj_allreduce_push import (  # noqa: E402
    DEFAULT_ONE_SHOT_MAX_BYTES,
    MXFP8_PUSH_MAX_ROWS,
    prewarm_mxfp8_push,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (  # noqa: E402
    mxfp8_scales_to_r128c4,
    quantize_mxfp8_reference,
)
from tensorrt_llm.mapping import Mapping  # noqa: E402

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

ENV = modeling.ENV_OPROJ_MXFP8_MAX_ROWS
HIDDEN, TP, HEADS, HEAD_DIM = 7168, 8, 96, 128
LOCAL_D = HEADS // TP * HEAD_DIM
BF = torch.bfloat16
BOUND = 32
# Rows up to the bound (decode rows, one and two verify blocks) and above it, where the BF16 push chain serves.
ROWS_ON, ROWS_ABOVE = (1, 6, 12, 24, 32), 48
# The step's metadata as the output projection reads it: a step of decode and verify rows only.
GEN = SimpleNamespace(num_contexts=0)


def _group() -> SimpleNamespace:
    """A stand-in for the layer's all-reduce that names its MNNVL group (eight ranks, BF16): what the push chain
    reads to decide whether it serves a call. Nothing is launched through it."""
    mapping = Mapping(world_size=TP, rank=0, tp_size=TP)
    return SimpleNamespace(mnnvl_allreduce=SimpleNamespace(mapping=mapping, dtype=BF))


def _kda(monkeypatch, env_value=None):
    """One finalized KDA layer of the TP 8 layout with seeded weights and the stand-in all-reduce; ``env_value``
    sets the switch for its construction only."""
    group = _group()
    monkeypatch.setattr(modeling, "tp_allreduce", lambda *_a, **_kw: group)
    monkeypatch.delenv(modeling.ENV_KDA_QKVG_MXFP8_MAX_ROWS, raising=False)
    if env_value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env_value)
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
    return kda


def _core(rows: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(rows)
    return torch.randn((rows, LOCAL_D), device="cuda", dtype=BF, generator=gen) * 0.5


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _record_push(monkeypatch) -> list:
    """Replace the push chain by a recorder of its arguments (one GPU cannot launch it)."""
    calls = []

    def push(*args):
        calls.append(args)
        return args[0].new_zeros((args[0].shape[0], HIDDEN))

    monkeypatch.setattr(modeling, "oproj_allreduce_push", push)
    return calls


def _same_rows(got: torch.Tensor, x: torch.Tensor) -> bool:
    """Whether ``got`` is ``x`` or a view of all of it (the layer reshapes its rows)."""
    return got.data_ptr() == x.data_ptr() and got.shape == x.shape


def _is_bf16_call(args: tuple, x: torch.Tensor, weight: torch.Tensor, group) -> bool:
    """The push chain's operands before the switch: the rows, the BF16 weight and the all-reduce, no scales."""
    return len(args) == 3 and _same_rows(args[0], x) and args[1] is weight and args[2] is group


def _is_mxfp8_call(args: tuple, x: torch.Tensor, copy, group) -> bool:
    return (
        len(args) == 4
        and _same_rows(args[0], x)
        and args[1] is copy.weight
        and args[2] is group
        and args[3] is copy.scale
    )


def test_layers_built_without_init_are_off() -> None:
    # As the tests of other parts build them.
    kda = modeling.K31KDALinearAttention.__new__(modeling.K31KDALinearAttention)
    assert kda._oproj_mxfp8_max_rows == 0 and kda._oproj_mxfp8 is None
    assert modeling.K31MLA.__new__(modeling.K31MLA)._k31_oproj_mxfp8 is None
    assert modeling.K31MLARuntime.__new__(modeling.K31MLARuntime)._oproj_mxfp8_max_rows == 0


def test_off_keeps_the_bf16_chain(monkeypatch) -> None:
    def _no_copy(*_args, **_kwargs):
        raise AssertionError("an MXFP8 copy was built with the switch off")

    monkeypatch.setattr(modeling, "mxfp8_quantize_weight", _no_copy)
    kda = _kda(monkeypatch)
    assert kda._oproj_mxfp8_max_rows == 0 and kda._oproj_mxfp8 is None
    calls = _record_push(monkeypatch)
    group, weight = kda._o_allreduce, kda.o_proj.weight
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _core(rows)
        kda._k31_defer_oproj = False
        kda._project_output(x, GEN)
        assert _is_bf16_call(calls[-1], x, weight, group), f"rows={rows}"
        # The call the decoder layer's residual-add mix finishes.
        kda._k31_defer_oproj = True
        pending = kda._project_output(x, GEN)
        assert isinstance(pending, modeling._K31PendingOproj)
        assert _same_rows(pending.input, x) and pending.weight is weight
        assert pending.all_reduce is group
        assert pending.weight_scale is None
    assert len(calls) == len(ROWS_ON) + 1


def test_on_builds_the_copy_and_keeps_the_bf16_weight(monkeypatch) -> None:
    off = _kda(monkeypatch)
    on = _kda(monkeypatch, str(BOUND))
    copy = on._oproj_mxfp8
    assert on._oproj_mxfp8_max_rows == BOUND and copy.max_rows == BOUND
    assert copy.weight.dtype == torch.float8_e4m3fn
    assert copy.weight.shape == on.o_proj.weight.shape == (HIDDEN, LOCAL_D)
    assert copy.scale.dtype == torch.uint8 and copy.scale.numel() == HIDDEN * (LOCAL_D // 32)
    # The BF16 weight (prefill and steps above the bound read it) is today's.
    assert on.o_proj.weight.dtype == BF
    assert torch.equal(_bits(on.o_proj.weight.data), _bits(off.o_proj.weight.data))
    # The copy is the reference quantization of that weight.
    ref_values, ref_scales = quantize_mxfp8_reference(on.o_proj.weight.data)
    assert torch.equal(copy.weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(copy.scale, mxfp8_scales_to_r128c4(ref_scales))


def test_on_hands_the_push_chain_the_copy(monkeypatch) -> None:
    kda = _kda(monkeypatch, str(BOUND))
    calls = _record_push(monkeypatch)
    group, weight, copy = kda._o_allreduce, kda.o_proj.weight, kda._oproj_mxfp8
    for rows in ROWS_ON:
        x = _core(rows)
        kda._k31_defer_oproj = False
        kda._project_output(x, GEN)
        assert _is_mxfp8_call(calls[-1], x, copy, group), f"rows={rows}"
        kda._k31_defer_oproj = True
        pending = kda._project_output(x, GEN)
        assert isinstance(pending, modeling._K31PendingOproj)
        assert _same_rows(pending.input, x) and pending.weight is copy.weight
        assert pending.all_reduce is group and pending.weight_scale is copy.scale
    # Above the bound the step is the BF16 chain's.
    x = _core(ROWS_ABOVE)
    kda._k31_defer_oproj = False
    kda._project_output(x, GEN)
    assert _is_bf16_call(calls[-1], x, weight, group)
    kda._k31_defer_oproj = True
    pending = kda._project_output(x, GEN)
    assert pending.weight is weight and pending.weight_scale is None


@pytest.mark.parametrize("num_contexts", [1, 3], ids=["one_context", "three_contexts"])
def test_on_a_step_with_a_context_keeps_the_bf16_weight(monkeypatch, num_contexts: int) -> None:
    # A prefill or mixed step under the bound: the copy serves the steps the other MXFP8 switches serve, those of
    # decode and verify rows only.
    kda = _kda(monkeypatch, str(BOUND))
    calls = _record_push(monkeypatch)
    group, weight, copy = kda._o_allreduce, kda.o_proj.weight, kda._oproj_mxfp8
    assert copy is not None
    for rows in ROWS_ON:
        x = _core(rows)
        step = SimpleNamespace(num_contexts=num_contexts, num_tokens=rows)
        kda._k31_defer_oproj = False
        kda._project_output(x, step)
        assert _is_bf16_call(calls[-1], x, weight, group), f"rows={rows}"
        kda._k31_defer_oproj = True
        pending = kda._project_output(x, step)
        assert pending.weight is weight and pending.weight_scale is None, f"rows={rows}"
    # The layer's forward hands the projection its own step: the same rows take the copy only without a context.
    kda._k31_defer_oproj = False
    x = _core(6)
    monkeypatch.setattr(kda, "_forward_impl", lambda _hidden_states, _attn_metadata: x)
    kda._kda_core_forward(x, SimpleNamespace(num_contexts=num_contexts, num_tokens=6))
    assert _is_bf16_call(calls[-1], x, weight, group)
    kda._kda_core_forward(x, SimpleNamespace(num_contexts=0, num_tokens=6))
    assert _is_mxfp8_call(calls[-1], x, copy, group)


def test_on_serves_every_row_of_the_push_gemm(monkeypatch) -> None:
    kda = _kda(monkeypatch, str(MXFP8_PUSH_MAX_ROWS))
    copy = kda._oproj_mxfp8
    assert copy.max_rows == MXFP8_PUSH_MAX_ROWS
    kda._k31_defer_oproj = True
    for rows in range(1, MXFP8_PUSH_MAX_ROWS + 1):
        pending = kda._project_output(_core(rows), GEN)
        assert pending.weight is copy.weight and pending.weight_scale is copy.scale, f"rows={rows}"


def test_no_copy_where_the_push_chain_does_not_serve(monkeypatch) -> None:
    # A layer whose push chain cannot run on an MXFP8 weight keeps no copy with the switch on, and that is known
    # before the weight is quantized.
    def _no_copy(*_args, **_kwargs):
        raise AssertionError("the weight was quantized for a copy that cannot be served")

    monkeypatch.setattr(modeling, "mxfp8_quantize_weight", _no_copy)
    weight = torch.randn((HIDDEN, LOCAL_D), device="cuda", dtype=BF) * 0.05
    # No MNNVL group, no all-reduce, the switch off, a weight off the GPU, a shape without a push tactic.
    assert modeling._k31_oproj_mxfp8_copy(weight, SimpleNamespace(), BOUND, "KDA") is None
    assert modeling._k31_oproj_mxfp8_copy(weight, None, BOUND, "KDA") is None
    assert modeling._k31_oproj_mxfp8_copy(weight, _group(), 0, "KDA") is None
    assert modeling._k31_oproj_mxfp8_copy(weight.cpu(), _group(), BOUND, "KDA") is None
    assert modeling._k31_oproj_mxfp8_copy(weight[:, : LOCAL_D // 3], _group(), BOUND, "KDA") is None
    # The MXFP8 few-row kernels switched off (TRTLLM_K31_MXFP8_LOWM=0).
    monkeypatch.setenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM, "0")
    assert modeling._k31_oproj_mxfp8_copy(weight, _group(), BOUND, "KDA") is None
    kda = _kda(monkeypatch, str(BOUND))
    assert kda._oproj_mxfp8_max_rows == BOUND and kda._oproj_mxfp8 is None


def _compiled_push_kernels() -> list:
    """How many kernels each builder of the MXFP8 push GEMM and of the finish has compiled in this process."""
    return [
        builder.cache_info().currsize
        for builder in (
            mxfp8_lowm_gemm._compiled_low_ar_push_kernel,
            mxfp8_lowm_gemm._compiled_mid_ar_push_kernel,
            mxfp8_lowm_gemm._compiled_mid_quant,
            lamport_ar._compiled_finish,
        )
    ]


def test_on_compiles_its_push_kernels_at_load(monkeypatch) -> None:
    kda = _kda(monkeypatch, str(MXFP8_PUSH_MAX_ROWS))
    copy = kda._oproj_mxfp8
    compiled = _compiled_push_kernels()
    assert all(compiled), compiled
    # Every row count of the bound, on either transport, finds its kernels compiled.
    use_pdl = get_env_enable_pdl()
    for rows in range(1, MXFP8_PUSH_MAX_ROWS + 1):
        for one_shot in (True, False):
            assert mxfp8_lowm_gemm.compile_mxfp8_lowm_ar_push(rows, HIDDEN, LOCAL_D, TP, one_shot)
        # The finish of the row count's transport: gathering, and two-shot also in place.
        one_shot = lamport_ar.one_shot_for(rows, HIDDEN, TP, DEFAULT_ONE_SHOT_MAX_BYTES)
        lamport_ar.compile_lamport_finish(TP, HIDDEN, one_shot, use_pdl, one_shot)
        if not one_shot:
            lamport_ar.compile_lamport_finish(TP, HIDDEN, False, use_pdl, False, gather=False)
    assert _compiled_push_kernels() == compiled
    # Warming the same weight again compiles nothing.
    assert prewarm_mxfp8_push(copy.weight, copy.scale, kda._o_allreduce, MXFP8_PUSH_MAX_ROWS) > 0
    assert _compiled_push_kernels() == compiled
    # A shape the push GEMM has no tactic for compiles nothing.
    assert not mxfp8_lowm_gemm.compile_mxfp8_lowm_ar_push(1, HIDDEN, 2 * LOCAL_D, TP, True)
    assert _compiled_push_kernels() == compiled


def _mla(group, max_rows: int):
    """The MLA layer's output projection and its owner, built without the layer's attention backend: the o_proj
    weight of the TP 8 layout, the all-reduce and the row bound the owner read."""
    mixer = modeling.K31MLA.__new__(modeling.K31MLA)
    nn.Module.__init__(mixer)
    gen = torch.Generator(device="cuda").manual_seed(31)
    weight = torch.randn((HIDDEN, LOCAL_D), device="cuda", dtype=BF, generator=gen) * 0.05
    mixer.o_proj = SimpleNamespace(weight=weight)
    mixer._k31_o_allreduce = (group,)
    runtime = modeling.K31MLARuntime.__new__(modeling.K31MLARuntime)
    nn.Module.__init__(runtime)
    runtime.mixer = mixer
    runtime._o_allreduce = group
    runtime._oproj_mxfp8_max_rows = max_rows
    runtime.finalize_decode_weights()
    return mixer, weight


def test_mla_off_keeps_the_bf16_chain(monkeypatch) -> None:
    group = _group()
    mixer, weight = _mla(group, 0)
    assert mixer._k31_oproj_mxfp8 is None
    calls = _record_push(monkeypatch)
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _core(rows)
        mixer._k31_defer_oproj = False
        mixer._project_output_impl(x, None, GEN)
        assert _is_bf16_call(calls[-1], x, weight, group), f"rows={rows}"
        mixer._k31_defer_oproj = True
        pending = mixer._project_output_impl(x, None, GEN)
        assert pending.weight is weight and pending.weight_scale is None


def test_mla_on_hands_the_push_chain_the_copy(monkeypatch) -> None:
    group = _group()
    mixer, weight = _mla(group, BOUND)
    copy = mixer._k31_oproj_mxfp8
    assert copy.max_rows == BOUND and copy.weight.dtype == torch.float8_e4m3fn
    ref_values, ref_scales = quantize_mxfp8_reference(weight)
    assert torch.equal(copy.weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(copy.scale, mxfp8_scales_to_r128c4(ref_scales))
    calls = _record_push(monkeypatch)
    for rows in ROWS_ON:
        x = _core(rows)
        mixer._k31_defer_oproj = False
        mixer._k31_o_reduced = False
        mixer._project_output_impl(x, None, GEN)
        assert _is_mxfp8_call(calls[-1], x, copy, group), f"rows={rows}"
        # The owner must not reduce the output again.
        assert mixer._k31_o_reduced
        mixer._k31_defer_oproj = True
        pending = mixer._project_output_impl(x, None, GEN)
        assert isinstance(pending, modeling._K31PendingOproj)
        assert _same_rows(pending.input, x) and pending.weight is copy.weight
        assert pending.all_reduce is group and pending.weight_scale is copy.scale
    # Above the bound the step is the BF16 chain's.
    x = _core(ROWS_ABOVE)
    mixer._k31_defer_oproj = False
    mixer._project_output_impl(x, None, GEN)
    assert _is_bf16_call(calls[-1], x, weight, group)
    # A step with a context request under the bound is the BF16 chain's too.
    x = _core(6)
    mixer._k31_defer_oproj = False
    mixer._project_output_impl(x, None, SimpleNamespace(num_contexts=1))
    assert _is_bf16_call(calls[-1], x, weight, group)
    mixer._k31_defer_oproj = True
    pending = mixer._project_output_impl(x, None, SimpleNamespace(num_contexts=1))
    assert pending.weight is weight and pending.weight_scale is None
    mixer._k31_defer_oproj = False
    x = _core(ROWS_ABOVE)
    # The owner's unreduced call (sequence-parallel prefill) hands the push chain nothing.
    mixer._k31_o_allreduce = (None,)
    mixer.o_proj = lambda rows: "bf16 o_proj"
    assert mixer._project_output_impl(x, None, GEN) == "bf16 o_proj"
    assert mixer._project_output_impl(_core(1), None, GEN) == "bf16 o_proj"

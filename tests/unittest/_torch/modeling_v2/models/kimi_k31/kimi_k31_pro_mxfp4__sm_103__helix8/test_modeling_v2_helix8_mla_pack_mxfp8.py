# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's opt-in MXFP8 MLA input projection (``TRTLLM_K31_MLA_PACK_MXFP8_MAX_ROWS``), on one MLA layer's
packed hidden-state weight as a Helix rank holds it ([q_a | kv_a | k_pe | wk | weights_proj | g_proj] with this
rank's 12 gate heads: a [3808, 7168] weight) and one sm_103 GPU.

Off (the default) the layer builds no MXFP8 copy and Op 1's packed GEMM is the planned BF16 call. On, steps without a
context request of up to the row bound run the family's MXFP8 projection on a copy quantized from the packed BF16
weight: the same shapes, every block within the MXFP8 tolerance of the BF16 projection; larger steps, steps with a
context request and the BF16 weight itself keep their bits. The copy's kernels compile when it is built, and where
they are switched off or the layer is not packed the layer keeps no copy and the log says why. The bound the tests
run at is the largest the switch takes, so every kernel variant of the accepted range compiles and runs here; the
constructor reads the bound from the switch, in its Helix branch.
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
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_graph_ops import (  # noqa: E402
    forward_dsa_proj,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import (  # noqa: E402
    K31Indexer,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (  # noqa: E402
    PACKED_HIDDEN_WEIGHT,
    pack_dsa_hidden_projection,
    packed_output_gate,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (  # noqa: E402
    k31_dsa_params,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (  # noqa: E402
    k31_low_m_linear,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (  # noqa: E402
    k31_low_m_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (  # noqa: E402
    mxfp8_prewarm_project,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (  # noqa: E402
    dequantize_mxfp8,
    mxfp8_scales_to_r128c4,
    quantize_mxfp8_reference,
)
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream  # noqa: E402
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig  # noqa: E402
from tensorrt_llm.mapping import Mapping  # noqa: E402

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

ENV = modeling.ENV_MLA_PACK_MXFP8_MAX_ROWS
# K3.1's MLA input projections on a rank of the CP 8 group: every head's q_a / kv_a / k_pe, the indexer's key (128)
# and head weights (32), and the output gate of this rank's 12 heads.
HIDDEN, Q_LORA, KV_LORA, ROPE, NOPE = 7168, 1536, 512, 64, 128
HEADS, RANK_HEADS, V_HEAD, INDEX_DIM, INDEX_HEADS = 96, 12, 128, 128, 32
N = Q_LORA + KV_LORA + ROPE + INDEX_DIM + INDEX_HEADS + RANK_HEADS * V_HEAD
# The packed output's column groups: what the MLA attention reads, what the indexer reads, the output gate.
GROUPS = (
    ("mla", 0, Q_LORA + KV_LORA + ROPE),
    ("indexer", Q_LORA + KV_LORA + ROPE, N - RANK_HEADS * V_HEAD),
    ("gate", N - RANK_HEADS * V_HEAD, N),
)
TAIL = Q_LORA + KV_LORA  # Op 1's third output starts at k_pe
BF = torch.bfloat16
# The largest bound the switch takes: the tests run at the top of the accepted range.
BOUND = modeling._MLA_PACK_MXFP8_MAX_ROWS
# The MXFP8 projection's few-row kernel takes up to this many rows; above them its two-kernel tactic runs in token
# tiles of this many rows.
TILE = 32
# Rows up to the bound: decode rows, one, two and four verify blocks, the few-row kernel's last row count, and the
# first and the last row count of each token tile of the two-kernel tactic up to the bound. Then the first row
# count above the bound, and a bound below the largest.
ROWS_ON = (1, 6, 12, 24, TILE) + tuple(
    rows for last in range(2 * TILE, BOUND + 1, TILE) for rows in (last - TILE + 1, last)
)
ROWS_ABOVE, SMALL_BOUND = BOUND + 1, 24
# Relative error of the MXFP8 projection: against the BF16 projection (weight and input rows both rounded to
# E4M3), and against the product of the two dequantized operands (the BF16 rounding of the output).
TOL_VS_BF16, TOL_VS_DEQUANTIZED = 0.06, 0.02
# A step of generation rows only, and one with a context request.
GENERATION, WITH_CONTEXT = SimpleNamespace(num_contexts=0), SimpleNamespace(num_contexts=1)
# Op 1's outputs that it fills (the latent rows and the index key are left to Op 2's fused prologue).
FILLED = (0, 1, 2, 4)


def _indexer() -> K31Indexer:
    sparse = DeepSeekSparseAttentionConfig(
        index_head_dim=INDEX_DIM, index_n_heads=INDEX_HEADS, index_topk=2048
    )
    pretrained = SimpleNamespace(index_rope_dim=0)
    params = k31_dsa_params(sparse.to_sparse_params(pretrained_config=pretrained), pretrained)
    mla = SimpleNamespace(hidden_size=HIDDEN, q_lora_rank=Q_LORA, qk_rope_head_dim=ROPE)
    return K31Indexer(mla, params, BF).cuda()


class _Logs:
    """Stands in for the target module's logger."""

    def __init__(self):
        self.lines = []

    def info_once(self, line, key):
        self.lines.append(line)

    def warning_once(self, line, key):
        self.lines.append("WARNING " + line)


def _mla(bound: int = 0, plan=None, packed: bool = True, aux_stream=None):
    """A ``K31MLA`` with the state Op 1's packed projection reads, without the constructor; ``bound`` is the row
    bound its constructor would have read from the switch (``test_the_constructor_reads_the_switch_under_helix``),
    ``plan`` its low-M plan and ``aux_stream`` its auxiliary stream. The weights are seeded, the loader packed the
    input projections (unless ``packed`` is False) and the load's last step ran."""
    gen = torch.Generator(device="cuda").manual_seed(2026)
    mla = modeling.K31MLA.__new__(modeling.K31MLA)
    nn.Module.__init__(mla)
    mla.num_heads_tp = HEADS
    mla.q_lora_rank, mla.kv_lora_rank = Q_LORA, KV_LORA
    mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.qk_head_dim = NOPE, ROPE, NOPE + ROPE
    mla.use_output_gate = True

    def linear(out_features: int, in_features: int) -> nn.Linear:
        return nn.Linear(in_features, out_features, bias=False, dtype=BF, device="cuda")

    mla.kv_a_proj_with_mqa = linear(Q_LORA + KV_LORA + ROPE, HIDDEN)
    mla.q_b_proj = linear(HEADS * (NOPE + ROPE), Q_LORA)
    mla.g_proj = linear(RANK_HEADS * V_HEAD, HIDDEN)
    mla.q_a_layernorm = SimpleNamespace(
        weight=torch.ones(Q_LORA, dtype=BF, device="cuda"), variance_epsilon=1e-6
    )
    mla.kv_a_layernorm = SimpleNamespace(
        weight=torch.ones(KV_LORA, dtype=BF, device="cuda"), variance_epsilon=1e-6
    )
    mla.mqa = SimpleNamespace(indexer=_indexer())
    mla.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
    mla.aux_stream = aux_stream
    indexer = mla.mqa.indexer
    with torch.no_grad():
        for module in (
            mla.kv_a_proj_with_mqa,
            mla.q_b_proj,
            mla.g_proj,
            indexer.wk,
            indexer.weights_proj,
            indexer.wq_b,
        ):
            module.weight.copy_(
                torch.randn(module.weight.shape, device="cuda", dtype=BF, generator=gen) * 0.02
            )
    indexer.post_load_weights()  # the fused [wk | weights_proj] weight
    if packed:
        assert pack_dsa_hidden_projection(mla)
        assert getattr(mla, PACKED_HIDDEN_WEIGHT).shape == (N, HIDDEN)
    if plan is not None:
        mla._k31_low_m_plan = plan
    if bound:
        mla._pack_mxfp8_max_rows = bound
    mla.finalize_decode_weights()
    return mla


def _rows(rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, HIDDEN), device="cuda", dtype=BF, generator=gen) * 0.5


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)).item()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _no_mxfp8(*_args, **_kwargs):
    raise AssertionError("the MXFP8 projection ran")


def _op1(mla, x: torch.Tensor, step) -> list:
    with torch.no_grad():
        return forward_dsa_proj(mla, None, x, step)


def _same_bits(got: list, ref: list) -> bool:
    return all(torch.equal(_bits(got[i]), _bits(ref[i])) for i in FILLED)


def test_a_layer_built_without_init_is_off() -> None:
    # As the tests of other parts build it.
    bare = modeling.K31MLA.__new__(modeling.K31MLA)
    assert bare._pack_mxfp8_max_rows == 0
    assert bare._pack_mxfp8_weight is None and bare._pack_mxfp8_scale is None
    assert bare.dsa_packed_hidden_gemm is None


def test_the_switch_is_off_by_default_and_bounded(monkeypatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    assert modeling._mxfp8_switch_rows(ENV) == 0
    largest = modeling._MXFP8_SWITCH_MAX_ROWS[ENV]
    assert largest == modeling._MLA_PACK_MXFP8_MAX_ROWS
    # The bound's rows are rows the MXFP8 projection's few-row kernels serve, in whole token tiles.
    assert 1 <= largest <= mxfp8_lowm_gemm.MAX_M and largest % TILE == 0
    monkeypatch.setenv(ENV, str(largest + 1))
    with pytest.raises(ValueError, match=ENV):
        modeling._mxfp8_switch_rows(ENV)


def test_the_constructor_reads_the_switch_under_helix(monkeypatch) -> None:
    """``K31MLA.__init__`` reads this projection's row bound from its own switch in the Helix branch (not from the
    ``q_b`` switch read beside it, nor the other way round), and a value above the largest bound fails the build
    there. The constructor runs on stand-ins of the layer's projections, norms and attention backend, up to the
    sparse-attention setup that follows the branch."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix as helix_ops

    class Reached(Exception):
        pass

    def reached(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(
        helix_ops, "create_helix_attention", lambda *args, **kwargs: SimpleNamespace()
    )
    monkeypatch.setattr(modeling, "initialize_sparse_attn", reached)
    monkeypatch.setattr(
        modeling,
        "k31_dsa_params",
        lambda *args: modeling.K31DSAParams.__new__(modeling.K31DSAParams),
    )
    monkeypatch.setattr(modeling, "_k31_decode_plan", lambda mapping: None)
    for name in ("K31Linear", "K31RMSNorm"):
        monkeypatch.setattr(modeling, name, lambda *args, **kwargs: nn.Identity())

    def build(layer) -> None:
        modeling.K31MLA.__init__(
            layer,
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=8,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            q_lora_rank=32,
            kv_lora_rank=32,
            predicted_tokens_per_seq=1,
            max_position_embeddings=64,
            pos_embd_params=SimpleNamespace(rope=SimpleNamespace(mscale_all_dim=1.0, scale=1.0)),
            layer_idx=3,
            dtype=BF,
            mapping_with_cp=Mapping(
                world_size=8,
                rank=0,
                cp_size=8,
                tp_size=1,
                cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
                gpus_per_node=8,
            ),
        )

    def built(**switches: str):
        # The layer as the constructor left it when it reached the sparse-attention setup, under these switches.
        for name in (ENV, modeling.ENV_MLA_Q_MXFP8_MAX_ROWS):
            monkeypatch.delenv(name, raising=False)
        for name, raw in switches.items():
            monkeypatch.setenv(name, raw)
        layer = modeling.K31MLA.__new__(modeling.K31MLA)
        with pytest.raises(Reached):
            build(layer)
        return layer

    off = built()
    assert (off._pack_mxfp8_max_rows, off._q_b_mxfp8_max_rows) == (0, 0)
    on = built(**{ENV: str(BOUND)})
    assert (on._pack_mxfp8_max_rows, on._q_b_mxfp8_max_rows) == (BOUND, 0)
    # The copy and Op 1's projection on it come with the weights (finalize_decode_weights), not with the layer.
    assert on._pack_mxfp8_weight is None and on.dsa_packed_hidden_gemm is None
    other = built(**{modeling.ENV_MLA_Q_MXFP8_MAX_ROWS: str(SMALL_BOUND)})
    assert (other._pack_mxfp8_max_rows, other._q_b_mxfp8_max_rows) == (0, SMALL_BOUND)
    monkeypatch.setenv(ENV, str(BOUND + 1))
    with pytest.raises(ValueError, match=ENV):
        build(modeling.K31MLA.__new__(modeling.K31MLA))


def test_off_keeps_the_bf16_call(monkeypatch) -> None:
    mla = _mla()
    assert mla._pack_mxfp8_max_rows == 0
    assert mla._pack_mxfp8_weight is None and mla._pack_mxfp8_scale is None
    assert mla.dsa_packed_hidden_gemm is None
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    packed = getattr(mla, PACKED_HIDDEN_WEIGHT)
    for rows in (*ROWS_ON, ROWS_ABOVE):
        x = _rows(rows, rows)
        ref = k31_low_m_linear(x, packed, None, True)
        out = _op1(mla, x, GENERATION)
        assert torch.equal(_bits(out[2]), _bits(ref[:, TAIL:]))
        gate = packed_output_gate(mla, x)
        assert torch.equal(_bits(gate), _bits(ref[:, N - RANK_HEADS * V_HEAD :]))


def test_on_builds_the_copy_and_keeps_the_bf16_weight() -> None:
    off, on = _mla(), _mla(BOUND)
    packed = getattr(on, PACKED_HIDDEN_WEIGHT)
    assert on._pack_mxfp8_weight.dtype == torch.float8_e4m3fn
    assert on._pack_mxfp8_weight.shape == packed.shape == (N, HIDDEN)
    assert on._pack_mxfp8_scale.dtype == torch.uint8
    # The R128c4 scales hold whole tiles of 128 weight rows; the packed weight's row count is not a multiple of 128.
    assert on._pack_mxfp8_scale.numel() == -(-N // 128) * 128 * (HIDDEN // 32)
    assert on.dsa_packed_hidden_gemm is not None
    # The packed BF16 weight (prefill, mixed steps and steps above the bound read it) is today's, and the modules
    # still hold row views of it.
    assert torch.equal(_bits(packed), _bits(getattr(off, PACKED_HIDDEN_WEIGHT)))
    assert on.kv_a_proj_with_mqa.weight.data_ptr() == packed.data_ptr()
    # The copy is the reference quantization of that weight.
    ref_values, ref_scales = quantize_mxfp8_reference(packed)
    assert torch.equal(on._pack_mxfp8_weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(on._pack_mxfp8_scale, mxfp8_scales_to_r128c4(ref_scales))
    # A second weight load builds the copy of the weight as it is then (twice the first: the same E4M3 values, other
    # scales), not the first load's.
    copy, scale = on._pack_mxfp8_weight, on._pack_mxfp8_scale
    packed.mul_(2)
    on.finalize_decode_weights()
    assert on._pack_mxfp8_weight is not copy and on._pack_mxfp8_scale is not scale
    ref_values, ref_scales = quantize_mxfp8_reference(packed)
    assert torch.equal(on._pack_mxfp8_weight.view(torch.uint8), ref_values.view(torch.uint8))
    assert torch.equal(on._pack_mxfp8_scale, mxfp8_scales_to_r128c4(ref_scales))
    assert not torch.equal(on._pack_mxfp8_scale, scale)


def test_no_copy_where_its_kernels_do_not_serve(monkeypatch) -> None:
    # TRTLLM_K31_MXFP8_LOWM=0: the MXFP8 projection would quantize the rows and run the general MXFP8 GEMM, with
    # nothing compiled at load. The layer keeps no copy and its BF16 call, and a load under it drops the copy of an
    # earlier load. Each load that builds no copy says so in one line that names the switch and the reason.
    logs = _Logs()
    monkeypatch.setattr(modeling, "logger", logs)
    on = _mla(BOUND)
    assert on._pack_mxfp8_weight is not None and on.dsa_packed_hidden_gemm is not None
    assert len(logs.lines) == 1 and f"at up to {BOUND} generation rows ({ENV})" in logs.lines[0]
    monkeypatch.setenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM, "0")
    on.finalize_decode_weights()
    assert on._pack_mxfp8_weight is None and on._pack_mxfp8_scale is None
    assert on.dsa_packed_hidden_gemm is None
    assert len(logs.lines) == 2 and logs.lines[1].startswith("WARNING ")
    assert f"{ENV}={BOUND} builds no MXFP8 copy" in logs.lines[1]
    assert mxfp8_lowm_gemm.ENV_MXFP8_LOWM in logs.lines[1]
    mla = _mla(BOUND)
    assert mla._pack_mxfp8_max_rows == BOUND
    assert mla._pack_mxfp8_weight is None and mla.dsa_packed_hidden_gemm is None
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    x = _rows(6, 6)
    assert _same_bits(_op1(mla, x, GENERATION), _op1(_mla(), x, GENERATION))
    # A weight off the GPU: no copy, and nothing is quantized for one.
    monkeypatch.delenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM)
    monkeypatch.setattr(modeling, "mxfp8_quantize_weight", _no_mxfp8)
    setattr(mla, PACKED_HIDDEN_WEIGHT, getattr(mla, PACKED_HIDDEN_WEIGHT).cpu())
    del logs.lines[:]
    mla.finalize_decode_weights()
    assert mla._pack_mxfp8_weight is None and mla.dsa_packed_hidden_gemm is None
    assert len(logs.lines) == 1 and logs.lines[0].startswith("WARNING ")
    assert f"{ENV}={BOUND} builds no MXFP8 copy (the weight is not on a GPU)" in logs.lines[0]


def test_no_copy_where_the_layer_is_not_packed(monkeypatch) -> None:
    # A layer whose input projections the loader did not pack has no packed GEMM to serve, and says so.
    logs = _Logs()
    monkeypatch.setattr(modeling, "logger", logs)
    monkeypatch.setattr(modeling, "mxfp8_quantize_weight", _no_mxfp8)
    mla = _mla(BOUND, packed=False)
    assert mla._pack_mxfp8_max_rows == BOUND
    assert mla._pack_mxfp8_weight is None and mla._pack_mxfp8_scale is None
    assert mla.dsa_packed_hidden_gemm is None
    assert len(logs.lines) == 1 and logs.lines[0].startswith("WARNING ")
    assert f"{ENV}={BOUND} builds no MXFP8 copy" in logs.lines[0] and "not packed" in logs.lines[0]
    # With the switch off the same layer is silent.
    assert _mla(packed=False).dsa_packed_hidden_gemm is None and len(logs.lines) == 1


def test_on_generation_matches_shape_and_tolerance(monkeypatch) -> None:
    off, on = _mla(), _mla(BOUND)
    packed = getattr(on, PACKED_HIDDEN_WEIGHT)
    w_dq = dequantize_mxfp8(on._pack_mxfp8_weight, on._pack_mxfp8_scale)
    for rows in ROWS_ON:
        x = _rows(rows, rows)
        ref = k31_low_m_linear(x, packed, None, True)
        out = on.dsa_packed_hidden_gemm(x, GENERATION)
        assert out.shape == ref.shape == (rows, N) and out.dtype == ref.dtype == BF
        assert not torch.equal(_bits(out), _bits(ref))
        for name, lo, hi in GROUPS:
            assert _rel_err(out[:, lo:hi], ref[:, lo:hi]) < TOL_VS_BF16, f"rows={rows} {name}"
        xq, xs = quantize_mxfp8_reference(x)
        exact = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xs)) @ w_dq.t()
        assert _rel_err(out, exact) < TOL_VS_DEQUANTIZED, f"rows={rows}"
        # Op 1 takes that projection: its packed columns and the stashed output gate are the copy's, and the
        # chains behind it (the norms, q_b, wq_b) stay within the tolerance of the BF16 step's.
        got, bf16 = _op1(on, x, GENERATION), _op1(off, x, GENERATION)
        assert torch.equal(_bits(got[2]), _bits(out[:, TAIL:]))
        gate = packed_output_gate(on, x)
        assert torch.equal(_bits(gate), _bits(out[:, N - RANK_HEADS * V_HEAD :]))
        for i in FILLED:
            assert got[i].shape == bf16[i].shape and got[i].dtype == bf16[i].dtype, i
            assert _rel_err(got[i], bf16[i]) < TOL_VS_BF16, f"rows={rows} output {i}"
    # A bound below the largest is the layer's bound: its last row count takes the copy (the projection of the
    # layer with the largest bound, bit for bit).
    small = _mla(SMALL_BOUND)
    x = _rows(SMALL_BOUND, 500)
    assert torch.equal(
        _bits(small.dsa_packed_hidden_gemm(x, GENERATION)),
        _bits(on.dsa_packed_hidden_gemm(x, GENERATION)),
    )
    # Above its bound and in a step with a context request Op 1 is the BF16 step's, bit for bit.
    monkeypatch.setattr(modeling, "mxfp8_project", _no_mxfp8)
    for layer, rows in ((on, ROWS_ABOVE), (small, SMALL_BOUND + 1)):
        x = _rows(rows, rows)
        assert layer.dsa_packed_hidden_gemm(x, GENERATION) is None
        assert _same_bits(_op1(layer, x, GENERATION), _op1(off, x, GENERATION))
    for rows in ROWS_ON:
        x = _rows(rows, 300 + rows)
        assert on.dsa_packed_hidden_gemm(x, WITH_CONTEXT) is None
        assert _same_bits(_op1(on, x, WITH_CONTEXT), _op1(off, x, WITH_CONTEXT))


# The few-row kernel, then the last row count of each token tile of the two-kernel tactic up to the largest bound.
@pytest.mark.parametrize("rows", [6, *range(2 * TILE, BOUND + 1, TILE)])
def test_on_replays_in_a_cuda_graph_on_the_decode_plan(rows: int) -> None:
    """Op 1 as the target runs it: the TEP8 low-M plan behind the MXFP8 projection, whose q_a norm releases the
    GEMMs after it at launch, captured as the engine captures a generation step, with the kv_a norm forked to the
    layer's auxiliary stream beside the q_a side."""
    aux_stream = torch.cuda.Stream()
    on = _mla(BOUND, plan=k31_low_m_plan(8, False), aux_stream=aux_stream)
    kv_a_norm, norm_streams = on._kv_a_layernorm, []

    def kv_a_norm_on_its_stream(compressed_kv: torch.Tensor) -> torch.Tensor:
        norm_streams.append(torch.cuda.current_stream())
        return kv_a_norm(compressed_kv)

    on._kv_a_layernorm = kv_a_norm_on_its_stream
    x = _rows(rows, 1)
    # An eager step runs on one stream.
    eager = [t.clone() for t in _op1(on, x, GENERATION)]
    torch.cuda.synchronize()
    assert norm_streams == [torch.cuda.current_stream()]
    g_in = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), with_multi_stream(True):
        g_out = _op1(on, g_in, GENERATION)
    assert norm_streams[1:] == [aux_stream]
    g_in.copy_(x)
    graph.replay()
    torch.cuda.synchronize()
    assert _same_bits(g_out, eager)
    # The same step on the BF16 weight, within the tolerance.
    bf16 = _op1(_mla(plan=k31_low_m_plan(8, False)), x, GENERATION)
    assert not torch.equal(_bits(g_out[2]), _bits(bf16[2]))
    for i in FILLED:
        assert _rel_err(g_out[i], bf16[i]) < TOL_VS_BF16, f"output {i}"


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
    # The largest bound's rows on the packed shape: the few-row kernel up to its last row count, then the two-kernel
    # tactic at every token tile up to the bound.
    tactics = {mxfp8_lowm_gemm.select_lowm_tactic(rows, N, HIDDEN) for rows in range(1, BOUND + 1)}
    mid = [t for t in tactics if isinstance(t, mxfp8_lowm_gemm.Mxfp8MidMTactic)]
    assert sorted(t.mma_n for t in mid) == list(range(2 * TILE, BOUND + 1, TILE))
    assert len(tactics) > len(mid)
    mla = _mla(BOUND)
    compiled = _compiled_kernels()
    assert all(compiled), compiled
    for rows in range(1, BOUND + 1):
        assert mla.dsa_packed_hidden_gemm(_rows(rows, rows), GENERATION) is not None
    torch.cuda.synchronize()
    assert _compiled_kernels() == compiled
    # Warming the same weight again covers every tactic of the range and compiles nothing.
    warmed = mxfp8_prewarm_project(mla._pack_mxfp8_weight, mla._pack_mxfp8_scale, BOUND)
    assert warmed == len(tactics)
    assert _compiled_kernels() == compiled

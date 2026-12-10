# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's handling of its fused row-parallel projections (``tp_fusions`` of
``ops/spec/dspark_drafter.K31DSparkDraftModel``): ``o_proj``, the MLP down projection and ``fc``, each with its
all-reduce and the norm after it in two kernel launches (``ops/spec/dspark_push_add_rmsnorm``).

These tests run on a CPU and hold the drafter's side of the option: the switch, the constructor's rule, what a
load sets up (the group it finds, this rank's columns of ``fc``, the compile of the kernels and the row counts it
returns), that a step is fused by its row count alone and with which arguments, and the block decode's order of
launches with the option off, on, and on for ``o_proj`` alone. The fused forms themselves are stand-ins that
compute the three launches' result, so a block decode with the option equals the one without it bit for bit here;
the kernels, and the load through ``load_weights``, are tested on four GPUs
(``test_modeling_v2_dspark_push_add_rmsnorm.py``).
"""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops import spec as spec_package
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    K31DSparkDraftModel,
)

pytestmark = pytest.mark.cpu_only

_EPS = 1e-6
_OPS_MODULE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_push_add_rmsnorm"


def _bare_drafter() -> K31DSparkDraftModel:
    """A drafter without ``__init__``: the class-level defaults are all it has."""
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    return drafter


def _group(tp_size: int, tp_rank: int):
    """An all-reduce handle as ``mnnvl_group`` reads it: the MNNVL group's mapping and dtype."""
    mapping = SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank)
    return SimpleNamespace(
        mapping=mapping, mnnvl_allreduce=SimpleNamespace(mapping=mapping, dtype=torch.bfloat16)
    )


def _norm(width: int, gen: torch.Generator):
    return SimpleNamespace(
        weight=1.0 + 0.1 * torch.randn(width, generator=gen), variance_epsilon=_EPS
    )


@pytest.mark.parametrize("value, enabled", [(None, False), ("0", False), ("1", True)])
def test_switch(monkeypatch, value, enabled):
    name = "TRTLLM_K31_DSPARK_TP_FUSIONS"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert dspark_drafter.dspark_tp_fusions_enabled() is enabled


@pytest.mark.parametrize(
    "tp_fusions, context_kv_only, kept",
    [(True, False, True), (False, False, False), (True, True, False)],
    ids=["asked", "not-asked", "context-only"],
)
def test_constructor_keeps_the_option_but_for_a_context_only_drafter(
    monkeypatch, tp_fusions, context_kv_only, kept
):
    """The constructor over a stand-in backbone: a context-only drafter decodes no block and projects no features
    for one, so it ignores the option."""
    attn = SimpleNamespace(num_kv_heads=2, head_dim=4, num_heads_tp=4)
    monkeypatch.setattr(
        dspark_drafter,
        "DSparkBackbone",
        lambda *args: SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]),
    )
    monkeypatch.setattr(
        dspark_drafter,
        "replace",
        lambda config, **changes: SimpleNamespace(**{**vars(config), **changes}),
    )
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(num_key_value_heads=2, vocab_size=64, rms_norm_eps=_EPS),
        extra_attrs={},
        spec_config=None,
        lm_head_gather_output=False,
    )
    drafter = K31DSparkDraftModel(
        config,
        max_draft_len=5,
        window=2048,
        context_kv_only=context_kv_only,
        tp_fusions=tp_fusions,
    )
    assert drafter._tp_fusions is kept
    # Nothing is set up before the weights load.
    assert drafter._tp_fusion_ops is None and drafter._fc_shard is None
    assert not (drafter._o_proj_rows or drafter._down_rows or drafter._fc_rows)


def test_a_drafter_without_the_option_fuses_nothing():
    drafter = _bare_drafter()
    assert not drafter._tp_fusions and drafter._tp_fusion_ops is None
    assert drafter._fc_shard is None and drafter._fc_columns is None
    assert not (drafter._o_proj_rows or drafter._down_rows or drafter._fc_rows)
    gen = torch.Generator().manual_seed(0)
    # Only the row count of the call is read.
    x = torch.randn((5, 6), generator=gen)
    assert drafter._fused_projection(object(), x, object(), object(), drafter._o_proj_rows) is None
    drafter.fc = torch.nn.Linear(24, 8, bias=False)
    drafter.hidden_norm = torch.nn.RMSNorm(8, eps=_EPS)
    features = torch.randn((5, 24), generator=gen, dtype=torch.float64)
    with torch.no_grad():
        want = drafter.hidden_norm(drafter.fc(features.float()))
        assert torch.equal(drafter.project_target_hidden(features), want)


# -- the load ----------------------------------------------------------------


def _layer(all_reduce, gen: torch.Generator):
    o_proj = SimpleNamespace(weight=torch.randn((16, 4), generator=gen), all_reduce=all_reduce)
    down_proj = SimpleNamespace(weight=torch.randn((16, 6), generator=gen), all_reduce=all_reduce)
    return SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=o_proj),
        mlp=SimpleNamespace(down_proj=down_proj),
        input_layernorm=_norm(16, gen),
        post_attention_layernorm=_norm(16, gen),
    )


def _loaded(monkeypatch, group, features: int, served):
    """A two-layer drafter after ``_load_tp_fusions`` over a stand-in compile: ``served(weight, has_residual)`` is
    the row counts the compile of one projection returns. Returns ``(drafter, ops, calls)``."""
    calls = []

    def compile_(weight, all_reduce, norm_weight, *, has_residual, tokens_row_stride=None):
        calls.append(
            SimpleNamespace(
                weight=weight,
                all_reduce=all_reduce,
                norm_weight=norm_weight,
                has_residual=has_residual,
                tokens_row_stride=tokens_row_stride,
            )
        )
        return frozenset(served(weight, has_residual))

    ops = SimpleNamespace(k31_dspark_push_compile=compile_)
    monkeypatch.setitem(sys.modules, _OPS_MODULE, ops)
    monkeypatch.setattr(spec_package, "dspark_push_add_rmsnorm", ops, raising=False)
    gen = torch.Generator().manual_seed(features)
    drafter = _bare_drafter()
    drafter._tp_fusions = True
    drafter.fc = torch.nn.Linear(features, 16, bias=False)
    with torch.no_grad():
        drafter.fc.weight.copy_(torch.randn((16, features), generator=gen))
    drafter.hidden_norm = torch.nn.RMSNorm(16, eps=_EPS)
    drafter.model = SimpleNamespace(
        layers=[_layer(group, gen), _layer(group, gen)], norm=_norm(16, gen)
    )
    drafter._load_tp_fusions()
    return drafter, ops, calls


#: What the stand-in compile serves, by the columns of the weight: o_proj, the down projection, fc's shard.
_ROWS = {4: range(1, 13), 6: range(1, 9), 16: range(1, 7)}


def test_load_keeps_this_rank_columns_of_fc_and_the_rows_each_projection_is_fused_at(monkeypatch):
    group = _group(8, 3)
    drafter, ops, calls = _loaded(
        monkeypatch, group, 128, lambda weight, has_residual: _ROWS[weight.shape[1]]
    )
    first, second = drafter.model.layers
    assert drafter._tp_fusion_ops is ops
    # Rank 3 of 8 keeps columns 48 to 64 of the 128, as a copy beside the whole weight.
    assert drafter._fc_columns == slice(48, 64)
    assert torch.equal(drafter._fc_shard, drafter.fc.weight[:, 48:64])
    assert drafter._fc_shard.is_contiguous()
    assert drafter._fc_shard.data_ptr() != drafter.fc.weight[:, 48:64].data_ptr()
    assert drafter.fc.weight.shape == (16, 128)
    # Every layer's o_proj and down projection with a residual, each with the norm that reads its sum (the
    # post-attention norm; the next layer's input norm, the final norm after the last layer); then fc's columns
    # with hidden_norm and no residual, read out of rows of 128.
    o0, down0, o1, down1, fc = calls
    assert o0.weight is first.self_attn.o_proj.weight
    assert o0.norm_weight is first.post_attention_layernorm.weight
    assert down0.weight is first.mlp.down_proj.weight
    assert down0.norm_weight is second.input_layernorm.weight
    assert o1.weight is second.self_attn.o_proj.weight
    assert o1.norm_weight is second.post_attention_layernorm.weight
    assert down1.weight is second.mlp.down_proj.weight
    assert down1.norm_weight is drafter.model.norm.weight
    assert all(c.has_residual and c.tokens_row_stride is None for c in (o0, down0, o1, down1))
    assert fc.weight is drafter._fc_shard and fc.norm_weight is drafter.hidden_norm.weight
    assert not fc.has_residual and fc.tokens_row_stride == 128
    assert all(c.all_reduce is group for c in calls)
    # The row counts a step is fused at are the ones the compile returned.
    assert drafter._o_proj_rows == frozenset(range(1, 13))
    assert drafter._down_rows == frozenset(range(1, 9))
    assert drafter._fc_rows == frozenset(range(1, 7))


def test_load_fuses_a_projection_at_the_rows_every_layer_is_served(monkeypatch):
    # In the order of the compiles: o_proj and the down projection of the first layer, of the second, then fc.
    answers = iter([range(1, 13), range(1, 9), range(1, 11), range(3, 9), range(1, 7)])
    drafter, _, calls = _loaded(
        monkeypatch, _group(8, 3), 128, lambda weight, has_residual: next(answers)
    )
    assert len(calls) == 5
    assert drafter._o_proj_rows == frozenset(range(1, 11))
    assert drafter._down_rows == frozenset(range(3, 9))
    assert drafter._fc_rows == frozenset(range(1, 7))


def test_load_keeps_fc_whole_where_no_kernel_serves_its_columns(monkeypatch):
    # The push GEMM has a tactic for the two projections, none for fc's columns.
    drafter, ops, calls = _loaded(
        monkeypatch,
        _group(4, 1),
        128,
        lambda weight, has_residual: range(1, 5) if has_residual else (),
    )
    assert drafter._tp_fusion_ops is ops and len(calls) == 5
    assert drafter._fc_shard is None and drafter._fc_columns is None and not drafter._fc_rows
    assert drafter._o_proj_rows == drafter._down_rows == frozenset(range(1, 5))


@pytest.mark.parametrize("features", [60, 64], ids=["uneven-split", "not-32-byte-columns"])
def test_load_keeps_fc_whole_where_the_ranks_cannot_read_their_columns_in_place(
    monkeypatch, features
):
    """Over 8 ranks, 60 columns do not split evenly, and 64 give slices of 8 BF16 columns, which do not all start
    at a 32-byte address: the compile is not even asked."""
    drafter, ops, calls = _loaded(
        monkeypatch, _group(8, 3), features, lambda weight, has_residual: _ROWS[weight.shape[1]]
    )
    assert drafter._tp_fusion_ops is ops and len(calls) == 4
    assert drafter._fc_shard is None and not drafter._fc_rows
    assert drafter._o_proj_rows and drafter._down_rows


def test_load_sets_nothing_up_where_no_kernel_serves(monkeypatch):
    drafter, _, calls = _loaded(monkeypatch, _group(8, 3), 128, lambda weight, has_residual: ())
    assert len(calls) == 5
    assert drafter._tp_fusion_ops is None and drafter._fc_shard is None
    assert not (drafter._o_proj_rows or drafter._down_rows or drafter._fc_rows)


@pytest.mark.parametrize(
    "all_reduce",
    [
        None,
        # A handle without the MNNVL path (NCCL), and a one-rank group (attention DP).
        SimpleNamespace(mapping=SimpleNamespace(tp_size=8, tp_rank=3), mnnvl_allreduce=None),
        _group(1, 0),
    ],
    ids=["no-all-reduce", "not-mnnvl", "one-rank"],
)
def test_load_sets_nothing_up_without_an_mnnvl_group(monkeypatch, all_reduce):
    """The fused forms' module is not even imported: the load needs no CuTe DSL for such a group."""
    monkeypatch.delitem(sys.modules, _OPS_MODULE, raising=False)
    monkeypatch.delattr(spec_package, "dspark_push_add_rmsnorm", raising=False)
    drafter = _bare_drafter()
    drafter._tp_fusions = True
    drafter.model = SimpleNamespace(
        layers=[_layer(all_reduce, torch.Generator().manual_seed(0))], norm=None
    )
    drafter._load_tp_fusions()
    assert drafter._tp_fusion_ops is None and drafter._fc_shard is None
    assert not (drafter._o_proj_rows or drafter._down_rows or drafter._fc_rows)
    assert _OPS_MODULE not in sys.modules


# -- fc ----------------------------------------------------------------------


def _fc_drafter():
    """A drafter whose ``fc`` is split (rank 1 of 4, 6 columns of 24) and fused at 5 rows, over a stand-in fused
    form that records its calls. Returns ``(drafter, calls, fused_result)``."""
    gen = torch.Generator().manual_seed(1)
    calls = []
    fused_result = torch.randn((5, 8), generator=gen)

    def push_rmsnorm(x, weight, all_reduce, norm_weight, eps):
        calls.append((x, weight, all_reduce, norm_weight, eps))
        return fused_result

    drafter = _bare_drafter()
    drafter.fc = torch.nn.Linear(24, 8, bias=False)
    drafter.hidden_norm = torch.nn.RMSNorm(8, eps=_EPS)
    drafter._tp_fusion_ops = SimpleNamespace(k31_dspark_push_rmsnorm=push_rmsnorm)
    drafter._fc_columns = slice(6, 12)
    drafter._fc_shard = drafter.fc.weight.data[:, 6:12].contiguous()
    drafter._fc_rows = frozenset({5})
    # The split reduces over the first layer's MLP group. Its handle is a module, as the engine's AllReduce is:
    # kept on the drafter it would register as a submodule, so the drafter reads it from the layer at the call.
    down_proj = SimpleNamespace(all_reduce=torch.nn.Identity())
    drafter.model = SimpleNamespace(
        layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=down_proj))]
    )
    return drafter, calls, fused_result


def _check_fc_call(drafter, call, features):
    x, weight, all_reduce, norm_weight, eps = call
    assert x.shape == (5, 6) and torch.equal(x, features[:, 6:12])
    assert weight is drafter._fc_shard
    assert all_reduce is drafter.model.layers[0].mlp.down_proj.all_reduce
    assert norm_weight is drafter.hidden_norm.weight and eps == drafter.hidden_norm.eps


def test_fc_projects_this_rank_columns_of_the_features_at_a_row_count_the_load_compiled():
    drafter, calls, fused_result = _fc_drafter()
    features = torch.randn((5, 24), generator=torch.Generator().manual_seed(2))
    assert drafter.project_target_hidden(features) is fused_result
    (call,) = calls
    _check_fc_call(drafter, call, features)
    # A view of the features' columns, not a copy (a new tensor starts at a 64-byte address).
    assert call[0].data_ptr() == features[:, 6:12].data_ptr()
    assert drafter._fc_shard_reported


@pytest.mark.parametrize("shape", ["another-row-count", "three-dimensional"])
def test_fc_runs_whole_on_features_the_load_did_not_compile_for(shape):
    """Only the features' shape is asked, which every rank answers alike: other features run whole."""
    drafter, calls, _ = _fc_drafter()
    features = torch.randn((10, 24), generator=torch.Generator().manual_seed(5))
    features = features[:4] if shape == "another-row-count" else features.view(2, 5, 24)
    with torch.no_grad():
        want = drafter.hidden_norm(drafter.fc(features))
        assert torch.equal(drafter.project_target_hidden(features), want)
    assert not calls and not drafter._fc_shard_reported


@pytest.mark.parametrize("layout", ["strided-rows", "off-a-32-byte-address"])
def test_fc_copies_features_the_push_gemm_cannot_read_in_place(layout):
    """A rank does not leave the group's collective over the layout of its features: it copies them."""
    drafter, calls, fused_result = _fc_drafter()
    gen = torch.Generator().manual_seed(3)
    if layout == "strided-rows":
        features = torch.randn((10, 24), generator=gen)[::2]
        assert not features.is_contiguous()
    else:
        features = torch.randn(5 * 24 + 1, generator=gen)[1:].view(5, 24)
        assert features.is_contiguous() and features.data_ptr() % 32
    assert drafter.project_target_hidden(features) is fused_result
    (call,) = calls
    _check_fc_call(drafter, call, features)
    # Columns of contiguous rows that start at a 32-byte address.
    x = call[0]
    assert x.stride() == (24, 1) and (x.data_ptr() - 6 * x.element_size()) % 32 == 0


# -- o_proj and the MLP down projection --------------------------------------


def test_fused_projection_runs_the_fused_form_at_the_row_counts_the_load_compiled():
    gen = torch.Generator().manual_seed(4)
    calls = []

    def push_add_rmsnorm(x, weight, all_reduce, residual, norm_weight, eps):
        calls.append((x, weight, all_reduce, residual, norm_weight, eps))
        return "normed", "residual"

    drafter = _bare_drafter()
    drafter._tp_fusion_ops = SimpleNamespace(k31_dspark_push_add_rmsnorm=push_add_rmsnorm)
    linear = SimpleNamespace(weight=torch.randn((16, 6), generator=gen), all_reduce=_group(8, 3))
    x, residual, norm = torch.randn((5, 6), generator=gen), torch.zeros((5, 16)), _norm(16, gen)
    rows = frozenset({5})

    assert drafter._fused_projection(linear, x, residual, norm, rows) == ("normed", "residual")
    (call,) = calls
    assert call[0] is x and call[1] is linear.weight and call[2] is linear.all_reduce
    assert call[3] is residual and call[4] is norm.weight and call[5] == _EPS
    # Another row count keeps the three launches.
    assert drafter._fused_projection(linear, x[:4], residual[:4], norm, rows) is None
    assert drafter._fused_projection(linear, x, residual, norm, frozenset()) is None
    assert len(calls) == 1
    # Strided rows are fused all the same, as a copy: the row count alone decides, on every rank alike.
    wide = torch.randn((5, 12), generator=gen)
    assert drafter._fused_projection(linear, wide[:, :6], residual, norm, rows) is not None
    copied = calls[1][0]
    assert copied.is_contiguous() and torch.equal(copied, wide[:, :6])


# -- the block decode --------------------------------------------------------

_HIDDEN, _HEADS, _KV_HEADS, _HEAD_DIM, _INTERMEDIATE = 16, 4, 2, 4, 8
_LAYERS, _BLOCK, _WINDOW, _PAGE = 3, 3, 6, 4
#: The rows of a block decode of two requests.
_DECODE_ROWS = frozenset({2 * _BLOCK})


class _Projection:
    """A projection as the block decode calls it: ``x @ weight^T``, logged when it has a name."""

    def __init__(self, weight, log=None, name=None, all_reduce=None):
        self.weight, self.all_reduce = weight, all_reduce
        self._log, self._name = log, name

    def __call__(self, x):
        if self._name is not None:
            self._log.append(self._name)
        return F.linear(x, self.weight)


def _decode_drafter(monkeypatch, log: list):
    """A three-layer drafter of the plain (no Helix) block decode on a CPU, the norms and the activation replaced
    by their PyTorch forms, which log their calls. Returns ``(drafter, names)``: ``names`` maps a weight's id to
    the name the log gives its projection or norm."""
    gen = torch.Generator().manual_seed(5)
    names = {}

    def weight(name, *shape):
        w = torch.randn(shape, generator=gen) * shape[-1] ** -0.5
        names[id(w)] = name
        return w

    def norm(name, width=_HIDDEN):
        w = 1.0 + 0.1 * torch.randn(width, generator=gen)
        names[id(w)] = name
        return SimpleNamespace(weight=w, variance_epsilon=_EPS)

    def rmsnorm(x, w, eps):
        log.append(("norm", names[id(w)]))
        return F.rms_norm(x, (x.shape[-1],), w, eps)

    def add_rmsnorm(x, residual, w, eps):
        log.append(("add_norm", names[id(w)]))
        residual += x
        return F.rms_norm(residual, (residual.shape[-1],), w, eps), residual

    def silu_and_mul(x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up

    monkeypatch.setattr(dspark_drafter, "flashinfer_rmsnorm", rmsnorm)
    monkeypatch.setattr(dspark_drafter, "flashinfer_fused_add_rmsnorm", add_rmsnorm)
    monkeypatch.setattr(dspark_drafter, "silu_and_mul", silu_and_mul)

    group = _group(8, 3)
    layers = []
    for i in range(_LAYERS):
        attn = SimpleNamespace(
            num_heads_tp=_HEADS,
            num_kv_heads_tp=_KV_HEADS,
            kv_head_start=0,
            q_proj=_Projection(weight(f"q{i}", _HEADS * _HEAD_DIM, _HIDDEN)),
            k_proj=_Projection(weight(f"k{i}", _KV_HEADS * _HEAD_DIM, _HIDDEN)),
            v_proj=_Projection(weight(f"v{i}", _KV_HEADS * _HEAD_DIM, _HIDDEN)),
            o_proj=_Projection(weight(f"o{i}", _HIDDEN, _HEADS * _HEAD_DIM), log, f"o{i}", group),
            q_norm=norm(f"q_norm{i}", _HEAD_DIM),
            k_norm=norm(f"k_norm{i}", _HEAD_DIM),
        )
        mlp = SimpleNamespace(
            gate_up_proj=_Projection(weight(f"gate_up{i}", 2 * _INTERMEDIATE, _HIDDEN)),
            down_proj=_Projection(
                weight(f"down{i}", _HIDDEN, _INTERMEDIATE), log, f"down{i}", group
            ),
        )
        layers.append(
            SimpleNamespace(
                self_attn=attn,
                mlp=mlp,
                input_layernorm=norm(f"in{i}"),
                post_attention_layernorm=norm(f"post{i}"),
            )
        )
    drafter = _bare_drafter()
    drafter.model = SimpleNamespace(layers=layers, norm=norm("final"))
    drafter.head_dim, drafter.num_kv_heads, drafter._window = _HEAD_DIM, _KV_HEADS, _WINDOW
    drafter._helix_mapping = drafter._helix_exchange_mapping = None
    # The context rows' stacks are not read by a block decode.
    drafter._fused_kv_weight = torch.zeros(1)
    # Plain RoPE of 64 positions: entry [p, i] is exp(i p theta^(-2i / head_dim)).
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, _HEAD_DIM, 2, dtype=torch.float32) / _HEAD_DIM))
    angles = torch.outer(torch.arange(64, dtype=torch.float32), inv_freq)
    table = torch.polar(torch.ones_like(angles), angles)
    drafter._rope_table = lambda device: table
    return drafter, names


def _decode(drafter):
    """One block decode of two requests (5 and 2 context positions) over a fresh pool."""
    gen = torch.Generator().manual_seed(6)
    batch, pages = 2, 8
    noise = torch.randn((batch, _BLOCK, _HIDDEN), generator=gen)
    pool = [
        torch.randn((pages, 1, 1, _PAGE, 2 * _KV_HEADS * _HEAD_DIM), generator=gen)
        for _ in range(_LAYERS)
    ]
    ctx_len = torch.tensor([5, 2])
    positions = ctx_len.view(-1, 1) + torch.arange(_BLOCK)
    page_table = torch.arange(pages, dtype=torch.int32).view(batch, pages // batch)
    with torch.no_grad():
        return drafter.dflash_forward(
            noise, positions, ctx_len, torch.arange(batch), pool, page_table
        )


def _stand_in_ops(log: list, names: dict):
    """A fused form that computes what the three launches compute, and logs ``("fused", projection, norm)``."""

    def push_add_rmsnorm(x, weight, all_reduce, residual, norm_weight, eps):
        log.append(("fused", names[id(weight)], names[id(norm_weight)]))
        residual += F.linear(x, weight)
        return F.rms_norm(residual, (residual.shape[-1],), norm_weight, eps), residual

    return SimpleNamespace(k31_dspark_push_add_rmsnorm=push_add_rmsnorm)


def _launches_without_the_option() -> list:
    """The block decode's norms and reducing projections in the order it has always launched them."""
    launches = [("norm", "in0")]
    for i in range(_LAYERS):
        if i:
            launches.append(("add_norm", f"in{i}"))
        launches += [f"o{i}", ("add_norm", f"post{i}"), f"down{i}"]
    return launches + [("add_norm", "final")]


def test_block_decode_without_the_option_launches_what_it_always_did(monkeypatch):
    log = []
    drafter, _ = _decode_drafter(monkeypatch, log)
    out = _decode(drafter)
    assert out.shape == (2 * _BLOCK, _HIDDEN) and torch.isfinite(out).all()
    assert log == _launches_without_the_option()
    assert not drafter._tp_fusions_reported


def test_block_decode_fuses_every_reducing_projection_with_the_norm_that_reads_it(monkeypatch):
    log = []
    drafter, names = _decode_drafter(monkeypatch, log)
    want = _decode(drafter)
    del log[:]
    drafter._tp_fusion_ops = _stand_in_ops(log, names)
    drafter._o_proj_rows = drafter._down_rows = _DECODE_ROWS
    out = _decode(drafter)
    # o_proj with the post-attention norm; the down projection with the next layer's input norm, the last with
    # the final norm. No projection, add or norm is launched beside them but the first layer's input norm.
    fused = [("norm", "in0")]
    for i in range(_LAYERS):
        after = f"in{i + 1}" if i + 1 < _LAYERS else "final"
        fused += [("fused", f"o{i}", f"post{i}"), ("fused", f"down{i}", after)]
    assert log == fused
    assert torch.equal(out, want)
    assert drafter._tp_fusions_reported


def test_block_decode_keeps_the_three_launches_of_a_projection_the_load_did_not_compile(
    monkeypatch,
):
    log = []
    drafter, names = _decode_drafter(monkeypatch, log)
    want = _decode(drafter)
    del log[:]
    # The down projection's shard has no tactic (as on a group of four ranks): only o_proj is fused.
    drafter._tp_fusion_ops = _stand_in_ops(log, names)
    drafter._o_proj_rows = _DECODE_ROWS
    out = _decode(drafter)
    mixed = [("norm", "in0")]
    for i in range(_LAYERS):
        if i:
            mixed.append(("add_norm", f"in{i}"))
        mixed += [("fused", f"o{i}", f"post{i}"), f"down{i}"]
    assert log == mixed + [("add_norm", "final")]
    assert torch.equal(out, want)


def test_block_decode_at_a_row_count_the_load_did_not_compile_launches_what_it_always_did(
    monkeypatch,
):
    log = []
    drafter, names = _decode_drafter(monkeypatch, log)
    drafter._tp_fusion_ops = _stand_in_ops(log, names)
    drafter._o_proj_rows = drafter._down_rows = frozenset({2 * _BLOCK - 1, 2 * _BLOCK + 1})
    _decode(drafter)
    assert log == _launches_without_the_option()
    assert not drafter._tp_fusions_reported

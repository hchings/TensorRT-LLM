# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two options that change the kernels of the DSpark drafter's projections
(``ops/spec/dspark_drafter.K31DSparkDraftModel``).

``mxfp8_max_rows``: MXFP8 copies of the large projections (``fc``, the context rows' ``[K | V]`` stack, each layer's
stacked ``[q | k | v]`` and MLP down projections, the draft head), each on the family's MXFP8 projection
(``ops/gemm/mxfp8_linear``) for calls of up to its own row bound. ``fused_gate_up_silu``: each layer's MLP gate / up
projection and its SiLU-and-multiply in one kernel launch (``kernels/gemm/splitk_chunked``).

CPU: the drafter's side of the options. The switch of the one-launch gate / up, the constructor's rule, what a load
copies (each projection with a bound, none that ``tp_fusions`` fuses, the layers' projections for every layer or
for none, the head only where it is one plain BF16 projection), that a call takes its copy by its row count alone
and the one-launch kernel by its row count and where its rows are, and the block decode's launches with the options
off and on. The MXFP8 projection and the one-launch kernel are stand-ins that compute what they replace, so a block
decode with an option equals the one without it bit for bit here.

GPU (one sm_103 GPU), at the shapes a Helix rank of Kimi K3.1 holds. The copies are the reference quantization of
the weights as loaded, beside the unchanged BF16 weights; a projection on its copy is within the MXFP8 tolerance of
the BF16 one and is the BF16 one, bit for bit, above its bound. The one-launch gate / up reads each layer's rows in
the order of the kernel's tiles and is within the fused kernel's tolerance of the FP32 result and of the projection
and the activation. Both replay in a CUDA graph, and the load compiles every kernel a step launches. The projections
on the copies are checked with bounds just past the few-row kernel's rows and with the largest bounds the drafter
takes (the most rows the MXFP8 projection's few-row kernels serve), at which every row count is on those kernels.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels import gemm as kernels_package
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops import gemm as gemm_package
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    DSparkMxfp8Rows,
    K31DSparkDraftModel,
)

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

gpu = on_sm(103, cutedsl=True, reason="the drafter's projection kernels are the sm_103 targets'")
cpu_only = pytest.mark.cpu_only

_EPS = 1e-6
#: The largest row bound the drafter takes: the most rows the MXFP8 projection's few-row kernels serve
#: (``mxfp8_linear.MXFP8_LOWM_MAX_M``, which the constructor's test compares it with).
MOST_ROWS = 256
_OPS_MODULE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear"
_KERNEL_MODULE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.splitk_chunked"


def _bare_drafter() -> K31DSparkDraftModel:
    """A drafter without ``__init__``: the class-level defaults are all it has."""
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    nn.Module.__init__(drafter)
    return drafter


def _stand_in_ops(log: list):
    """The MXFP8 projection as the drafter calls it, over copies that are ``(weight, name)``: the BF16 product,
    logged as ``("mxfp8", name)``."""

    def project(x, weight, name):
        log.append(("mxfp8", name))
        return F.linear(x, weight)

    return SimpleNamespace(mxfp8_project=project)


# -- the options -------------------------------------------------------------


@cpu_only
@pytest.mark.parametrize("value, enabled", [(None, False), ("0", False), ("1", True)])
def test_gate_up_silu_switch(monkeypatch, value, enabled):
    name = "TRTLLM_K31_DSPARK_GATE_UP_SILU_KERNEL"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert dspark_drafter.dspark_gate_up_silu_kernel_enabled() is enabled


def _constructed(monkeypatch, **options) -> K31DSparkDraftModel:
    """The constructor over a stand-in backbone."""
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
    return K31DSparkDraftModel(config, max_draft_len=5, window=2048, **options)


def _assert_nothing_set_up(drafter) -> None:
    assert drafter._mxfp8_ops is None and drafter._head_mxfp8 is None
    assert drafter._fc_mxfp8 is None and drafter._context_kv_mxfp8 is None
    assert drafter._qkv_mxfp8 is None and drafter._down_mxfp8 is None
    assert drafter._gate_up_ops is None and drafter._gate_up_tactics is None
    assert drafter._gate_up_tiled is None


@cpu_only
@pytest.mark.parametrize("context_kv_only", [False, True], ids=["block-decode", "context-only"])
def test_constructor_keeps_the_options_but_for_a_context_only_drafter(monkeypatch, context_kv_only):
    """A context-only drafter runs on the context server, whose rows the options do not size, and decodes no
    block: it ignores both."""
    rows = DSparkMxfp8Rows(fc=6, qkv=40)
    drafter = _constructed(
        monkeypatch, context_kv_only=context_kv_only, mxfp8_max_rows=rows, fused_gate_up_silu=True
    )
    assert drafter._mxfp8_max_rows == (DSparkMxfp8Rows() if context_kv_only else rows)
    assert drafter._fused_gate_up_silu is not context_kv_only
    # Nothing is copied or set up before the weights load.
    _assert_nothing_set_up(drafter)


@cpu_only
def test_constructor_without_the_options_asks_for_neither(monkeypatch):
    drafter = _constructed(monkeypatch)
    assert drafter._mxfp8_max_rows == DSparkMxfp8Rows() == (0, 0, 0, 0, 0)
    assert drafter._fused_gate_up_silu is False


@cpu_only
def test_constructor_refuses_a_negative_row_bound(monkeypatch):
    with pytest.raises(ValueError, match="row bounds"):
        _constructed(monkeypatch, mxfp8_max_rows=DSparkMxfp8Rows(down=-1))


@cpu_only
@pytest.mark.parametrize("name", DSparkMxfp8Rows._fields)
def test_constructor_refuses_a_row_bound_past_the_few_row_kernels(monkeypatch, name):
    """The load compiles the MXFP8 projection's few-row kernels for 1 to the bound rows, and they serve
    ``MXFP8_LOWM_MAX_M`` rows at most. A larger bound would send its rows above that to the general MXFP8 GEMM,
    which no load compiled: the drafter takes the kernels' most rows and refuses one more."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
        MXFP8_LOWM_MAX_M,
    )

    assert MXFP8_LOWM_MAX_M == MOST_ROWS
    most = DSparkMxfp8Rows(**{name: MOST_ROWS})
    assert _constructed(monkeypatch, mxfp8_max_rows=most)._mxfp8_max_rows == most
    with pytest.raises(ValueError, match=f"at most {MOST_ROWS} rows"):
        _constructed(monkeypatch, mxfp8_max_rows=DSparkMxfp8Rows(**{name: MOST_ROWS + 1}))
    # A context-only drafter ignores the option, whatever it holds.
    ignored = _constructed(
        monkeypatch,
        context_kv_only=True,
        mxfp8_max_rows=DSparkMxfp8Rows(**{name: MOST_ROWS + 1}),
    )
    assert ignored._mxfp8_max_rows == DSparkMxfp8Rows()


@cpu_only
def test_a_drafter_without_the_options_copies_and_sets_up_nothing(monkeypatch):
    """Its loads do not even import the MXFP8 projection."""
    monkeypatch.delitem(sys.modules, _OPS_MODULE, raising=False)
    monkeypatch.delattr(gemm_package, "mxfp8_linear", raising=False)
    drafter = _bare_drafter()
    assert drafter._mxfp8_max_rows == DSparkMxfp8Rows() and not drafter._fused_gate_up_silu
    drafter._load_mxfp8_copies()
    drafter._load_head_mxfp8_copy()
    assert _OPS_MODULE not in sys.modules
    _assert_nothing_set_up(drafter)
    x = torch.randn((5, 8), generator=torch.Generator().manual_seed(0))
    assert drafter._mxfp8_projection(None, 0, x) is None
    assert drafter.mxfp8_head_logits(object(), x) is None
    assert drafter._gate_up_silu(0, x.to(torch.bfloat16)) is None


# -- the load ----------------------------------------------------------------

_LOAD_LAYERS = 2
#: The scales of a stand-in copy: a load reports the size of what it copied.
_SCALES = torch.zeros(4, dtype=torch.uint8)


def _loading_drafter(monkeypatch, rows: DSparkMxfp8Rows, served=lambda weight: True):
    """A two-layer drafter whose weights are loaded and whose ``[q | k | v]`` stacks are built, with the row
    bounds ``rows``, over a stand-in for the copy of one weight: ``served(weight)`` says whether the kernels serve
    it; a copy is ``(the weight, _SCALES)``. Returns ``(drafter, ops, asked)``: ``asked`` lists the ``(weight, row
    bound)`` a load asks a copy of."""
    asked = []

    def copy(self, ops, weight, max_rows):
        asked.append((weight, max_rows))
        return (weight, _SCALES) if served(weight) else None

    ops = SimpleNamespace()
    monkeypatch.setitem(sys.modules, _OPS_MODULE, ops)
    monkeypatch.setattr(gemm_package, "mxfp8_linear", ops, raising=False)
    monkeypatch.setattr(K31DSparkDraftModel, "_mxfp8_copy", copy)
    gen = torch.Generator().manual_seed(1)

    def weight(*shape):
        return nn.Parameter(torch.randn(shape, generator=gen), requires_grad=False)

    layers = []
    for _ in range(_LOAD_LAYERS):
        attn = SimpleNamespace(
            k_proj=SimpleNamespace(weight=weight(8, 16)),
            v_proj=SimpleNamespace(weight=weight(8, 16)),
            k_norm=SimpleNamespace(weight=weight(4), variance_epsilon=_EPS),
        )
        down_proj = SimpleNamespace(weight=weight(16, 6))
        layers.append(SimpleNamespace(self_attn=attn, mlp=SimpleNamespace(down_proj=down_proj)))
    drafter = _bare_drafter()
    drafter._mxfp8_max_rows = rows
    drafter.fc = nn.Linear(24, 16, bias=False)
    drafter.model = SimpleNamespace(layers=layers)
    drafter._fused_kv_weight = drafter._k_norm_stacked = None
    drafter._fused_qkv_weight = [torch.randn((32, 16), generator=gen) for _ in layers]
    return drafter, ops, asked


@cpu_only
def test_load_copies_every_projection_with_a_bound(monkeypatch):
    rows = DSparkMxfp8Rows(fc=6, context_kv=12, qkv=40, down=20, head=5)
    drafter, ops, asked = _loading_drafter(monkeypatch, rows)
    drafter._load_mxfp8_copies()
    layers = drafter.model.layers
    # fc, the context rows' stack (stacked by the load: every layer's K, then V), every layer's [q | k | v] stack
    # and down projection, each with its own bound. The head is the target's: not this load's.
    stack = drafter._fused_kv_weight
    assert stack.shape == (2 * _LOAD_LAYERS * 8, 16)
    assert torch.equal(stack[:8], layers[0].self_attn.k_proj.weight)
    assert torch.equal(stack[24:], layers[1].self_attn.v_proj.weight)
    want = [(drafter.fc.weight.data, 6), (stack, 12)]
    want += [(qkv, 40) for qkv in drafter._fused_qkv_weight]
    want += [(layer.mlp.down_proj.weight.data, 20) for layer in layers]
    assert len(asked) == len(want)
    for (weight, bound), (want_weight, want_bound) in zip(asked, want):
        assert weight.data_ptr() == want_weight.data_ptr() and bound == want_bound
    assert drafter._mxfp8_ops is ops
    copies = [
        drafter._fc_mxfp8,
        drafter._context_kv_mxfp8,
        *drafter._qkv_mxfp8,
        *drafter._down_mxfp8,
    ]
    assert len(copies) == len(asked)
    for copy, (weight, _) in zip(copies, asked):
        assert copy[0] is weight and copy[1] is _SCALES
    assert drafter._head_mxfp8 is None


@cpu_only
@pytest.mark.parametrize("name", ["fc", "context_kv", "qkv", "down"])
def test_load_copies_only_the_projections_with_a_bound(monkeypatch, name):
    """Each projection has its own bound: one can be on alone."""
    drafter, ops, asked = _loading_drafter(monkeypatch, DSparkMxfp8Rows(**{name: 6}))
    drafter._load_mxfp8_copies()
    copies = dict(
        fc=drafter._fc_mxfp8,
        context_kv=drafter._context_kv_mxfp8,
        qkv=drafter._qkv_mxfp8,
        down=drafter._down_mxfp8,
    )
    assert copies.pop(name) is not None and all(copy is None for copy in copies.values())
    assert len(asked) == (1 if name in ("fc", "context_kv") else _LOAD_LAYERS)
    assert all(bound == 6 for _, bound in asked)
    # Only a bound on the context rows stacks their weights at the load.
    assert (drafter._fused_kv_weight is not None) == (name == "context_kv")
    assert drafter._mxfp8_ops is ops


@cpu_only
def test_load_leaves_the_projections_the_tp_fusions_fuse(monkeypatch):
    """``fc`` split over the ranks and the fused down projection read the BF16 weights: the two forms are of one
    weight, and no copy of it is kept that no call would take."""
    rows = DSparkMxfp8Rows(fc=6, qkv=40, down=20)
    drafter, _, asked = _loading_drafter(monkeypatch, rows)
    drafter._fc_rows = frozenset({6, 12})
    drafter._down_rows = frozenset(range(1, 41))
    drafter._load_mxfp8_copies()
    assert drafter._fc_mxfp8 is None and drafter._down_mxfp8 is None
    assert [bound for _, bound in asked] == [40] * _LOAD_LAYERS and drafter._qkv_mxfp8 is not None


@cpu_only
def test_load_copies_the_layers_projections_for_every_layer_or_for_none(monkeypatch):
    rows = DSparkMxfp8Rows(fc=6, qkv=40, down=20)
    drafter, ops, _ = _loading_drafter(monkeypatch, rows)
    # The kernels serve every weight but the second layer's [q | k | v] stack and down projection.
    unserved = {
        drafter._fused_qkv_weight[1].data_ptr(),
        drafter.model.layers[1].mlp.down_proj.weight.data_ptr(),
    }
    monkeypatch.setattr(
        K31DSparkDraftModel,
        "_mxfp8_copy",
        lambda self, ops, weight, bound: (
            None if weight.data_ptr() in unserved else (weight, _SCALES)
        ),
    )
    drafter._load_mxfp8_copies()
    assert drafter._qkv_mxfp8 is None and drafter._down_mxfp8 is None
    assert drafter._fc_mxfp8 is not None and drafter._mxfp8_ops is ops


@cpu_only
def test_load_without_stacks_copies_no_q_k_v(monkeypatch):
    """Without the one-launch norm and RoPE the drafter runs its three BF16 projections: there is no stack."""
    drafter, _, asked = _loading_drafter(monkeypatch, DSparkMxfp8Rows(qkv=40))
    drafter._fused_qkv_weight = None
    drafter._load_mxfp8_copies()
    assert not asked and drafter._qkv_mxfp8 is None and drafter._mxfp8_ops is None


@cpu_only
def test_a_second_load_drops_the_copies_the_kernels_no_longer_serve(monkeypatch):
    rows = DSparkMxfp8Rows(fc=6, context_kv=12, qkv=40, down=20)
    drafter, _, _ = _loading_drafter(monkeypatch, rows)
    drafter._load_mxfp8_copies()
    assert drafter._fc_mxfp8 is not None and drafter._down_mxfp8 is not None
    monkeypatch.setattr(K31DSparkDraftModel, "_mxfp8_copy", lambda self, ops, weight, bound: None)
    drafter._load_mxfp8_copies()
    assert drafter._fc_mxfp8 is None and drafter._context_kv_mxfp8 is None
    assert drafter._qkv_mxfp8 is None and drafter._down_mxfp8 is None


def _weight(shape=(16, 64), device="cuda", dtype=torch.bfloat16):
    """What ``_mxfp8_copy`` reads of a weight before it hands it to the MXFP8 projection."""
    return SimpleNamespace(
        dim=lambda: len(shape), shape=shape, device=SimpleNamespace(type=device), dtype=dtype
    )


@cpu_only
def test_a_copy_is_the_quantized_weight_with_its_kernels_compiled():
    calls = []

    def quantize(weight):
        calls.append(("quantize", weight))
        return "values", "scales"

    def prewarm(values, scales, max_rows):
        calls.append(("prewarm", values, scales, max_rows))
        return 3

    ops = SimpleNamespace(
        MXFP8_SF_VEC=32,
        mxfp8_lowm_enabled=lambda: True,
        mxfp8_quantize_weight=quantize,
        mxfp8_prewarm_project=prewarm,
    )
    drafter, weight = _bare_drafter(), _weight()
    assert drafter._mxfp8_copy(ops, weight, 40) == ("values", "scales")
    assert calls == [("quantize", weight), ("prewarm", "values", "scales", 40)]
    # No kernel of the row range serves the weight: no copy.
    ops.mxfp8_prewarm_project = lambda values, scales, max_rows: 0
    assert drafter._mxfp8_copy(ops, weight, 40) is None


@cpu_only
@pytest.mark.parametrize(
    "weight, max_rows, lowm",
    [
        (_weight(), 0, True),
        (_weight(device="cpu"), 40, True),
        (_weight(dtype=torch.float32), 40, True),
        (_weight(shape=(4, 16, 64)), 40, True),
        (_weight(shape=(16, 48)), 40, True),
        (_weight(), 40, False),
    ],
    ids=["no-bound", "off-gpu", "not-bf16", "not-a-matrix", "no-whole-scale-blocks", "kernels-off"],
)
def test_no_copy_of_a_weight_the_few_row_kernels_do_not_serve(weight, max_rows, lowm):
    """Nothing is quantized for such a weight: the projection keeps its BF16 call."""

    def never(*args):
        raise AssertionError("the weight was quantized")

    ops = SimpleNamespace(
        MXFP8_SF_VEC=32,
        mxfp8_lowm_enabled=lambda: lowm,
        mxfp8_quantize_weight=never,
        mxfp8_prewarm_project=never,
    )
    assert _bare_drafter()._mxfp8_copy(ops, weight, max_rows) is None


def _head(**changes):
    head = dict(weight=torch.zeros((8, 16)), bias=None, has_any_quant=False, output_dtype=None)
    return SimpleNamespace(**{**head, **changes})


@cpu_only
def test_load_copies_a_plain_bf16_head(monkeypatch):
    drafter, ops, asked = _loading_drafter(monkeypatch, DSparkMxfp8Rows(head=40))
    drafter.lm_head = _head()
    drafter._load_mxfp8_copies()
    assert not asked and drafter._mxfp8_ops is None
    drafter._load_head_mxfp8_copy()
    ((weight, bound),) = asked
    assert weight.data_ptr() == drafter.lm_head.weight.data_ptr() and bound == 40
    assert drafter._head_mxfp8[0] is weight and drafter._mxfp8_ops is ops
    # A head that writes its logits in the weight's dtype is the same call.
    drafter.lm_head = _head(output_dtype=drafter.lm_head.weight.dtype)
    drafter._load_head_mxfp8_copy()
    assert len(asked) == 2 and drafter._head_mxfp8 is not None


@cpu_only
@pytest.mark.parametrize(
    "changes",
    [
        dict(bias=torch.zeros(8)),
        dict(has_any_quant=True),
        dict(output_dtype=torch.float64),
        dict(weight=None),
    ],
    ids=["bias", "quantized", "writes-another-dtype", "no-weight"],
)
def test_load_copies_no_head_that_is_more_than_one_bf16_projection(monkeypatch, changes):
    """The worker's call for the block logits is then not the product with the weight alone; and a load drops
    the copy of an earlier one."""
    drafter, _, asked = _loading_drafter(monkeypatch, DSparkMxfp8Rows(head=40))
    drafter.lm_head = _head()
    drafter._load_head_mxfp8_copy()
    assert drafter._head_mxfp8 is not None
    drafter.lm_head = _head(**changes)
    drafter._load_head_mxfp8_copy()
    assert len(asked) == 1 and drafter._head_mxfp8 is None


# -- the calls ---------------------------------------------------------------


@cpu_only
def test_a_call_takes_its_copy_by_its_row_count_alone():
    log = []
    drafter = _bare_drafter()
    drafter._mxfp8_ops = _stand_in_ops(log)
    gen = torch.Generator().manual_seed(2)
    weight, x = torch.randn((8, 6), generator=gen), torch.randn((12, 6), generator=gen)
    copy = (weight, "w")
    for rows in (1, 5, 12):
        out = drafter._mxfp8_projection(copy, 12, x[:rows])
        assert torch.equal(out, F.linear(x[:rows], weight))
    assert log == [("mxfp8", "w")] * 3
    # More rows than the bound, no rows, another shape, no copy: the caller's BF16 call.
    assert drafter._mxfp8_projection(copy, 11, x) is None
    assert drafter._mxfp8_projection(copy, 12, x[:0]) is None
    assert drafter._mxfp8_projection(copy, 12, x.view(2, 6, 6)) is None
    assert drafter._mxfp8_projection(None, 12, x) is None
    # Strided rows are the projection's to copy: the row count alone decides, on every rank alike.
    wide = torch.randn((5, 12), generator=gen)
    out = drafter._mxfp8_projection(copy, 12, wide[:, :6])
    assert torch.equal(out, F.linear(wide[:, :6], weight)) and len(log) == 4


def _fc_drafter(log: list, bound: int):
    drafter = _bare_drafter()
    drafter.fc = nn.Linear(24, 8, bias=False)
    drafter.hidden_norm = nn.RMSNorm(8, eps=_EPS)
    drafter._mxfp8_ops = _stand_in_ops(log)
    drafter._mxfp8_max_rows = DSparkMxfp8Rows(fc=bound)
    drafter._fc_mxfp8 = (drafter.fc.weight.data, "fc")
    return drafter


@cpu_only
def test_fc_projects_on_its_copy_up_to_the_bound():
    log = []
    drafter = _fc_drafter(log, 6)
    features = torch.randn((12, 24), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        for rows, on_copy in ((1, True), (6, True), (7, False), (12, False)):
            del log[:]
            want = drafter.hidden_norm(drafter.fc(features[:rows]))
            assert torch.equal(drafter.project_target_hidden(features[:rows]), want)
            assert log == ([("mxfp8", "fc")] if on_copy else [])
        # Features in another dtype are converted first, as for the BF16 call.
        del log[:]
        want = drafter.hidden_norm(drafter.fc(features[:6]))
        assert torch.equal(drafter.project_target_hidden(features[:6].double()), want)
        assert log == [("mxfp8", "fc")]


@cpu_only
def test_context_rows_project_on_the_copy_up_to_the_bound():
    """``[K | V]`` of every KV head and layer from one projection: on the copy for a slab of up to the bound."""
    layers, kv_heads, head_dim, hidden, bound = 2, 2, 4, 16, 6
    gen = torch.Generator().manual_seed(4)
    log = []
    drafter = _bare_drafter()
    drafter._num_attn_layers, drafter.num_kv_heads, drafter.head_dim = layers, kv_heads, head_dim
    drafter._fused_kv_weight = torch.randn(
        (layers * 2 * kv_heads * head_dim, hidden), generator=gen
    )
    drafter._k_norm_stacked = 1.0 + 0.1 * torch.randn((layers, head_dim), generator=gen)
    drafter._k_norm_eps = _EPS
    angles = torch.outer(torch.arange(64, dtype=torch.float32), torch.tensor([1.0, 0.01]))
    table = torch.polar(torch.ones_like(angles), angles)
    drafter._rope_table = lambda device: table
    hidden_states = torch.randn((12, hidden), generator=gen)
    positions = torch.randint(0, 64, (12,), generator=gen)
    drafter._mxfp8_ops = _stand_in_ops(log)
    drafter._mxfp8_max_rows = DSparkMxfp8Rows(context_kv=bound)
    for rows, on_copy in ((1, True), (bound, True), (bound + 1, False), (12, False)):
        # The same slab without a copy: the BF16 call.
        drafter._context_kv_mxfp8 = None
        want, _ = drafter.precompute_context_kv(hidden_states[:rows], positions[:rows])
        assert want.shape == (rows, layers, 1, 2 * kv_heads * head_dim) and log == []
        drafter._context_kv_mxfp8 = (drafter._fused_kv_weight, "kv")
        got, _ = drafter.precompute_context_kv(hidden_states[:rows], positions[:rows])
        assert torch.equal(got, want)
        assert log == ([("mxfp8", "kv")] if on_copy else [])
        del log[:]


@cpu_only
def test_head_logits_on_the_copy_of_the_drafters_own_head():
    log = []
    gen = torch.Generator().manual_seed(5)
    drafter = _bare_drafter()
    drafter.lm_head = _head(weight=torch.randn((8, 16), generator=gen))
    drafter._mxfp8_ops = _stand_in_ops(log)
    drafter._mxfp8_max_rows = DSparkMxfp8Rows(head=10)
    hidden_states = torch.randn((12, 16), generator=gen)
    # No copy: the worker asks the head.
    assert drafter.mxfp8_head_logits(drafter.lm_head, hidden_states[:5]) is None
    drafter._head_mxfp8 = (drafter.lm_head.weight, "head")
    logits = drafter.mxfp8_head_logits(drafter.lm_head, hidden_states[:5])
    assert torch.equal(logits, F.linear(hidden_states[:5], drafter.lm_head.weight))
    assert log == [("mxfp8", "head")]
    # More rows than the bound, or a head that is not the one the copy is of.
    assert drafter.mxfp8_head_logits(drafter.lm_head, hidden_states) is None
    assert drafter.mxfp8_head_logits(_head(), hidden_states[:5]) is None
    assert len(log) == 1


# -- the one-launch gate / up -------------------------------------------------


def _gate_up_layers(weights) -> list:
    """Layers that hold only their MLP's ``[gate | up]`` weights."""
    return [
        SimpleNamespace(mlp=SimpleNamespace(gate_up_proj=SimpleNamespace(weight=weight)))
        for weight in weights
    ]


def _stand_in_gate_up(log: list, names: dict):
    """The one-launch kernel as the drafter calls it, over weights in their own row order: the projection and the
    activation in FP32, logged as ``("gate_up_silu", the weight's name, tactic, PDL)``."""

    def run(x, weight_t, out, pdl, tactic):
        log.append(("gate_up_silu", names[weight_t.data_ptr()], tactic, pdl))
        gate, up = F.linear(x.float(), weight_t.t().float()).chunk(2, dim=-1)
        return out.copy_(F.silu(gate) * up)

    return SimpleNamespace(run_chunked_splitk_swiglu=run)


@cpu_only
def test_gate_up_load_sets_nothing_up_for_weights_off_a_gpu(monkeypatch):
    """The kernel reads BF16 weights on a GPU: for any other the load does not even import it, and it drops what
    an earlier load set up."""
    monkeypatch.delitem(sys.modules, _KERNEL_MODULE, raising=False)
    monkeypatch.delattr(kernels_package, "splitk_chunked", raising=False)
    weights = [
        nn.Parameter(torch.zeros((128, 256), dtype=torch.bfloat16), requires_grad=False)
        for _ in range(2)
    ]
    drafter = _bare_drafter()
    drafter.model = SimpleNamespace(layers=_gate_up_layers(weights))
    drafter._gate_up_ops, drafter._gate_up_tactics = object(), {5: (64, 8, 2, 2)}
    drafter._gate_up_tiled = {64: [weight.t() for weight in weights]}
    drafter._load_gate_up_silu_kernel()
    assert _KERNEL_MODULE not in sys.modules
    _assert_nothing_set_up(drafter)
    assert drafter._gate_up_silu(0, torch.zeros((5, 256), dtype=torch.bfloat16)) is None


@cpu_only
def test_gate_up_takes_the_kernel_by_its_row_count_and_where_its_rows_are():
    log = []
    gen = torch.Generator().manual_seed(8)
    weights = [torch.randn((16, 8), generator=gen).to(torch.bfloat16) for _ in range(2)]
    names = {weight.data_ptr(): f"gate_up{i}" for i, weight in enumerate(weights)}
    few, more = (64, 8, 2, 4), (64, 16, 2, 4)
    drafter = _bare_drafter()
    drafter._gate_up_ops = _stand_in_gate_up(log, names)
    drafter._gate_up_tactics = {1: few, 2: few, 3: more}
    drafter._gate_up_tiled = {64: [weight.t() for weight in weights]}
    drafter._gate_up_pdl = True
    x = torch.randn((4, 8), generator=gen).to(torch.bfloat16)
    # The layer's weight, the tactic of the row count and the load's PDL choice; a new [rows, gates] BF16 result.
    for layer_idx, rows, tactic in ((0, 1, few), (1, 2, few), (1, 3, more)):
        out = drafter._gate_up_silu(layer_idx, x[:rows])
        gate, up = F.linear(x[:rows].float(), weights[layer_idx].float()).chunk(2, dim=-1)
        assert out.shape == (rows, 8) and out.dtype == torch.bfloat16
        assert torch.equal(out, (F.silu(gate) * up).to(torch.bfloat16))
        assert log[-1] == ("gate_up_silu", f"gate_up{layer_idx}", tactic, True)
    assert len(log) == 3
    # A row count the load compiled nothing for, rows in another dtype, strided rows and rows off a 32-byte
    # address: the caller's projection and activation.
    assert drafter._gate_up_silu(0, x) is None
    assert drafter._gate_up_silu(0, x[:2].float()) is None
    wide = torch.randn((2, 16), generator=gen).to(torch.bfloat16)
    assert drafter._gate_up_silu(0, wide[:, ::2]) is None
    shifted = torch.zeros(2 * 8 + 16, dtype=torch.bfloat16)[1 : 1 + 2 * 8].view(2, 8)
    assert shifted.data_ptr() % 32 and drafter._gate_up_silu(0, shifted) is None
    assert len(log) == 3


# -- the block decode --------------------------------------------------------

_HIDDEN, _HEADS, _KV_HEADS, _HEAD_DIM, _INTERMEDIATE = 16, 4, 2, 4, 8
_LAYERS, _BLOCK, _WINDOW, _PAGE = 2, 3, 6, 4
#: The rows of a block decode of two requests.
_DECODE_ROWS = 2 * _BLOCK


class _Projection:
    """A projection as the block decode calls it: ``x @ weight^T``, logged under its name."""

    use_custom_cublas_mm = False

    def __init__(self, weight, log, name, all_reduce=None):
        self.weight, self.all_reduce = weight, all_reduce
        self._log, self._name = log, name

    def __call__(self, x):
        self._log.append(self._name)
        return F.linear(x, self.weight)


def _decode_drafter(monkeypatch, log: list, helix: bool):
    """A two-layer drafter of the block decode on a CPU whose projections log their calls; the norms, the
    activation and the all-reduce are their PyTorch forms. ``helix`` is the Helix decode on one stacked
    ``[q | k | v]`` projection per layer (the one-launch norm and RoPE), with stand-ins for its norm, plan and
    attention; else the plain decode on the three projections."""
    gen = torch.Generator().manual_seed(6)

    def weight(*shape):
        return torch.randn(shape, generator=gen) * shape[-1] ** -0.5

    def norm(width=_HIDDEN):
        return SimpleNamespace(
            weight=1.0 + 0.1 * torch.randn(width, generator=gen), variance_epsilon=_EPS
        )

    def add_rmsnorm(x, residual, w, eps):
        residual += x
        return F.rms_norm(residual, (residual.shape[-1],), w, eps), residual

    def silu_and_mul(x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up

    def all_reduce(x, handle, *fusion):
        log.append(("all_reduce", handle))
        return x

    monkeypatch.setattr(
        dspark_drafter, "flashinfer_rmsnorm", lambda x, w, eps: F.rms_norm(x, x.shape[-1:], w, eps)
    )
    monkeypatch.setattr(dspark_drafter, "flashinfer_fused_add_rmsnorm", add_rmsnorm)
    monkeypatch.setattr(dspark_drafter, "silu_and_mul", silu_and_mul)
    monkeypatch.setattr(dspark_drafter, "allreduce_module", all_reduce)

    layers = []
    for i in range(_LAYERS):
        attn = SimpleNamespace(
            num_heads_tp=_HEADS,
            num_heads_tp_cp=_HEADS,
            num_kv_heads_tp=_KV_HEADS,
            kv_head_start=0,
            q_proj=_Projection(weight(_HEADS * _HEAD_DIM, _HIDDEN), log, f"q{i}"),
            k_proj=_Projection(weight(_KV_HEADS * _HEAD_DIM, _HIDDEN), log, f"k{i}"),
            v_proj=_Projection(weight(_KV_HEADS * _HEAD_DIM, _HIDDEN), log, f"v{i}"),
            o_proj=_Projection(weight(_HIDDEN, _HEADS * _HEAD_DIM), log, f"o{i}"),
            q_norm=norm(_HEAD_DIM),
            k_norm=norm(_HEAD_DIM),
        )
        mlp = SimpleNamespace(
            gate_up_proj=_Projection(weight(2 * _INTERMEDIATE, _HIDDEN), log, f"gate_up{i}"),
            down_proj=_Projection(
                weight(_HIDDEN, _INTERMEDIATE), log, f"down{i}", f"the group of down{i}"
            ),
        )
        layers.append(
            SimpleNamespace(
                self_attn=attn, mlp=mlp, input_layernorm=norm(), post_attention_layernorm=norm()
            )
        )
    drafter = _bare_drafter()
    drafter.model = SimpleNamespace(layers=layers, norm=norm())
    drafter.head_dim, drafter.num_kv_heads, drafter._window = _HEAD_DIM, _KV_HEADS, _WINDOW
    drafter._helix_mapping = drafter._helix_exchange_mapping = None
    # The context rows' stack is not read by a block decode.
    drafter._fused_kv_weight = torch.zeros(1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, _HEAD_DIM, 2, dtype=torch.float32) / _HEAD_DIM))
    angles = torch.outer(torch.arange(64, dtype=torch.float32), inv_freq)
    table = torch.polar(torch.ones_like(angles), angles)
    drafter._rope_table = lambda device: table
    if not helix:
        return drafter

    stacks = [
        torch.cat([p.weight for p in (a.q_proj, a.k_proj, a.v_proj)])
        for a in (layer.self_attn for layer in layers)
    ]
    names = {stack.data_ptr(): f"qkv{i}" for i, stack in enumerate(stacks)}

    def bf16_linear(x, w, cublas):
        log.append(names[w.data_ptr()])
        return F.linear(x, w)

    def norm_rope(qkv, q_weight, q_eps, k_weight, k_eps, cos_sin, index, zero, heads, kv, dim):
        query = qkv[:, : heads * dim].reshape(qkv.shape[0], heads, dim)
        return F.rms_norm(query, (dim,), q_weight, q_eps), qkv[:, heads * dim :]

    monkeypatch.setattr(dspark_drafter, "bf16_linear", bf16_linear)
    monkeypatch.setattr(dspark_drafter, "fused_block_norm_rope", norm_rope)
    monkeypatch.setattr(dspark_drafter, "helix_gqa_window_plan", lambda *args, **kwargs: None)
    # The attention is not this test's: the queries stand for its output.
    monkeypatch.setattr(
        dspark_drafter,
        "helix_gqa_window_attention",
        lambda query, pool, plan, block_rows, kv_heads, head_dim, mapping: query,
    )
    drafter._helix_mapping = SimpleNamespace(cp_size=1, cp_rank=0)
    drafter._helix_fused_norm_rope = drafter._helix_fused_norm_rope_reported = True
    drafter._fused_qkv_weight = stacks
    return drafter


def _decode(drafter, batch: int = 2):
    """One block decode of ``batch`` requests over a fresh pool."""
    gen = torch.Generator().manual_seed(7)
    pages = 4 * batch
    noise = torch.randn((batch, _BLOCK, _HIDDEN), generator=gen)
    pool = [
        torch.randn((pages, 1, 1, _PAGE, 2 * _KV_HEADS * _HEAD_DIM), generator=gen)
        for _ in range(_LAYERS)
    ]
    ctx_len = torch.tensor([5, 2, 7, 3][:batch])
    positions = ctx_len.view(-1, 1) + torch.arange(_BLOCK)
    page_table = torch.arange(pages, dtype=torch.int32).view(batch, pages // batch)
    with torch.no_grad():
        return drafter.dflash_forward(
            noise, positions, ctx_len, torch.arange(batch), pool, page_table
        )


def _copies(drafter, log: list, rows: DSparkMxfp8Rows) -> None:
    """Give the drafter the stand-in copies of its layers' projections that have a bound in ``rows``."""
    layers = drafter.model.layers
    drafter._mxfp8_ops = _stand_in_ops(log)
    drafter._mxfp8_max_rows = rows
    if rows.qkv:
        drafter._qkv_mxfp8 = tuple(
            (stack, f"qkv{i}") for i, stack in enumerate(drafter._fused_qkv_weight)
        )
    if rows.down:
        drafter._down_mxfp8 = tuple(
            (layer.mlp.down_proj.weight, f"down{i}") for i, layer in enumerate(layers)
        )


def _launches(helix: bool, qkv: bool = False, down: bool = False) -> list:
    """The projections of a block decode in the order it launches them, with those on a copy as the stand-in
    logs them; the down projection's all-reduce is logged only where the drafter runs it after the copy."""
    launches = []
    for i in range(_LAYERS):
        if helix:
            launches.append(("mxfp8", f"qkv{i}") if qkv else f"qkv{i}")
        else:
            launches += [f"q{i}", f"k{i}", f"v{i}"]
        launches += [f"o{i}", f"gate_up{i}"]
        if down:
            launches += [("mxfp8", f"down{i}"), ("all_reduce", f"the group of down{i}")]
        else:
            launches.append(f"down{i}")
    return launches


@cpu_only
@pytest.mark.parametrize("helix", [False, True], ids=["plain", "helix"])
def test_block_decode_without_the_option_launches_what_it_always_did(monkeypatch, helix):
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix)
    out = _decode(drafter)
    assert out.shape == (_DECODE_ROWS, _HIDDEN) and torch.isfinite(out).all()
    assert log == _launches(helix)
    assert not drafter._mxfp8_reported and not drafter._gate_up_silu_reported


@cpu_only
@pytest.mark.parametrize(
    "rows",
    [
        DSparkMxfp8Rows(qkv=_DECODE_ROWS, down=_DECODE_ROWS),
        DSparkMxfp8Rows(qkv=_DECODE_ROWS),
        DSparkMxfp8Rows(down=_DECODE_ROWS),
    ],
    ids=["both", "q-k-v-alone", "down-alone"],
)
def test_helix_block_decode_projects_on_the_copies_up_to_their_bounds(monkeypatch, rows):
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    want = _decode(drafter)
    del log[:]
    _copies(drafter, log, rows)
    out = _decode(drafter)
    # Each layer's [q | k | v] on its copy; its down projection's partial on its copy, then the all-reduce the
    # projection would have run itself. Every other projection is the BF16 one.
    assert log == _launches(True, qkv=bool(rows.qkv), down=bool(rows.down))
    assert torch.equal(out, want)
    assert drafter._mxfp8_reported


@cpu_only
def test_plain_block_decode_keeps_its_three_projections(monkeypatch):
    """The stacked ``[q | k | v]`` is the one-launch norm and RoPE's: the decode without it reads no such copy."""
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=False)
    want = _decode(drafter)
    del log[:]
    drafter._fused_qkv_weight = [None] * _LAYERS
    _copies(drafter, log, DSparkMxfp8Rows(qkv=_DECODE_ROWS, down=_DECODE_ROWS))
    out = _decode(drafter)
    assert log == _launches(False, down=True)
    assert torch.equal(out, want)


@cpu_only
def test_a_down_projection_without_an_all_reduce_is_the_copy_alone(monkeypatch):
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    for layer in drafter.model.layers:
        layer.mlp.down_proj.all_reduce = None
    want = _decode(drafter)
    del log[:]
    _copies(drafter, log, DSparkMxfp8Rows(down=_DECODE_ROWS))
    out = _decode(drafter)
    assert log == [launch for launch in _launches(True, down=True) if launch[0] != "all_reduce"]
    assert torch.equal(out, want)


@cpu_only
def test_block_decode_above_the_bounds_launches_what_it_always_did(monkeypatch):
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    _copies(drafter, log, DSparkMxfp8Rows(qkv=_DECODE_ROWS - 1, down=_DECODE_ROWS - 1))
    _decode(drafter)
    assert log == _launches(True)
    assert not drafter._mxfp8_reported
    # One request's block is within the bounds.
    del log[:]
    _decode(drafter, batch=1)
    assert log == _launches(True, qkv=True, down=True) and drafter._mxfp8_reported


@cpu_only
def test_block_decode_leaves_a_down_projection_the_tp_fusions_fuse(monkeypatch):
    """A fused down projection is one call with its all-reduce and the norm: the copy is not asked."""
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    want = _decode(drafter)
    del log[:]
    _copies(drafter, log, DSparkMxfp8Rows(qkv=_DECODE_ROWS, down=_DECODE_ROWS))
    names = {
        layer.mlp.down_proj.weight.data_ptr(): f"down{i}"
        for i, layer in enumerate(drafter.model.layers)
    }

    def push_add_rmsnorm(x, weight, all_reduce, residual, norm_weight, eps):
        log.append(("fused", names[weight.data_ptr()]))
        residual += F.linear(x, weight)
        return F.rms_norm(residual, (residual.shape[-1],), norm_weight, eps), residual

    drafter._tp_fusion_ops = SimpleNamespace(k31_dspark_push_add_rmsnorm=push_add_rmsnorm)
    drafter._down_rows = frozenset({_DECODE_ROWS})
    out = _decode(drafter)
    fused = []
    for i in range(_LAYERS):
        fused += [("mxfp8", f"qkv{i}"), f"o{i}", f"gate_up{i}", ("fused", f"down{i}")]
    assert log == fused
    assert torch.equal(out, want)


@cpu_only
def test_block_decode_runs_the_gate_up_in_one_launch_where_the_kernel_takes_it(monkeypatch):
    """The decode asks the one-launch kernel for every layer's gate / up, and runs the projection and the
    activation of a layer the kernel does not take (the first one here)."""
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    want = _decode(drafter)
    del log[:]
    layers = drafter.model.layers

    def gate_up_silu(self, layer_idx, x):
        if layer_idx == 0:
            return None
        log.append(("gate_up_silu", layer_idx))
        gate, up = F.linear(x, layers[layer_idx].mlp.gate_up_proj.weight).chunk(2, dim=-1)
        return F.silu(gate) * up

    monkeypatch.setattr(K31DSparkDraftModel, "_gate_up_silu", gate_up_silu)
    out = _decode(drafter)
    launches = _launches(True)
    launches[launches.index("gate_up1")] = ("gate_up_silu", 1)
    assert log == launches
    assert torch.equal(out, want)
    assert drafter._gate_up_silu_reported and not drafter._mxfp8_reported


@cpu_only
def test_block_decode_keeps_the_projection_and_the_activation_for_rows_the_kernel_does_not_read(
    monkeypatch,
):
    """The rows of this decode are FP32: the kernel, set up for their count, is not launched."""
    log = []
    drafter = _decode_drafter(monkeypatch, log, helix=True)
    drafter._gate_up_ops = _stand_in_gate_up(log, {})
    drafter._gate_up_tactics = {_DECODE_ROWS: (64, 8, 2, 4)}
    drafter._gate_up_tiled = {
        64: [layer.mlp.gate_up_proj.weight.t() for layer in drafter.model.layers]
    }
    _decode(drafter)
    assert log == _launches(True)
    assert not drafter._gate_up_silu_reported


# -- GPU ---------------------------------------------------------------------

BF = torch.bfloat16
# A Helix rank's projections of the Kimi K3.1 drafter (hidden size 7,168; 96 query and 16 KV heads of 64; an eighth
# of the MLP's 14,336 columns; an eighth of the 163,840-row LM head), over two of its five layers.
HIDDEN, FEATURES, HEADS, KV_HEADS, HEAD_DIM = 7168, 35840, 96, 16, 64
DOWN_COLUMNS, HEAD_ROWS, GPU_LAYERS = 14336 // 8, 163840 // 8, 2
# Row bounds past the few-row kernel's rows, so that they also cover the two-kernel tactic; and the largest bounds
# the drafter takes, which cover every tactic a load compiles.
ROWS = DSparkMxfp8Rows(fc=48, context_kv=48, qkv=48, down=40, head=48)
MOST = DSparkMxfp8Rows(*(MOST_ROWS,) * len(DSparkMxfp8Rows._fields))
both_bounds = pytest.mark.parametrize(
    "bounds", [ROWS, MOST], ids=["past-the-few-row-kernel", "most"]
)
# Relative error of the MXFP8 projection: against the BF16 projection and the FP32 product (weight and input rows
# both rounded to E4M3), and against the product of the two dequantized operands (the BF16 rounding of the output).
TOL_VS_BF16, TOL_VS_DEQUANTIZED = 0.06, 0.02


def _parameter(gen: torch.Generator, *shape: int, scale: float = 0.02, dtype=BF) -> nn.Parameter:
    values = torch.randn(shape, device="cuda", generator=gen) * scale
    return nn.Parameter(values.to(dtype), requires_grad=False)


def _load_copies(drafter, rows: DSparkMxfp8Rows) -> None:
    """The copies of the drafter's two loads (its checkpoint, then the target's LM head) with the bounds ``rows``."""
    drafter._mxfp8_max_rows = rows
    drafter._load_mxfp8_copies()
    drafter._load_head_mxfp8_copy()


def _gpu_drafter(rows: DSparkMxfp8Rows = DSparkMxfp8Rows()):
    """A drafter without the constructor that holds what the loads and the projections read, the weights seeded
    and the ``[q | k | v]`` stacks built (as a load with the one-launch norm and RoPE builds them), after the two
    loads' copies with the row bounds ``rows``."""
    gen = torch.Generator(device="cuda").manual_seed(2026)
    drafter = _bare_drafter()
    drafter.fc = nn.Linear(FEATURES, HIDDEN, bias=False, device="cuda", dtype=BF)
    drafter.fc.weight.data.copy_(_parameter(gen, HIDDEN, FEATURES))
    drafter.hidden_norm = nn.RMSNorm(HIDDEN, eps=_EPS, device="cuda", dtype=BF)
    layers = []
    for _ in range(GPU_LAYERS):
        attn = SimpleNamespace(
            q_proj=SimpleNamespace(weight=_parameter(gen, HEADS * HEAD_DIM, HIDDEN)),
            k_proj=SimpleNamespace(weight=_parameter(gen, KV_HEADS * HEAD_DIM, HIDDEN)),
            v_proj=SimpleNamespace(weight=_parameter(gen, KV_HEADS * HEAD_DIM, HIDDEN)),
            k_norm=SimpleNamespace(
                weight=nn.Parameter(torch.ones(HEAD_DIM, device="cuda", dtype=BF)),
                variance_epsilon=_EPS,
            ),
        )
        down_proj = SimpleNamespace(weight=_parameter(gen, HIDDEN, DOWN_COLUMNS), all_reduce=None)
        layers.append(SimpleNamespace(self_attn=attn, mlp=SimpleNamespace(down_proj=down_proj)))
    drafter.model = SimpleNamespace(layers=layers)
    drafter.lm_head = _head(weight=_parameter(gen, HEAD_ROWS, HIDDEN))
    drafter._num_attn_layers, drafter.num_kv_heads, drafter.head_dim = (
        GPU_LAYERS,
        KV_HEADS,
        HEAD_DIM,
    )
    drafter._fused_kv_weight = drafter._k_norm_stacked = None
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    angles = torch.outer(torch.arange(4096, dtype=torch.float32), inv_freq)
    table = torch.polar(torch.ones_like(angles), angles).cuda()
    drafter._rope_table = lambda device: table
    drafter._build_fused_qkv_weights()
    _load_copies(drafter, rows)
    return drafter


def _rows(rows: int, width: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((rows, width), device="cuda", generator=gen) * 0.5).to(BF)


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)).item()


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _projections(drafter):
    """Each projection with a copy, the layers' as the second layer's: ``(name, row bound, BF16 weight, copy)``."""
    bounds = drafter._mxfp8_max_rows
    layers = drafter.model.layers
    return (
        ("fc", bounds.fc, drafter.fc.weight.data, drafter._fc_mxfp8),
        ("context_kv", bounds.context_kv, drafter._fused_kv_weight, drafter._context_kv_mxfp8),
        ("qkv", bounds.qkv, drafter._fused_qkv_weight[1], drafter._qkv_mxfp8[1]),
        ("down", bounds.down, layers[1].mlp.down_proj.weight.data, drafter._down_mxfp8[1]),
        ("head", bounds.head, drafter.lm_head.weight.data, drafter._head_mxfp8),
    )


@gpu
def test_copies_are_the_reference_quantization_beside_the_bf16_weights():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    on = _gpu_drafter()
    assert on._mxfp8_ops is None and on._fc_mxfp8 is None and on._head_mxfp8 is None
    assert on._qkv_mxfp8 is None and on._down_mxfp8 is None and on._context_kv_mxfp8 is None
    layers = on.model.layers
    attns = [layer.self_attn for layer in layers]
    # The BF16 weights as loaded: fc, the head, and every layer's [q | k | v] stack, K, V and down projection.
    loaded = [on.fc.weight.data, on.lm_head.weight.data, *on._fused_qkv_weight]
    loaded += [layer.mlp.down_proj.weight.data for layer in layers]
    before = [_bits(weight).clone() for weight in loaded]
    kv = torch.cat([torch.cat((a.k_proj.weight.data, a.v_proj.weight.data)) for a in attns])
    _load_copies(on, ROWS)
    assert len(on._qkv_mxfp8) == len(on._down_mxfp8) == GPU_LAYERS

    def check(weight, copy):
        values, scales = copy
        assert values.dtype == torch.float8_e4m3fn and values.shape == weight.shape
        ref_values, ref_scales = quantize_mxfp8_reference(weight)
        assert torch.equal(values.view(torch.uint8), ref_values.view(torch.uint8))
        assert torch.equal(scales, mxfp8_scales_to_r128c4(ref_scales))

    check(on.fc.weight.data, on._fc_mxfp8)
    check(on.lm_head.weight.data, on._head_mxfp8)
    for layer, stack, qkv, down in zip(layers, on._fused_qkv_weight, on._qkv_mxfp8, on._down_mxfp8):
        assert stack.shape == ((HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN)
        check(stack, qkv)
        check(layer.mlp.down_proj.weight.data, down)
    # The context rows' stack, which the load built: every layer's K rows, then its V rows.
    assert torch.equal(_bits(on._fused_kv_weight), _bits(kv))
    check(on._fused_kv_weight, on._context_kv_mxfp8)
    # The BF16 weights (larger calls, and every call of a projection without a bound, read them) keep their bits.
    for weight, bits in zip(loaded, before):
        assert torch.equal(_bits(weight), bits)

    # A second load copies the weights as they are then (twice the first: the same E4M3 values, other scales).
    copy = on._down_mxfp8[1]
    layers[1].mlp.down_proj.weight.data.mul_(2)
    on._load_mxfp8_copies()
    assert on._down_mxfp8[1][0] is not copy[0]
    check(layers[1].mlp.down_proj.weight.data, on._down_mxfp8[1])
    assert not torch.equal(on._down_mxfp8[1][1], copy[1])


@gpu
def test_no_copy_where_the_few_row_kernels_are_off(monkeypatch):
    """``TRTLLM_K31_MXFP8_LOWM=0``: the MXFP8 projection would quantize the rows and run the general MXFP8 GEMM,
    with nothing compiled at load. The drafter keeps no copy and its BF16 calls, and a load under it drops the
    copies of an earlier load."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm

    on = _gpu_drafter(ROWS)
    assert on._fc_mxfp8 is not None and on._head_mxfp8 is not None
    monkeypatch.setenv(mxfp8_lowm_gemm.ENV_MXFP8_LOWM, "0")
    on._load_mxfp8_copies()
    on._load_head_mxfp8_copy()
    assert on._fc_mxfp8 is None and on._context_kv_mxfp8 is None and on._head_mxfp8 is None
    assert on._qkv_mxfp8 is None and on._down_mxfp8 is None
    off = _gpu_drafter()
    features = _rows(6, FEATURES, 1)
    with torch.no_grad():
        assert torch.equal(
            _bits(on.project_target_hidden(features)), _bits(off.project_target_hidden(features))
        )
    assert on.mxfp8_head_logits(on.lm_head, _rows(5, HIDDEN, 2)) is None


@gpu
@both_bounds
def test_projections_on_the_copies_are_within_the_mxfp8_tolerance(bounds):
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
        dequantize_mxfp8,
        mxfp8_scales_to_r128c4,
        quantize_mxfp8_reference,
    )

    on = _gpu_drafter(bounds)
    for name, bound, weight, copy in _projections(on):
        w_dq = dequantize_mxfp8(*copy)
        for rows in sorted({1, 5, 6, 30, bound // 2, bound - 1, bound}):
            x = _rows(rows, weight.shape[1], rows)
            out = on._mxfp8_projection(copy, bound, x)
            bf16 = F.linear(x, weight)
            assert out.shape == bf16.shape and out.dtype == bf16.dtype == BF, name
            assert not torch.equal(_bits(out), _bits(bf16)), name
            assert _rel_err(out, bf16) < TOL_VS_BF16, f"{name} rows={rows}"
            xq, xs = quantize_mxfp8_reference(x)
            with true_fp32_matmul():
                fp32 = x.float() @ weight.float().t()
                exact = dequantize_mxfp8(xq, mxfp8_scales_to_r128c4(xs)) @ w_dq.t()
            assert _rel_err(out, fp32) < TOL_VS_BF16, f"{name} rows={rows}"
            assert _rel_err(out, exact) < TOL_VS_DEQUANTIZED, f"{name} rows={rows}"
        assert on._mxfp8_projection(copy, bound, _rows(bound + 1, weight.shape[1], 99)) is None


@gpu
@both_bounds
def test_the_drafters_calls_read_the_copies_up_to_their_bounds(bounds):
    """``fc`` with its norm, the context rows and the head logits, through the drafter's own entry points: on the
    copies up to the bound, and the BF16 calls, bit for bit, above it."""
    assert bounds.fc == bounds.context_kv == bounds.head
    off, on = _gpu_drafter(), _gpu_drafter(bounds)
    with torch.no_grad():
        for rows, within in ((6, True), (bounds.fc, True), (bounds.fc + 1, False)):
            features = _rows(rows, FEATURES, 10 + rows)
            ref, out = off.project_target_hidden(features), on.project_target_hidden(features)
            assert out.shape == ref.shape == (rows, HIDDEN) and out.dtype == BF
            assert torch.equal(_bits(out), _bits(ref)) is not within
            assert _rel_err(out, ref) < TOL_VS_BF16

            hidden = _rows(rows, HIDDEN, 20 + rows)
            positions = torch.arange(rows, device="cuda") * 7 % 4096
            ref, _ = off.precompute_context_kv(hidden, positions)
            out, _ = on.precompute_context_kv(hidden, positions)
            assert out.shape == ref.shape == (rows, GPU_LAYERS, 1, 2 * KV_HEADS * HEAD_DIM)
            assert torch.equal(_bits(out), _bits(ref)) is not within
            assert _rel_err(out, ref) < TOL_VS_BF16

            logits = on.mxfp8_head_logits(on.lm_head, hidden)
            assert (logits is not None) is within
            if within:
                ref = F.linear(hidden, on.lm_head.weight)
                assert logits.shape == ref.shape == (rows, HEAD_ROWS) and logits.dtype == BF
                assert _rel_err(logits, ref) < TOL_VS_BF16
    assert off.mxfp8_head_logits(off.lm_head, _rows(5, HIDDEN, 3)) is None


@gpu
@both_bounds
def test_projections_on_the_copies_replay_in_a_cuda_graph(bounds):
    on = _gpu_drafter(bounds)
    for name, bound, weight, copy in _projections(on):
        for rows in (5, bound):
            x = _rows(rows, weight.shape[1], 1)
            eager = on._mxfp8_projection(copy, bound, x).clone()
            torch.cuda.synchronize()
            g_in = torch.zeros_like(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = on._mxfp8_projection(copy, bound, g_in)
            g_in.copy_(x)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(g_out), _bits(eager)), f"{name} rows={rows}"


@gpu
@both_bounds
def test_the_load_compiles_the_kernels_of_every_row_count(bounds):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm

    def compiled() -> list:
        return [
            builder.cache_info().currsize
            for builder in (
                mxfp8_lowm_gemm._compiled_low_kernel,
                mxfp8_lowm_gemm._compiled_mid_kernel,
                mxfp8_lowm_gemm._compiled_mid_quant,
            )
        ]

    on = _gpu_drafter(bounds)
    kernels = compiled()
    assert all(kernels), kernels
    # Every row count a bound accepts, the largest the drafter takes included: all on the kernels of the load.
    for name, bound, weight, copy in _projections(on):
        x = _rows(bound, weight.shape[1], 7)
        for rows in range(1, bound + 1):
            assert mxfp8_lowm_gemm.can_run_mxfp8_lowm(x[:rows], *copy), f"{name} rows={rows}"
            assert on._mxfp8_projection(copy, bound, x[:rows]) is not None, f"{name} rows={rows}"
    torch.cuda.synchronize()
    assert compiled() == kernels, "a step compiled a kernel"
    # A second load of the same weights compiles nothing.
    on._load_mxfp8_copies()
    on._load_head_mxfp8_copy()
    assert compiled() == kernels


# The [gate | up] rows a Helix rank holds of the MLP's 14,336 gates and as many ups, and the rows the one-launch
# kernel is asked a tactic for.
GATE_UP_ROWS, GATE_UP_MAX_ROWS = 2 * 14336 // 8, 64
# The fused kernel's tolerance: against the FP32 result, and against the projection and the activation in BF16.
GATE_UP_ATOL, GATE_UP_RTOL = 1e-2, 1.6e-2


def _gate_up_drafter(out_features: int = GATE_UP_ROWS, dtype=BF, load: bool = True):
    """A drafter without the constructor that holds two layers' ``[gate | up]`` weights, seeded, after the load's
    set-up of the one-launch kernel (``load``)."""
    gen = torch.Generator(device="cuda").manual_seed(2027)
    weights = [
        _parameter(gen, out_features, HIDDEN, scale=HIDDEN**-0.5, dtype=dtype)
        for _ in range(GPU_LAYERS)
    ]
    drafter = _bare_drafter()
    drafter.model = SimpleNamespace(layers=_gate_up_layers(weights))
    if load:
        drafter._load_gate_up_silu_kernel()
    return drafter


def _gate_up_weights(drafter) -> list:
    return [layer.mlp.gate_up_proj.weight.data for layer in drafter.model.layers]


@gpu
def test_gate_up_load_sets_the_kernel_up_for_every_row_count_it_serves():
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
        splitk_chunked as kernel,
    )

    drafter = _gate_up_drafter(load=False)
    _assert_nothing_set_up(drafter)
    weights = _gate_up_weights(drafter)
    before = [_bits(weight).clone() for weight in weights]
    drafter._load_gate_up_silu_kernel()
    assert drafter._gate_up_ops is kernel and drafter._gate_up_pdl == get_env_enable_pdl()
    # The kernel's own tactic of every row count it serves.
    assert sorted(drafter._gate_up_tactics) == list(range(1, GATE_UP_MAX_ROWS + 1))
    for rows, tactic in drafter._gate_up_tactics.items():
        assert tactic == tuple(kernel.dspark_gate_up_swiglu_config(rows, GATE_UP_ROWS, HIDDEN))
    assert len(set(drafter._gate_up_tactics.values())) > 1
    # Every layer's rows in the order of those tactics' tiles (one tile height at this shape), transposed, beside
    # the layer's own weight, which keeps its bits.
    heights = {tactic[0] for tactic in drafter._gate_up_tactics.values()}
    assert set(drafter._gate_up_tiled) == heights == {64}
    for height, tiled in drafter._gate_up_tiled.items():
        assert len(tiled) == GPU_LAYERS
        for weight, weight_t in zip(weights, tiled):
            assert weight_t.shape == (HIDDEN, GATE_UP_ROWS) and weight_t.dtype == BF
            assert weight_t.data_ptr() != weight.data_ptr()
            reordered = kernel.permute_gate_up_weight(weight, height)
            assert torch.equal(_bits(weight_t.t()), _bits(reordered))
    for weight, bits in zip(weights, before):
        assert torch.equal(_bits(weight), bits)

    # A second load reorders the weights as they are then.
    tiled = drafter._gate_up_tiled[64][1]
    weights[1].mul_(2)
    drafter._load_gate_up_silu_kernel()
    assert drafter._gate_up_tiled[64][1] is not tiled
    reordered = kernel.permute_gate_up_weight(weights[1], 64)
    assert torch.equal(_bits(drafter._gate_up_tiled[64][1].t()), _bits(reordered))


@gpu
@pytest.mark.parametrize(
    "out_features, dtype",
    [(2 * 14336, BF), (GATE_UP_ROWS, torch.float32), (GATE_UP_ROWS + 32, BF)],
    ids=["the-whole-projection", "not-bf16", "no-whole-tiles"],
)
def test_gate_up_load_sets_nothing_up_for_weights_the_kernel_does_not_serve(out_features, dtype):
    """Every call then runs the projection and the activation; and a load drops what an earlier one set up."""
    served = _gate_up_drafter()
    assert served._gate_up_ops is not None
    drafter = _gate_up_drafter(out_features, dtype, load=False)
    drafter._gate_up_ops, drafter._gate_up_tactics = served._gate_up_ops, served._gate_up_tactics
    drafter._gate_up_tiled = served._gate_up_tiled
    drafter._load_gate_up_silu_kernel()
    _assert_nothing_set_up(drafter)
    assert drafter._gate_up_silu(0, _rows(5, HIDDEN, 1)) is None


@gpu
def test_gate_up_in_one_launch_is_within_the_fused_kernels_tolerance():
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul

    drafter = _gate_up_drafter()
    for layer_idx, weight in enumerate(_gate_up_weights(drafter)):
        # One and two requests' blocks, and each tactic's fewest and most rows.
        for rows in (1, 5, 8, 9, 10, 16, 17, 32, 33, 48, 49, GATE_UP_MAX_ROWS):
            x = _rows(rows, HIDDEN, 40 + rows)
            out = drafter._gate_up_silu(layer_idx, x)
            assert out.shape == (rows, GATE_UP_ROWS // 2) and out.dtype == BF
            with true_fp32_matmul():
                gate, up = (x.float() @ weight.float().t()).chunk(2, dim=-1)
            fp32 = F.silu(gate) * up
            where = f"layer {layer_idx} rows={rows}"
            assert (out.float() - fp32).abs().max().item() <= GATE_UP_ATOL, where
            unfused = dspark_drafter.silu_and_mul(F.linear(x, weight))
            torch.testing.assert_close(
                out.float(), unfused.float(), atol=GATE_UP_ATOL, rtol=GATE_UP_RTOL, msg=where
            )
    # More rows than the kernel has a tactic for, rows in another dtype, strided rows and rows off a 32-byte
    # address: the caller's projection and activation.
    x = _rows(GATE_UP_MAX_ROWS + 1, HIDDEN, 1)
    assert drafter._gate_up_silu(0, x) is None
    assert drafter._gate_up_silu(0, x[:5].float()) is None
    assert drafter._gate_up_silu(0, _rows(5, 2 * HIDDEN, 2)[:, ::2]) is None
    shifted = x.view(-1)[1 : 1 + 5 * HIDDEN].view(5, HIDDEN)
    assert shifted.data_ptr() % 32 and drafter._gate_up_silu(0, shifted) is None


@gpu
def test_gate_up_in_one_launch_replays_in_a_cuda_graph():
    drafter = _gate_up_drafter()
    for rows in (5, 40):
        x = _rows(rows, HIDDEN, rows)
        eager = drafter._gate_up_silu(1, x).clone()
        torch.cuda.synchronize()
        g_in = torch.zeros_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = drafter._gate_up_silu(1, g_in)
        g_in.copy_(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(g_out), _bits(eager)), rows


@gpu
def test_the_gate_up_load_compiles_the_kernel_of_every_row_count():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
        splitk_chunked as kernel,
    )

    drafter = _gate_up_drafter()
    compiled = kernel._compiled.cache_info().currsize
    assert compiled >= len(set(drafter._gate_up_tactics.values()))
    for layer_idx in range(GPU_LAYERS):
        for rows in range(1, GATE_UP_MAX_ROWS + 1):
            assert drafter._gate_up_silu(layer_idx, _rows(rows, HIDDEN, rows)) is not None
    torch.cuda.synchronize()
    assert kernel._compiled.cache_info().currsize == compiled, "a step compiled a kernel"
    # A second load of the same weights compiles nothing.
    drafter._load_gate_up_silu_kernel()
    assert kernel._compiled.cache_info().currsize == compiled

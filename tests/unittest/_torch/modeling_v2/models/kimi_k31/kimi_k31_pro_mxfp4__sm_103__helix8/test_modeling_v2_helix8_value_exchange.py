# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's route into the Helix value exchange (``K31MLA._helix_value_exchange``, the generation
attention that hands it the output buffer), on a stand-in layer and one sm_103 GPU.

The CP 8 group is emulated on the device: the peers' push-only launches, then the layer's launch through the route.
The route's result must be the bits of the same launch made directly, a step it does not serve must launch, take
and record nothing, and what only one rank can see (a tensor's place in memory, its no-op rows) must never make it
leave an exchange its peers run. The no-op rows a step's Top-K merge handed its combine are the route's only once
the step is its own: a served step takes them and the kernel reads them where they lie, a step it turns down
leaves them to the generic combine. The row limit is the target's unless ``ENV_HELIX_VALUE_MAX_ROWS`` asks for
another one, which the constructor reads; it is each rank's own setting, so the layer's first generation call
outside CUDA graph capture asks what the CP group's ranks hold and fails on a group that differs.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (  # noqa: E402
    helix_value as hv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (  # noqa: E402
    HelixDSAMetadataMixin,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_packed_proj import (  # noqa: E402
    PACKED_GATE_OUT,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import (  # noqa: E402
    helix_combine_noop_rows,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

WORLD, HEADS, PADDED = 8, 96, 128
OWNED = HEADS // WORLD
LATENT, VALUE = hv.LATENT, hv.VALUE
BF = torch.bfloat16
ROWS = 6
route = modeling.K31MLA._helix_value_exchange


def _group(rows_max=48):
    need = hv.K31HelixValue.bytes_needed(rows_max, HEADS, WORLD)
    buffers = [torch.empty(need, dtype=torch.uint8, device="cuda") for _ in range(WORLD)]
    group = [
        hv.K31HelixValue(buffers, r, rows_max, HEADS, pdl=False, compile_all=False)
        for r in range(WORLD)
    ]
    for g in group:
        g.arm()
    return group


def _inputs(rows, seed):
    """The group's padded attention outputs in rank order, the bounds whose zeros are each rank's no-op rows, and
    the V weight of every head."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    partials = torch.randn(WORLD, rows, PADDED * LATENT, device="cuda", generator=gen).to(BF)
    stats = torch.empty(WORLD, rows, PADDED, 2, device="cuda")
    stats[..., 0] = torch.randn(WORLD, rows, PADDED, device="cuda", generator=gen) * 4.0
    stats[..., 1] = torch.rand(WORLD, rows, PADDED, device="cuda", generator=gen) * 29.5 + 0.5
    bounds = (torch.rand(WORLD, rows, device="cuda", generator=gen) >= 0.3).int()
    bounds[:, 0] = 0  # row 0: no rank contributes
    v_full = (torch.randn(HEADS, VALUE, LATENT, device="cuda", generator=gen) / LATENT**0.5).to(BF)
    return partials, stats, bounds, v_full


def _of(rank, partials, stats, bounds, v_full):
    return (
        partials[rank][:, : HEADS * LATENT],
        stats[rank][:, :HEADS],
        bounds[rank] == 0,
        v_full[rank * OWNED : (rank + 1) * OWNED],
    )


def _push_peers(group, case, slot):
    for r in range(1, WORLD):
        partial, stat, mask, weight = _of(r, *case)
        group[r].run(partial, stat, mask, None, weight, slot, do_merge=False)


class _Metadata(HelixDSAMetadataMixin, SimpleNamespace):
    """What the route and the combine read of a Helix DSA metadata, with the family's own hand-off of the no-op
    rows."""


def _metadata(bounds, num_contexts=0):
    """A step's metadata as the route reads it: the per-token bounds whose zeros are this rank's no-op rows, and no
    token-sparse rows."""
    return _Metadata(
        num_contexts=num_contexts,
        helix_kv_bounds=bounds,
        _helix_spec_tokens_valid=True,
        _helix_num_rows=0,
    )


def _handed(metadata, rows):
    """Hand ``metadata`` the no-op rows of a step as its Top-K merge does: the leading rows of a longer bool buffer.
    None of them is set, unlike the rows the step's bounds give."""
    noop_rows = torch.zeros(rows + 3, dtype=torch.bool, device="cuda")[:rows]
    metadata.hand_helix_noop_rows(noop_rows)
    return noop_rows


def _layer(group, v_full, rows=ROWS, *, gate=True, layer_idx=7):
    hidden = torch.zeros(rows, 64, dtype=BF, device="cuda")
    packed = torch.empty(rows, 40 + OWNED * VALUE, device="cuda").uniform_(-4, 4).to(BF)
    layer = SimpleNamespace(
        _k31_helix_value_max_rows=modeling.K31MLA._k31_helix_value_max_rows,
        _k31_helix_value_rows=24,
        _k31_helix_value=group[0],
        _k31_helix_value_weight=None,
        _k31_output_gate_fused=None,
        mapping=SimpleNamespace(cp_rank=0),
        layer_idx=layer_idx,
        use_output_gate=gate,
        num_heads_tp=HEADS,
        num_heads_tp_cp=OWNED,
        num_heads_attn=PADDED,
        kv_lora_rank=LATENT,
        v_head_dim=VALUE,
        v_b_proj=v_full[:OWNED],
    )
    setattr(layer, PACKED_GATE_OUT, (hidden, packed[:, 40:]) if gate else None)
    return layer, hidden


def _output(rows=ROWS):
    return torch.empty(rows, OWNED * VALUE, dtype=BF, device="cuda")


def _agreeing_group(monkeypatch, asked=None):
    """The CP group as the layer's first call asks for it: every rank holds this rank's row limit."""

    def group_rows(mapping, heads, rows):
        if asked is not None:
            asked.append(("group", mapping, heads, rows))
        return (rows,) * WORLD

    monkeypatch.setattr(modeling, "helix_value_group_rows", group_rows)


def _untouched(layer, group, packed, recorded):
    """Nothing was launched, taken or recorded: the generic combine runs with the packed gate still pending."""
    assert getattr(layer, PACKED_GATE_OUT) is packed
    assert layer._k31_output_gate_fused is None
    assert (group[0].last_slot, group[0].last_position) == recorded
    torch.cuda.synchronize()
    assert group[0].armed()


@pytest.mark.parametrize("with_gate", [True, False])
def test_route_runs_the_exchange(with_gate):
    group = _group()
    case = _inputs(ROWS, 3)
    layer, hidden = _layer(group, case[3], gate=with_gate)
    gate = getattr(layer, PACKED_GATE_OUT)[1] if with_gate else None
    output = _output()

    # The first exchange of a step takes slot 2.
    _push_peers(group, case, 2)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    assert (group[0].last_slot, group[0].last_position) == (2, layer.layer_idx)
    if with_gate:
        # The kernel took the gate: the output gate passes this input's output through, once.
        assert getattr(layer, PACKED_GATE_OUT) is None
        assert layer._k31_output_gate_fused == hidden.data_ptr()
        assert modeling.K31GatedMLA._apply_output_gate(layer, hidden, output) is output
        assert layer._k31_output_gate_fused is None
    else:
        assert layer._k31_output_gate_fused is None

    _push_peers(group, case, 0)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, gate, weight, 0)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert group[0].armed()


def test_route_takes_the_no_op_rows_the_merge_handed(monkeypatch):
    """A served step takes the no-op rows its Top-K merge handed, in place of computing them, and the exchange's
    kernel reads them where the merge wrote them. The step's bounds have no zero here, so rows computed from them
    would hold no no-op row: the result is the launch made with the handed rows, and not the one made without a
    no-op row."""
    group = _group()
    case = _inputs(ROWS, 17)
    layer, _ = _layer(group, case[3], gate=False)
    partial, stat, mask, weight = _of(0, *case)
    assert bool(mask.any()) and not bool(mask.all())
    metadata = _metadata(torch.ones_like(case[2][0]))
    handed = _handed(metadata, ROWS)
    handed.copy_(mask)
    output = _output()
    given = []
    exchange = modeling.helix_value_exchange

    def spy(workspace, partial, stats, noop_rows, *rest):
        given.append(noop_rows)
        return exchange(workspace, partial, stats, noop_rows, *rest)

    monkeypatch.setattr(modeling, "helix_value_exchange", spy)

    _push_peers(group, case, 2)
    assert route(layer, case[0][0], case[1][0], metadata, output)
    assert len(given) == 1 and given[0].data_ptr() == handed.data_ptr()
    assert given[0].dtype == torch.bool and given[0].numel() == ROWS
    # Taken: a later combine of this metadata computes its rows.
    assert metadata.take_helix_noop_rows(ROWS) is None
    _push_peers(group, case, 0)
    expect = group[0].run(partial, stat, mask, None, weight, 0)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)
    _push_peers(group, case, 1)
    without = group[0].run(partial, stat, torch.zeros_like(mask), None, weight, 1)
    assert not torch.equal(output, without)
    torch.cuda.synchronize()
    assert group[0].armed()


def test_route_copies_what_only_this_rank_lays_out_differently():
    """Tensors the kernel cannot read where they lie (a partial or statistics at an odd offset, an output with a
    head axis) are copied: a rank must not leave an exchange its peers run."""
    group = _group()
    case = _inputs(ROWS, 13)
    layer, _ = _layer(group, case[3], gate=False)

    def shifted(tensor):
        flat = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="cuda")
        flat[1:] = tensor.reshape(-1)
        return flat[1:].view(tensor.shape)

    odd_partial, odd_stats = shifted(case[0][0]), shifted(case[1][0])
    assert odd_partial.data_ptr() % 16 and odd_stats.data_ptr() % 8
    # Every other row of a wider buffer, with the head axis the V projection's output view has.
    output = torch.empty(2 * ROWS, OWNED, VALUE, dtype=BF, device="cuda")[::2]
    assert not output.is_contiguous()

    _push_peers(group, case, 2)
    assert route(layer, odd_partial, odd_stats, _metadata(case[2][0]), output)
    _push_peers(group, case, 0)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight, 0)
    torch.testing.assert_close(output.reshape(ROWS, -1), expect, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case_name",
    [
        "off",
        "too_many_rows",
        "more_rows_than_a_launch_serves",
        "one_exchange_per_step",
        "context_rows",
        "fp32_partial",
        "other_latent_width",
        "fp64_statistics",
        "breakable_cuda_graph",
    ],
)
def test_route_declines(case_name, monkeypatch):
    """A step the route does not serve launches, takes and records nothing. The no-op rows its Top-K merge handed
    are still there for the generic combine, which takes them in place of computing them."""
    rows = 30 if case_name == "too_many_rows" else ROWS
    group = _group(rows_max=4 if case_name == "more_rows_than_a_launch_serves" else 48)
    case = _inputs(rows, 5)
    layer, _ = _layer(group, case[3], rows)
    partial, stat = case[0][0], case[1][0]
    metadata = _metadata(case[2][0])
    if case_name == "off":
        layer._k31_helix_value_rows = 0
    elif case_name == "one_exchange_per_step":
        # The layer's exchange of the last step was the group's last one.
        group[0].last_slot, group[0].last_position = 2, layer.layer_idx
    elif case_name == "context_rows":
        metadata.num_contexts = 1
    elif case_name == "fp32_partial":
        partial = partial.float()
    elif case_name == "other_latent_width":
        partial = partial[:, : PADDED * LATENT // 2]
    elif case_name == "fp64_statistics":
        stat = stat.double()
    elif case_name == "breakable_cuda_graph":
        monkeypatch.setattr(modeling, "is_in_breakable_cuda_graph", lambda: True)
    packed = getattr(layer, PACKED_GATE_OUT)
    recorded = (group[0].last_slot, group[0].last_position)
    handed = _handed(metadata, rows)
    assert not route(layer, partial, stat, metadata, _output(rows))
    _untouched(layer, group, packed, recorded)
    assert helix_combine_noop_rows(metadata, rows) is handed


def test_route_sets_up_the_group_workspace_in_its_first_step(monkeypatch):
    group = _group()
    case = _inputs(ROWS, 11)
    layer, _ = _layer(group, case[3], gate=False)
    layer._k31_helix_value = None
    layer._k31_helix_value_rows = None
    asked = []

    def rows_of(*args):
        asked.append(("rows", *args))
        return 16

    def workspace_of(*args):
        asked.append(("workspace", *args))
        return group[0]

    monkeypatch.setattr(modeling, "helix_value_rows", rows_of)
    _agreeing_group(monkeypatch, asked)
    monkeypatch.setattr(modeling, "helix_value_workspace", workspace_of)
    # Not while a CUDA graph is captured: the group's comparison of its limits and the setup are collective, and the
    # setup compiles kernels.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    output = _output()
    assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    assert asked == [] and layer._k31_helix_value_rows is None and layer._k31_helix_value is None
    # Nor does a layer that knows its limit set the workspace up there; the step's handed no-op rows stay for the
    # generic combine.
    layer._k31_helix_value_rows = 16
    metadata = _metadata(case[2][0])
    handed = _handed(metadata, ROWS)
    assert not route(layer, case[0][0], case[1][0], metadata, output)
    assert asked == [] and layer._k31_helix_value is None
    assert helix_combine_noop_rows(metadata, ROWS) is handed
    layer._k31_helix_value_rows = None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    _push_peers(group, case, 2)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output)
    # Once each: the deployment with the target's constant, the group with what the deployment takes of it, and
    # the workspace with that limit, not this step's rows: every rank asks for the same workspace.
    assert asked == [
        ("rows", layer.mapping, HEADS, modeling._K31_HELIX_VALUE_MAX_ROWS),
        ("group", layer.mapping, HEADS, 16),
        ("workspace", layer.mapping, HEADS, 16, modeling._K31_HELIX_VALUE_DEDICATED_PUSHERS),
    ]
    assert layer._k31_helix_value_rows == 16 and layer._k31_helix_value is group[0]
    _push_peers(group, case, 0)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight, 0)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)


def test_row_limit_override_parsing(monkeypatch):
    """Unset, empty or 0 keeps the target's limit; a row count up to the largest override is taken as is; anything
    else, the rows above it that the kernel's receive buffers hold included, is refused with the variable's name
    and what 0 keeps."""
    env, default, largest = (
        modeling.ENV_HELIX_VALUE_MAX_ROWS,
        modeling._K31_HELIX_VALUE_MAX_ROWS,
        modeling._K31_HELIX_VALUE_ENV_MAX_ROWS,
    )
    assert default <= largest == 96 < hv.MAX_ROWS
    monkeypatch.delenv(env, raising=False)
    assert modeling._helix_value_max_rows() == default
    for raw, rows in (
        ("", default),
        ("0", default),
        ("1", 1),
        (" 40 ", 40),
        (str(largest), largest),
    ):
        monkeypatch.setenv(env, raw)
        assert modeling._helix_value_max_rows() == rows
    for raw in ("-3", str(largest + 1), str(hv.MAX_ROWS), "1.5", "many"):
        monkeypatch.setenv(env, raw)
        with pytest.raises(ValueError, match=env) as error:
            modeling._helix_value_max_rows()
        assert f"the target's {default} rows" in str(error.value) and "off" not in str(error.value)
        assert f"1..{largest}" in str(error.value)


def test_the_largest_override_is_the_last_limit_with_push_only_ctas():
    """``_K31_HELIX_VALUE_ENV_MAX_ROWS`` is whole row tiles of the kernel, and on this GPU the last row count whose
    launch of the target's group still holds its layer of push-only CTAs (``K31HelixValue.run``)."""
    largest = modeling._K31_HELIX_VALUE_ENV_MAX_ROWS
    assert largest % hv.ROWS == 0
    rank = _group(rows_max=largest)[0]
    assert rank.rows_served == largest
    tiles = largest // hv.ROWS
    assert rank.sms >= 2 * rank.owned * tiles
    assert rank.sms < 2 * rank.owned * (tiles + 1)


def test_the_constructor_reads_the_override_under_helix(monkeypatch):
    """``K31MLA.__init__`` reads the row limit in its Helix branch, before it builds the attention backend, and a
    value outside the range fails the build there. The constructor runs up to that backend, on stand-ins of the
    layer's projections and norms."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix as helix_ops
    from tensorrt_llm.mapping import Mapping

    class Reached(Exception):
        pass

    def backend(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(helix_ops, "create_helix_attention", backend)
    monkeypatch.setattr(
        modeling,
        "k31_dsa_params",
        lambda *args: modeling.K31DSAParams.__new__(modeling.K31DSAParams),
    )
    monkeypatch.setattr(modeling, "_k31_decode_plan", lambda mapping: None)
    for name in ("K31Linear", "K31RMSNorm"):
        monkeypatch.setattr(modeling, name, lambda *args, **kwargs: torch.nn.Identity())

    def build(layer):
        modeling.K31MLA.__init__(
            layer,
            hidden_size=64,
            num_attention_heads=WORLD,
            num_key_value_heads=WORLD,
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
                world_size=WORLD,
                rank=0,
                cp_size=WORLD,
                tp_size=1,
                cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
                gpus_per_node=WORLD,
            ),
        )

    def built():
        # The layer as the constructor left it when it reached the attention backend.
        layer = modeling.K31MLA.__new__(modeling.K31MLA)
        with pytest.raises(Reached):
            build(layer)
        return layer

    env = modeling.ENV_HELIX_VALUE_MAX_ROWS
    monkeypatch.delenv(env, raising=False)
    assert built()._k31_helix_value_max_rows == modeling._K31_HELIX_VALUE_MAX_ROWS
    monkeypatch.setenv(env, "40")
    assert built()._k31_helix_value_max_rows == 40
    monkeypatch.setenv(env, "97")
    with pytest.raises(ValueError, match=env):
        build(modeling.K31MLA.__new__(modeling.K31MLA))


def test_a_layer_built_without_init_asks_for_the_targets_limit():
    bare = modeling.K31MLA.__new__(modeling.K31MLA)
    assert bare._k31_helix_value_max_rows == modeling._K31_HELIX_VALUE_MAX_ROWS


@pytest.mark.parametrize(
    "override, rows, served",
    [(96, 25, True), (96, 96, True), (40, 40, True), (40, 41, False), (96, 97, False)],
)
def test_route_follows_the_override_of_the_row_limit(monkeypatch, override, rows, served):
    """A step above ``_K31_HELIX_VALUE_MAX_ROWS`` is left to the separate kernels; with ``ENV_HELIX_VALUE_MAX_ROWS``
    the layer asks the deployment for the override's rows, and the same step runs the exchange where it has at most
    that many rows (the bits of the same launch made directly) and is left to the separate kernels where it has one
    row more."""
    default = modeling._K31_HELIX_VALUE_MAX_ROWS
    assert rows > default
    group = _group(rows_max=96)
    case = _inputs(rows, 21)
    asked = []

    def rows_of(mapping, heads, max_rows):
        asked.append(max_rows)
        return min(max_rows, hv.MAX_ROWS)

    monkeypatch.setattr(modeling, "helix_value_rows", rows_of)
    _agreeing_group(monkeypatch)

    def layer_of():
        # A layer as __init__ leaves it under Helix: the limit read once, the deployment not asked yet.
        layer, _ = _layer(group, case[3], rows, gate=False)
        layer._k31_helix_value_max_rows = modeling._helix_value_max_rows()
        layer._k31_helix_value_rows = None
        return layer

    monkeypatch.delenv(modeling.ENV_HELIX_VALUE_MAX_ROWS, raising=False)
    layer = layer_of()
    assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output(rows))
    assert asked == [default] and layer._k31_helix_value_rows == default
    _untouched(layer, group, None, (None, None))

    monkeypatch.setenv(modeling.ENV_HELIX_VALUE_MAX_ROWS, str(override))
    layer = layer_of()
    output = _output(rows)
    if served:
        _push_peers(group, case, 2)
    assert route(layer, case[0][0], case[1][0], _metadata(case[2][0]), output) is served
    assert asked == [default, override] and layer._k31_helix_value_rows == override
    if not served:
        _untouched(layer, group, None, (None, None))
        return
    assert (group[0].last_slot, group[0].last_position) == (2, layer.layer_idx)
    _push_peers(group, case, 0)
    partial, stat, mask, weight = _of(0, *case)
    expect = group[0].run(partial, stat, mask, None, weight, 0)
    torch.testing.assert_close(output, expect, rtol=0, atol=0)
    torch.cuda.synchronize()
    assert group[0].armed()


def test_route_refuses_a_group_whose_ranks_hold_different_limits(monkeypatch):
    """The row limit is each rank's own setting. Ranks with different limits would part at a step of the rows
    between them, and the exchange's merges wait for their peers with no timeout: the layer's first generation call
    outside CUDA graph capture, whatever its rows, learns what the group's ranks hold and fails on a group that
    differs, with the variable's name. Nothing is launched, taken or set up."""
    rows = 30  # a step this rank leaves to the separate kernels, and a rank with the override would not
    group = _group()
    case = _inputs(rows, 14)
    layer, _ = _layer(group, case[3], rows)
    layer._k31_helix_value = None
    layer._k31_helix_value_rows = None
    packed = getattr(layer, PACKED_GATE_OUT)
    default = modeling._K31_HELIX_VALUE_MAX_ROWS
    assert rows > default
    held = [default] * WORLD
    held[5] = 96
    asked = []

    def group_rows(*args):
        asked.append(args)
        return tuple(held)

    def no_workspace(*args):
        raise AssertionError("the workspace was asked for")

    monkeypatch.setattr(modeling, "helix_value_rows", lambda mapping, heads, max_rows: max_rows)
    monkeypatch.setattr(modeling, "helix_value_group_rows", group_rows)
    monkeypatch.setattr(modeling, "helix_value_workspace", no_workspace)
    for _ in range(2):
        with pytest.raises(ValueError, match=modeling.ENV_HELIX_VALUE_MAX_ROWS) as error:
            route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output(rows))
        assert str(held) in str(error.value)
        # The limit stays unknown: the next call fails the same way.
        assert layer._k31_helix_value_rows is None
    assert asked == [(layer.mapping, HEADS, default)] * 2
    _untouched(layer, group, packed, (None, None))
    # A group that holds one limit: the step is turned down by its rows, as on every rank.
    held[5] = default
    assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output(rows))
    assert layer._k31_helix_value_rows == default
    _untouched(layer, group, packed, (None, None))


def test_a_deployment_without_the_exchange_asks_no_group(monkeypatch):
    group = _group()
    case = _inputs(ROWS, 15)
    layer, _ = _layer(group, case[3])
    layer._k31_helix_value = None
    layer._k31_helix_value_rows = None
    packed = getattr(layer, PACKED_GATE_OUT)

    def no_group(*args):
        raise AssertionError("the group was asked")

    monkeypatch.setattr(modeling, "helix_value_rows", lambda *args: 0)
    monkeypatch.setattr(modeling, "helix_value_group_rows", no_group)
    assert not route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output())
    assert layer._k31_helix_value_rows == 0
    _untouched(layer, group, packed, (None, None))


def test_route_keeps_the_generic_combine_after_a_failed_setup(monkeypatch):
    group = _group()
    case = _inputs(ROWS, 12)
    layer, _ = _layer(group, case[3])
    layer._k31_helix_value = None
    asked = []
    monkeypatch.setattr(modeling, "helix_value_workspace", lambda *args: asked.append(args))
    packed = getattr(layer, PACKED_GATE_OUT)
    for _ in range(2):
        metadata = _metadata(case[2][0])
        handed = _handed(metadata, ROWS)
        assert not route(layer, case[0][0], case[1][0], metadata, _output())
        # The step is the generic combine's, with the no-op rows its merge handed.
        assert helix_combine_noop_rows(metadata, ROWS) is handed
    # Asked once; the layer is off from then on, on every rank.
    assert len(asked) == 1 and layer._k31_helix_value_rows == 0
    _untouched(layer, group, packed, (None, None))


def test_route_fails_on_a_noop_mask_that_misses_rows():
    """Only this rank sees its no-op rows. A mask that does not cover the step's rows is an error, not a quiet no
    that would leave the peers' kernels waiting for this rank's partials."""
    group = _group()
    case = _inputs(ROWS, 5)
    layer, _ = _layer(group, case[3])
    packed = getattr(layer, PACKED_GATE_OUT)
    metadata = _metadata(case[2][0][: ROWS - 1])
    with pytest.raises(ValueError, match="no-op mask"):
        route(layer, case[0][0], case[1][0], metadata, _output())
    # The route reads the rows once the step is the exchange's, so the step's slot is recorded; nothing was
    # launched, and the gate is still pending.
    assert (group[0].last_slot, group[0].last_position) == (2, layer.layer_idx)
    assert getattr(layer, PACKED_GATE_OUT) is packed
    assert layer._k31_output_gate_fused is None
    torch.cuda.synchronize()
    assert group[0].armed()
    # A step every rank turns down (here: the deployment does not take the exchange) leaves the mask to the
    # generic combine.
    layer._k31_helix_value_rows = 0
    assert not route(layer, case[0][0], case[1][0], metadata, _output())


def test_route_keeps_the_gate_pending_when_the_launch_fails():
    group = _group()
    case = _inputs(ROWS, 6)
    layer, _ = _layer(group, case[3])
    packed = getattr(layer, PACKED_GATE_OUT)

    def no_launch(*args, **kwargs):
        raise RuntimeError("no launch")

    group[0].run = no_launch
    with pytest.raises(RuntimeError, match="no launch"):
        route(layer, case[0][0], case[1][0], _metadata(case[2][0]), _output())
    # The gate was not applied: it stays with the generic gate.
    assert getattr(layer, PACKED_GATE_OUT) is packed
    assert layer._k31_output_gate_fused is None


@pytest.mark.parametrize("served", [True, False])
def test_generation_attention_ends_in_the_value_buffer_of_a_served_step(monkeypatch, served):
    """``_attn_forward_gen`` hands a generation phase's output buffer to the route: a served step returns None with
    the values in the buffer, any other step the combined latent for the V projection; a phase without a value
    buffer never asks."""
    calls = []
    partial, stats, latent, metadata, buffer = object(), object(), object(), object(), object()
    monkeypatch.setattr(modeling, "helix_mla_partials", lambda mla, q, md, **kw: (partial, stats))
    monkeypatch.setattr(
        modeling, "helix_mla_combine", lambda mla, p, s, md: calls.append("combine") or latent
    )

    def exchange(p, s, md, out):
        assert (p, s, md, out) == (partial, stats, metadata, buffer)
        calls.append("exchange")
        return served

    layer = SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: True),
        _helix_value_exchange=exchange,
        _k31_helix_one_block_per_row=False,
    )
    forward = modeling.K31MLA._attn_forward_gen
    assert forward(layer, object(), metadata) is latent
    assert calls == ["combine"]
    del calls[:]
    result = forward(layer, object(), metadata, value_out=buffer)
    if served:
        assert result is None and calls == ["exchange"]
    else:
        assert result is latent and calls == ["exchange", "combine"]

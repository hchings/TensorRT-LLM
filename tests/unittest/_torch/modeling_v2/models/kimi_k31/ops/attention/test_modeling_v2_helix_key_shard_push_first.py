# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The push-first form of the key-sharded decode Top-K under Helix (``ops/attention/helix_key_shard_push_first.py``,
the entry ``rubin_dsa_key_shard_push_merge``): the pack and the merge of a small step as one launch.

CPU: the environment switch (off by default, its bounds, a bad value names the variable); with it off, the
workspace builder's call and the group's state are the ones they were; what a rank announces and what the group
agrees on (a rank without the switch or with another value raises and names the variable, a rank that cannot run
the form keeps the whole group on the pack and the merge, as does a workspace without room); which steps take the
form, and on which arguments; that a step in the form writes the Helix combine's no-op rows where the merge would
and hands them to the step's combine, and writes none where the merge writes none; when a prediction takes its rows
as paged-pool indices; the layout behind the base workspace; the checksum term of a padding key.

GPU (sm_103): every rank of a group on one GPU, each on its own stream, as the ranks of a server run at once. The
rows, counts and mask of a step equal the merge reference bit for bit: with the radix and the GVR local Top-K and
with ranks on different kernels, tails, short rows, rows without a key, equal scores at the boundary, a rank that
holds more than its share (the exact re-selection), 1 to 64 rows; as paged-pool indices they equal the engine's
conversion of those rows; steps of the two forms alternate over one workspace; a step captured in CUDA graphs (one
per rank) replays on new scores and lengths; the kernels compiled ahead are the ones a step launches; a row whose
padding keys have not arrived is not taken. Through the step's own call on the family's metadata, the one launch
also writes the combine's no-op rows, which the call's combine takes: bit for bit the reference's mask and the rows
a combine computes from the same step, on verify windows and on one row per request, with either local kernel, as
local and as paged-pool indices, and replayed from a captured step.

The four-rank run of the whole step is ``test_modeling_v2_helix_key_shard.py``.
"""

import time
from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above
from _rubin_dsa_metadata_util import bare  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    rubin_dsa_key_shard as kernels,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_key_shard import (
    KEY_SHARD_LOCAL_K,
    KEY_SHARD_PUSH_FIRST_MAX_ROWS,
    key_shard_bytes_needed,
    key_shard_push_first,
    key_shard_push_first_announce,
    key_shard_push_first_announced,
    key_shard_push_first_bytes_needed,
    key_shard_push_first_compile,
    key_shard_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
    helix_key_shard_push_first as push_first,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.convert_req_index_to_global import (
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import K31HelixDSAMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    _pool_indices,
    rubin_dsa_key_shard_ws,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_merge as merge_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_pack as pack_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_push_merge as push_merge_op,
)

cpu_only = pytest.mark.cpu_only
#: The device the family takes the deterministic GVR Top-K on (``gvr_topk_device``); the radix kernel is CuTe DSL.
on_gpu = on_sm(103, cutedsl=True)

_ENV = push_first.ENV_PUSH_FIRST_MAX_ROWS
_TOP_K = 2048
_PAGE = 64


class _Logs:
    """Stands in for a module's logger."""

    def __init__(self):
        self.lines = []

    def info(self, line):
        self.lines.append(line)

    def warning(self, line):
        self.lines.append("WARNING " + line)


@pytest.fixture
def switch(monkeypatch):
    """``switch(value)``: the environment switch set to ``value`` (None: unset), read afresh; the reader's cache
    is cleared again when the test ends."""
    reader = push_first.helix_key_shard_push_first_max_rows

    def set_to(value):
        if value is None:
            monkeypatch.delenv(_ENV, raising=False)
        else:
            monkeypatch.setenv(_ENV, value)
        reader.cache_clear()

    reader.cache_clear()
    yield set_to
    reader.cache_clear()


# --- the switch ---


@cpu_only
@pytest.mark.parametrize(
    "value, rows",
    [(None, 0), ("", 0), ("  ", 0), ("0", 0), ("1", 1), (" 6 ", 6), ("64", 64)],
)
def test_the_switch_is_off_by_default_and_gives_the_row_bound(switch, value, rows):
    switch(value)
    assert push_first.helix_key_shard_push_first_max_rows() == rows
    assert KEY_SHARD_PUSH_FIRST_MAX_ROWS == 64


@cpu_only
@pytest.mark.parametrize("value", ["65", "-1", "1.5", "on", "true", "6 rows", "0x10"])
def test_a_bad_value_raises_and_names_the_variable(switch, value):
    switch(value)
    with pytest.raises(ValueError, match=f"{_ENV}='{value}': expected 0 .off. or .* 1 to 64"):
        push_first.helix_key_shard_push_first_max_rows()


@cpu_only
def test_the_switch_is_read_once(switch, monkeypatch):
    switch("6")
    assert push_first.helix_key_shard_push_first_max_rows() == 6
    monkeypatch.setenv(_ENV, "12")
    assert push_first.helix_key_shard_push_first_max_rows() == 6


# --- with the switch off, the group's workspace and state are the ones they were ---


def _deployment(monkeypatch, cp_rank=3):
    """What ``helix._helix_key_shard`` reads of a step's metadata on a CP 8 rank, over a builder that records its
    call: ``(metadata, calls)``."""
    calls = []
    ws = SimpleNamespace(
        local_logits=torch.zeros(1, 8),
        local_topk=torch.zeros(1, 8, dtype=torch.int32),
        local_width=131_328,
        rows_max=6,
        rank=cp_rank,
    )

    def builder(*args, **kwargs):
        calls.append((args, kwargs))
        return ws

    repurposed = SimpleNamespace(tp_size=8, tp_rank=cp_rank)
    mapping = SimpleNamespace(
        cp_size=8, cp_rank=cp_rank, pp_rank=0, repurpose_helix_cp_to_tp=lambda: repurposed
    )
    metadata = SimpleNamespace(
        mapping=mapping,
        kv_cache_manager=SimpleNamespace(max_blocks_per_seq=2_052, max_draft_len=5),
        _draft_sizing_cap=0,
        max_num_sequences=1,
    )
    monkeypatch.setattr(helix, "_KEY_SHARDS", {})
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_ws", builder)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return metadata, calls, ws, repurposed


@cpu_only
@pytest.mark.parametrize("value", [None, "0"])
def test_off_the_workspace_is_built_as_before_and_nothing_compiles(switch, monkeypatch, value):
    switch(value)
    compiled = []
    monkeypatch.setattr(
        push_first, "key_shard_push_first_compile", lambda *a, **k: compiled.append((a, k))
    )
    monkeypatch.setattr(
        helix,
        "helix_key_shard_push_first_agreed",
        lambda ws: pytest.fail("no agreement is read with the switch off"),
    )
    assert push_first.helix_key_shard_push_first_announce(8, _TOP_K) == {}
    metadata, calls, ws, repurposed = _deployment(monkeypatch)
    shard = helix._helix_key_shard(metadata, _TOP_K)
    # The builder's call of a deployment without the switch: four positional arguments, no keyword.
    assert calls == [((repurposed, 6, _TOP_K, 131_328), {})]
    assert shard.ws is ws and shard.push_first is None and not compiled
    # A state built without the argument, as other callers build it, takes no step in the form either.
    assert helix._HelixKeyShard(ws).push_first is None


@cpu_only
@pytest.mark.parametrize(
    "compiles, sms, ready", [(True, 152, True), (False, 152, False), (True, 5, False)]
)
def test_on_a_rank_compiles_ahead_and_announces_itself(switch, monkeypatch, compiles, sms, ready):
    """The kernels compile before the builder's barrier, for both index kinds a step can write, each without and
    with the combine's no-op rows over the engine's int32 bounds; a rank whose compile fails, or whose device
    cannot hold a step's programs at once, announces itself not ready."""
    switch("6")
    logs = _Logs()
    monkeypatch.setattr(push_first, "logger", logs)
    compiled = []

    def compile_(world, top_k, **kwargs):
        compiled.append((world, top_k, kwargs))
        if not compiles:
            raise RuntimeError("no compiler")

    monkeypatch.setattr(push_first, "key_shard_push_first_compile", compile_)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda d: SimpleNamespace(multi_processor_count=sms)
    )
    agreed = []
    state = object()
    monkeypatch.setattr(
        helix, "helix_key_shard_push_first_agreed", lambda ws: agreed.append(ws) or state
    )
    metadata, calls, ws, repurposed = _deployment(monkeypatch)
    shard = helix._helix_key_shard(metadata, _TOP_K)
    assert calls == [((repurposed, 6, _TOP_K, 131_328), {"push_first": (6, ready)})]
    assert agreed == [ws] and shard.push_first is state
    if sms < 6:
        assert not compiled
    elif compiles:
        assert compiled == [
            (8, _TOP_K, dict(failing_only=True, paged=False)),
            (8, _TOP_K, dict(failing_only=True, paged=True)),
            (8, _TOP_K, dict(failing_only=True, paged=False, bounds_dtype=torch.int32)),
            (8, _TOP_K, dict(failing_only=True, paged=True, bounds_dtype=torch.int32)),
        ]
        assert len(logs.lines) == 1 and "compiled (4 launches in" in logs.lines[0]
    else:
        assert len(compiled) == 1
        assert logs.lines[0].startswith("WARNING ") and "no compiler" in logs.lines[0]


@cpu_only
def test_the_builder_announces_ahead_of_the_groups_barrier(monkeypatch):
    """The start-up word is in this rank's buffer when the group's barrier is passed, and the allocation is the
    one of a deployment without the switch."""
    from tensorrt_llm._torch.distributed import ops as distributed_ops

    world, rank, rows_max, width = 4, 2, 6, 512
    sizes = []
    events = []
    base = torch.zeros(world, 1 << 21, dtype=torch.uint8)
    bufs = [base[r] for r in range(world)]

    def make_buffer(comm, size, mapping, multi_node):
        sizes.append(size)
        return SimpleNamespace(get_uc_buffer=lambda r, shape, dtype, offset: bufs[r])

    def barrier(comm, ok):
        events.append(key_shard_push_first_announced_raw(bufs, rank, rows_max, width))
        return True

    def key_shard_push_first_announced_raw(buffers, rank, rows_max, width):
        need = key_shard_push_first_bytes_needed(rows_max, _TOP_K, world, KEY_SHARD_LOCAL_K, width)
        return int(buffers[rank][need - 8 : need].view(torch.int64))

    monkeypatch.setattr(distributed_ops, "_get_mnnvl_workspace_comm", lambda mapping: "comm")
    monkeypatch.setattr(distributed_ops, "_make_mnnvl_mcast_buffer", make_buffer)
    monkeypatch.setattr(distributed_ops, "_mnnvl_workspace_all_succeeded", barrier)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    mapping = SimpleNamespace(tp_size=world, tp_rank=rank, is_multi_node=lambda: False)

    plain = rubin_dsa_key_shard_ws(mapping, rows_max, _TOP_K, width)
    assert events == [0] and key_shard_push_first_announced(plain)[rank] is None
    announced = rubin_dsa_key_shard_ws(mapping, rows_max, _TOP_K, width, push_first=(6, True))
    assert events[1] == (kernels._PUSH_FIRST_TAG << 32) | (6 << 1) | 1
    assert key_shard_push_first_announced(announced) == [None, None, (6, True), None]
    assert sizes[0] == sizes[1] == 1 << 21


# --- what the group agrees on ---


def _cpu_group(world=4, rows_max=6, width=512, room=True, shift=None):
    """A group's buffers on the host, zeroed as the builder leaves them, with room for the push-first part or
    sized as the base layout alone; ``shift``: a rank whose buffer lies 8 bytes off the others'."""
    sizes = (rows_max, _TOP_K, world, KEY_SHARD_LOCAL_K, width)
    need = key_shard_push_first_bytes_needed(*sizes) if room else key_shard_bytes_needed(*sizes)
    row = -(-need // 256) * 256 + 256
    base = torch.zeros(world, row, dtype=torch.uint8)
    bufs = [base[r] for r in range(world)]
    if not room:
        bufs = [b[: -(-need // 32) * 32] for b in bufs]
    if shift is not None:
        bufs[shift] = base[shift][8:]
    return bufs, sizes


def _announce(bufs, sizes, words):
    """Each rank's start-up word (``(rows, ready)`` or None: a rank without the switch) and rank 0's workspace."""
    rows_max, top_k, world, local_k, width = sizes
    for rank, word in enumerate(words):
        if word is not None:
            key_shard_push_first_announce(bufs, rank, *word, rows_max, top_k, local_k, width)
    return key_shard_workspace(bufs, 0, rows_max, top_k, width, local_k)


@cpu_only
def test_the_group_agrees_on_the_form(switch, monkeypatch):
    switch("6")
    logs = _Logs()
    monkeypatch.setattr(push_first, "logger", logs)
    bufs, sizes = _cpu_group()
    ws = _announce(bufs, sizes, [(6, True)] * 4)
    state = push_first.helix_key_shard_push_first_agreed(ws)
    assert state.rows == 6 and state.push.rows == 6 and not state.packed
    # The check words lie behind the base layout, 16-byte aligned, inside the rank's buffer.
    offset = state.push.check.data_ptr() - bufs[0].data_ptr()
    assert offset == -(-key_shard_bytes_needed(*sizes) // 16) * 16
    assert state.push.check.numel() == 2 * 6 * 4
    assert offset + 8 * state.push.check.numel() + 8 == key_shard_push_first_bytes_needed(*sizes)
    assert len(logs.lines) == 1 and "for generation-only steps of 1 to 6 rows" in logs.lines[0]
    assert f"{_ENV}=6" in logs.lines[0] and "agreed by 4 CP ranks" in logs.lines[0]


@cpu_only
def test_the_row_bound_stays_within_the_workspace(switch, monkeypatch):
    switch("64")
    monkeypatch.setattr(push_first, "logger", _Logs())
    bufs, sizes = _cpu_group(rows_max=6)
    state = push_first.helix_key_shard_push_first_agreed(_announce(bufs, sizes, [(64, True)] * 4))
    assert state.rows == 6
    # A workspace of more rows than the form serves: 64 rows of check words.
    bufs, sizes = _cpu_group(world=2, rows_max=70, width=256)
    state = push_first.helix_key_shard_push_first_agreed(_announce(bufs, sizes, [(64, True)] * 2))
    assert state.rows == 64 and state.push.check.numel() == 2 * 64 * 2


@cpu_only
@pytest.mark.parametrize(
    "words, seen",
    [
        ([(6, True), (6, True), None, (6, True)], "rank 2: unset"),
        ([(6, True), (12, True), (6, True), (6, True)], "rank 1: 12"),
        ([(6, True), None, None, (7, False)], "rank 1: unset, rank 2: unset, rank 3: 7"),
    ],
)
def test_a_rank_with_another_switch_raises_and_names_the_variable(switch, words, seen):
    """A rank that runs without the switch builds the same workspace and announces nothing: the ranks with the
    switch stop at the group's first decode step instead of taking another form than it."""
    switch("6")
    bufs, sizes = _cpu_group()
    ws = _announce(bufs, sizes, words)
    with pytest.raises(RuntimeError, match=f"{_ENV} must be the same on every rank.*{seen}"):
        push_first.helix_key_shard_push_first_agreed(ws)


@cpu_only
@pytest.mark.parametrize(
    "words, change, why",
    [
        ([(6, True), (6, False), (6, True), (6, True)], {}, "rank(s) [1] cannot run"),
        ([(6, True)] * 4, dict(shift=2), "rank(s) [0, 1, 2, 3] cannot run"),
        ([(6, True)] * 4, dict(room=False), "no room in the key-sharded workspace"),
    ],
    ids=["a rank that did not compile", "a rank whose buffer is 8 bytes off", "no room"],
)
def test_a_group_that_cannot_run_the_form_keeps_the_pack_and_the_merge(
    switch, monkeypatch, words, change, why
):
    switch("6")
    logs = _Logs()
    monkeypatch.setattr(push_first, "logger", logs)
    bufs, sizes = _cpu_group(**change)
    ws = _announce(bufs, sizes, words)
    if "shift" in change:
        # The kernel stores two keys at a time into every rank's buffer: in this process's view no rank's buffers
        # are 16 bytes apart, so every rank announced itself not ready.
        assert key_shard_push_first_announced(ws) == [(6, False)] * 4
    assert push_first.helix_key_shard_push_first_agreed(ws) is None
    assert len(logs.lines) == 1 and logs.lines[0].startswith("WARNING ") and why in logs.lines[0]
    assert "every step keeps the pack and the merge" in logs.lines[0]


@cpu_only
def test_the_helix8_workspace_has_room_for_the_form():
    """The allocation is rounded up to 2 MiB; the form needs its check words and one word behind the base layout.
    A GB300 helix8 server of 64 requests with 5 draft tokens: 384 rows of 131,328 local keys over 8 ranks."""
    sizes = (384, _TOP_K, 8, KEY_SHARD_LOCAL_K, 131_328)
    base = key_shard_bytes_needed(*sizes)
    need = key_shard_push_first_bytes_needed(*sizes)
    assert need - base <= 16 + 8 * 2 * 64 * 8 + 8
    assert need <= -(-base // (1 << 21)) * (1 << 21)


# --- which steps take the form ---


def _form(rows=6):
    """A group's agreed form over a workspace stand-in, and the group's state around it."""
    state = push_first.HelixKeyShardPushFirst(SimpleNamespace(rows=64), rows)
    return SimpleNamespace(ws=object(), synced=set(), push_first=state)


def _step_metadata(num_gen, num_contexts=0):
    """What the step rule reads of a step's metadata; ``handed`` records the no-op rows handed to its combine."""
    handed = []
    return SimpleNamespace(
        num_generations=num_gen,
        num_contexts=num_contexts,
        hand_helix_noop_rows=handed.append,
        handed=handed,
    )


def _take_step(
    monkeypatch,
    shard,
    metadata,
    rows,
    *,
    capturing=False,
    indexer=None,
    logs=None,
    bounds=None,
    noop_rows=None,
):
    """One call of the step rule over a stand-in for the launch: ``(taken, the launch's arguments or None, the
    step's local rows, row lengths, decode rows and kept counts)``. The stand-in checks that nothing was handed
    to the combine ahead of the launch."""
    launched = []

    def launch(*args, **kwargs):
        assert not metadata.handed
        launched.append((args, kwargs))

    monkeypatch.setattr(push_first, "rubin_dsa_key_shard_push_merge", launch)
    monkeypatch.setattr(push_first, "logger", logs or _Logs())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    local = torch.zeros(rows, 512, dtype=torch.int32)
    row_lens = torch.zeros(rows, dtype=torch.int32)
    out = torch.zeros(rows, _TOP_K, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    taken = push_first.helix_key_shard_push_first_step(
        shard,
        indexer or SimpleNamespace(layer_idx=0),
        metadata,
        local,
        row_lens,
        out,
        counts,
        bounds,
        noop_rows,
    )
    assert len(launched) == int(taken)
    return taken, (launched[0] if launched else None), (local, row_lens, out, counts)


@cpu_only
def test_a_step_takes_the_form_once_the_group_has_run_its_shape(monkeypatch):
    shard = _form()
    metadata = _step_metadata(num_gen=1)
    # The first eager step of a shape keeps the pack and the merge, whose host wait the caller makes.
    taken, _, _ = _take_step(monkeypatch, shard, metadata, 6)
    assert not taken and not shard.push_first.packed
    shard.synced.add((1, 6, 0))
    for capturing in (False, True):
        taken, (args, kwargs), (local, row_lens, out, counts) = _take_step(
            monkeypatch, shard, metadata, 6, capturing=capturing
        )
        assert taken
        # The pack's inputs and the merge's outputs, the counts' destination as the caller took it, no bounds
        # and no no-op rows, local indices, and the merge's failing_only.
        assert args[0] is local and args[1] is row_lens and args[2] is out and args[3] is counts
        assert args[4:] == (None, None, shard.ws, shard.push_first.push, None)
        assert kwargs == dict(failing_only=True)
        assert not metadata.handed
    # Inside an attention call that offers its pool view, the launch takes the view of the step's rows.
    view = (torch.zeros(6, dtype=torch.int32), torch.zeros(1, 4, dtype=torch.int32), 1536, 448)
    asked = []
    offer = SimpleNamespace(take=lambda metadata, rows: asked.append((metadata, rows)) or view)
    indexer = SimpleNamespace(_k31_paged_top_k=offer)
    taken, (args, kwargs), _ = _take_step(monkeypatch, shard, metadata, 6, indexer=indexer)
    assert taken and args[8] is view and asked == [(metadata, 6)]
    # A view the launch does not read: local indices, which the backend converts as before.
    indexer._k31_paged_top_k = SimpleNamespace(take=lambda metadata, rows: None)
    assert _take_step(monkeypatch, shard, metadata, 6, indexer=indexer)[1][0][8] is None


@cpu_only
@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "captured"])
def test_a_step_in_the_form_writes_the_no_op_rows_and_hands_them_to_the_combine(
    monkeypatch, capturing
):
    """Where the merge would write the combine's no-op rows, the launch takes the same bounds and destination,
    and the rows are handed to the step's combine once it is made."""
    shard = _form()
    shard.synced.add((2, 3, 0))
    metadata = _step_metadata(num_gen=2)
    # Longer than the step, as the engine's buffers are.
    bounds = torch.zeros(9, dtype=torch.int32)[:6]
    noop_rows = torch.zeros(13, dtype=torch.bool)[:6]
    taken, (args, _), _ = _take_step(
        monkeypatch, shard, metadata, 6, capturing=capturing, bounds=bounds, noop_rows=noop_rows
    )
    assert taken and args[4] is bounds and args[5] is noop_rows
    assert len(metadata.handed) == 1 and metadata.handed[0] is noop_rows


@cpu_only
@pytest.mark.parametrize(
    "bounds",
    [torch.zeros(6, dtype=torch.int64), torch.zeros(12, dtype=torch.int32)[::2]],
    ids=["int64 bounds", "bounds that are not contiguous"],
)
def test_bounds_no_launch_was_compiled_for_leave_the_no_op_rows_to_the_combine(monkeypatch, bounds):
    """No step compiles a kernel: over bounds other than the engine's the launch is the one without the no-op
    rows, nothing is handed, and the combine computes them as before."""
    shard = _form()
    shard.synced.add((6, 1, 0))
    metadata = _step_metadata(num_gen=6)
    noop_rows = torch.zeros(6, dtype=torch.bool)
    taken, (args, _), _ = _take_step(
        monkeypatch, shard, metadata, 6, bounds=bounds, noop_rows=noop_rows
    )
    assert taken and args[4:6] == (None, None) and not metadata.handed


@cpu_only
def test_a_step_that_keeps_the_pack_and_the_merge_hands_nothing_here(monkeypatch):
    """Its merge writes the rows and the caller hands them, as without the form."""
    shard = _form()
    metadata = _step_metadata(num_gen=6)
    taken, _, _ = _take_step(
        monkeypatch,
        shard,
        metadata,
        6,
        bounds=torch.zeros(6, dtype=torch.int32),
        noop_rows=torch.zeros(6, dtype=torch.bool),
    )
    assert not taken and not metadata.handed


@cpu_only
@pytest.mark.parametrize(
    "num_gen, rows, contexts, why",
    [
        (1, 7, 0, "more rows than the bound"),
        (7, 7, 0, "more rows than the bound, one per request"),
        (1, 6, 1, "a context request"),
        (2, 6, 0, "a shape the group has not run"),
    ],
)
def test_the_other_steps_keep_the_pack_and_the_merge(monkeypatch, num_gen, rows, contexts, why):
    shard = _form(rows=6)
    shard.synced.update({(1, 7, 0), (7, 1, 0), (1, 6, 1), (1, 6, 0)})
    taken, _, _ = _take_step(monkeypatch, shard, _step_metadata(num_gen, contexts), rows)
    assert not taken, why


@cpu_only
def test_a_shape_captured_before_the_group_ran_it_keeps_the_pack_and_the_merge(monkeypatch):
    """A decode graph captured with no eager step of its shape ahead replays the pack and the merge on every rank:
    the eager steps of the shape then keep them too."""
    shard = _form()
    metadata = _step_metadata(num_gen=2)
    taken, _, _ = _take_step(monkeypatch, shard, metadata, 6, capturing=True)
    assert not taken and shard.push_first.packed == {(2, 3, 0)}
    shard.synced.add((2, 3, 0))
    for capturing in (False, True):
        assert not _take_step(monkeypatch, shard, metadata, 6, capturing=capturing)[0]
    # Another shape is not affected.
    shard.synced.add((1, 6, 0))
    assert _take_step(monkeypatch, shard, _step_metadata(num_gen=1), 6)[0]


@cpu_only
def test_the_log_shows_each_kind_of_step_once(monkeypatch):
    shard = _form()
    shard.synced.update({(1, 6, 0), (1, 1, 0)})
    logs = _Logs()
    paged = SimpleNamespace(_k31_paged_top_k=SimpleNamespace(take=lambda metadata, rows: (1,)))
    steps = (
        (6, False, None, False),
        (6, False, None, False),
        (6, True, None, False),
        (1, False, None, False),
        (6, True, paged, False),
        (6, True, None, False),
        (6, True, paged, True),
        (6, True, paged, False),
        (6, True, paged, True),
        (1, False, None, False),
    )
    for rows, capturing, indexer, noop in steps:
        metadata = _step_metadata(num_gen=1)
        assert _take_step(
            monkeypatch,
            shard,
            metadata,
            rows,
            capturing=capturing,
            indexer=indexer,
            logs=logs,
            bounds=torch.zeros(rows, dtype=torch.int32) if noop else None,
            noop_rows=torch.zeros(rows, dtype=torch.bool) if noop else None,
        )[0]
    said = "Helix DSA indexer: push-first key-sharded decode Top-K on a step of"
    without = "without the combine's no-op rows"
    assert logs.lines == [
        f"{said} 6 rows (eager, local indices, {without})",
        f"{said} 6 rows (captured in a decode graph, local indices, {without})",
        f"{said} 1 rows (eager, local indices, {without})",
        f"{said} 6 rows (captured in a decode graph, paged-pool indices, {without})",
        f"{said} 6 rows (captured in a decode graph, paged-pool indices, with the combine's no-op rows)",
    ]


def _hook_launches(monkeypatch, shard, rows=6):
    """One call of ``helix._helix_key_shard_top_k`` for a plain decode step of ``rows`` requests over stand-ins for
    every launch: the names of the key-shard launches it made, in order."""
    made = []
    ws = SimpleNamespace(
        local_logits=torch.zeros(16, 8),
        local_topk=torch.zeros(16, 4, dtype=torch.int32),
        local_k=512,
        local_width=131_328,
    )
    shard.ws = ws
    shard.gvr_rows = frozenset()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(helix, "_helix_key_shard", lambda metadata, top_k: shard)
    monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", lambda *args: args[-1])
    monkeypatch.setattr(helix, "rubin_topk_decode_cute", lambda *args: made.append("local"))
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_pack", lambda *args: made.append("pack"))
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_sync", lambda ws: made.append("sync"))
    monkeypatch.setattr(
        helix, "rubin_dsa_key_shard_merge", lambda *args, **kwargs: made.append("merge")
    )
    monkeypatch.setattr(
        push_first, "rubin_dsa_key_shard_push_merge", lambda *a, **k: made.append("push_merge")
    )
    monkeypatch.setattr(push_first, "logger", _Logs())
    metadata = SimpleNamespace(
        helix_key_shard_next_n=1,
        num_generations=rows,
        num_contexts=0,
        num_seqs=rows,
        gen_indexer_kv_lens_cuda_runtime=torch.full((rows,), 100, dtype=torch.int32),
        helix_spec_row_kv_lens=lambda n: None,
        helix_sparse_row_lens_dest=lambda n: None,
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer: None),
        indexer_k_cache_block_offsets=torch.zeros(rows, 1, dtype=torch.int32),
        scheduler_metadata_buffer=None,
    )
    taken = helix._helix_key_shard_top_k(
        SimpleNamespace(layer_idx=0),
        8,
        metadata,
        torch.zeros(rows, 2, 4),
        torch.zeros(rows, 2),
        torch.zeros(rows, _TOP_K, dtype=torch.int32),
        0,
        rows,
    )
    assert taken
    return made


@cpu_only
def test_the_launches_of_a_step(monkeypatch):
    """Without the form a step launches what it launched; with it, the first eager step of a shape too, and the
    later ones one launch in place of the pack and the merge."""
    base = ["local", "pack", "sync", "merge"]
    for shard in (SimpleNamespace(synced=set()), SimpleNamespace(synced=set(), push_first=None)):
        assert _hook_launches(monkeypatch, shard) == base
        assert _hook_launches(monkeypatch, shard) == ["local", "pack", "merge"]
    shard = _form()
    assert _hook_launches(monkeypatch, shard) == base
    assert _hook_launches(monkeypatch, shard) == ["local", "push_merge"]
    assert _hook_launches(monkeypatch, shard) == ["local", "push_merge"]
    # A larger step of the same deployment keeps the pack and the merge on every step.
    assert _hook_launches(monkeypatch, shard, rows=7) == base
    assert _hook_launches(monkeypatch, shard, rows=7) == ["local", "pack", "merge"]


# --- the combine's no-op rows, through the step's own call ---

#: Three generation requests and no context request. Verify windows of two rows with per-token bounds: a row that
#: keeps keys, rows without local KV, a row with local KV whose Top-K kept nothing. Or one row per request.
_NOOP_BOUNDS = {True: [3, 0, 0, 5, 7, 2], False: [5, 0, 8]}
_NOOP_COUNTS = {True: [2, 0, 0, 0, 4, 1], False: [0, 0, 3]}
_NOOP_ROWS = {True: [False, True, True, True, False, False], False: [True, True, False]}


def _noop_step(spec: bool, next_n: int = 0, **attrs):
    """The family's metadata of a generation-only step of three requests, with what the key-sharded decode Top-K
    reads of a step, and the step's rows. ``next_n``: the rows per request (0: the bounds' own)."""
    rows = 3 * next_n or len(_NOOP_BOUNDS[spec])
    step = dict(
        num_contexts=0,
        num_generations=3,
        num_seqs=3,
        enable_helix=True,
        _helix_spec_tokens_valid=spec,
        # Longer than the step, as the engine's buffers are.
        helix_kv_bounds=torch.tensor(_NOOP_BOUNDS[True] + [9, 9], dtype=torch.int32),
        kv_lens_cuda=torch.tensor(_NOOP_BOUNDS[False] + [9], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([rows // 3] * 3, dtype=torch.int32),
        _helix_num_rows=rows,
        _helix_rows_set=False,
        helix_row_kv_lens_cuda=torch.full((rows + 2,), 9, dtype=torch.int32),
        helix_key_shard_next_n=rows // 3,
        gen_indexer_kv_lens_cuda_runtime=torch.tensor(_NOOP_BOUNDS[False], dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer: None),
        indexer_k_cache_block_offsets=torch.zeros(3, 1, dtype=torch.int32),
        scheduler_metadata_buffer=None,
    )
    return bare(K31HelixDSAMetadata, **{**step, **attrs}), rows


def _family_step(monkeypatch, md, rows: int, *, ran_before: bool = True):
    """One call of ``helix._helix_key_shard_top_k`` on the family's metadata ``md`` over stand-ins for every
    launch, in a group that agreed on the form and ran the step's shape before (or not): ``(the group's state,
    the key-shard launches made as (name, arguments))``."""
    made = []
    ws = SimpleNamespace(
        local_logits=torch.zeros(16, 8),
        local_topk=torch.zeros(16, 4, dtype=torch.int32),
        local_k=512,
        local_width=131_328,
    )
    shard = SimpleNamespace(
        ws=ws,
        synced={(3, rows // 3, 0)} if ran_before else set(),
        gvr_rows=frozenset(),
        noop_rows=torch.zeros(16, dtype=torch.bool),
        push_first=push_first.HelixKeyShardPushFirst(SimpleNamespace(rows=64), 6),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(helix, "_helix_key_shard", lambda metadata, top_k: shard)
    monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", lambda *args: args[-1])
    monkeypatch.setattr(helix, "rubin_topk_decode_cute", lambda *args: None)
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_pack", lambda *args: None)
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_sync", lambda ws: None)
    monkeypatch.setattr(
        helix, "rubin_dsa_key_shard_merge", lambda *a, **k: made.append(("merge", a[1:4]))
    )
    monkeypatch.setattr(
        push_first,
        "rubin_dsa_key_shard_push_merge",
        lambda *a, **k: made.append(("push_merge", a[3:6])),
    )
    monkeypatch.setattr(push_first, "logger", _Logs())
    taken = helix._helix_key_shard_top_k(
        SimpleNamespace(layer_idx=0),
        8,
        md,
        torch.zeros(rows, 2, 4),
        torch.zeros(rows, 2),
        torch.zeros(rows, _TOP_K, dtype=torch.int32),
        0,
        rows,
    )
    assert taken and len(made) == 1
    return shard, made[0]


@cpu_only
@pytest.mark.parametrize("ran_before", [False, True], ids=["the merge", "the push-first launch"])
@pytest.mark.parametrize("spec", [True, False], ids=["verify windows", "one row per request"])
def test_either_form_writes_the_no_op_rows_and_hands_them_to_the_combine(
    monkeypatch, spec, ran_before
):
    """A step in the push-first form gives its launch what the merge is given: the step's row lengths for the
    kept counts, the tensor the zero-KV mask compares and the workspace's rows. The step's combine takes those
    rows, and they are the rows a combine computes."""
    md, rows = _noop_step(spec)
    shard, (name, (counts, bounds, noop_rows)) = _family_step(
        monkeypatch, md, rows, ran_before=ran_before
    )
    assert name == ("push_merge" if ran_before else "merge")
    assert counts.data_ptr() == md.helix_row_kv_lens_cuda.data_ptr() and counts.shape == (rows,)
    assert bounds.data_ptr() == helix.helix_gen_zero_kv_bounds(md, rows).data_ptr()
    assert bounds.dtype == torch.int32 and bounds.tolist() == _NOOP_BOUNDS[spec]
    assert noop_rows.data_ptr() == shard.noop_rows.data_ptr() and noop_rows.shape == (rows,)
    # What the kernel stores: the kept counts, and the rows from those bounds and counts.
    counts.copy_(torch.tensor(_NOOP_COUNTS[spec], dtype=torch.int32))
    noop_rows.copy_((bounds == 0) | (counts == 0))
    taken = helix.helix_combine_noop_rows(md, rows)
    assert taken.data_ptr() == shard.noop_rows.data_ptr()
    # The mask a combine computes from the same step: the same values.
    computed = helix.helix_combine_noop_rows(md, rows)
    assert computed.data_ptr() != shard.noop_rows.data_ptr()
    assert torch.equal(taken, computed) and taken.tolist() == _NOOP_ROWS[spec]


@cpu_only
@pytest.mark.parametrize("ran_before", [False, True], ids=["the merge", "the push-first launch"])
@pytest.mark.parametrize(
    "next_n, change",
    [
        (0, dict(_helix_num_rows=0)),
        (0, dict(kv_lens_cuda=None)),
        (2, {}),
    ],
    ids=[
        "no Helix sparse rows this step",
        "no tensor of the rows' bounds",
        "verify windows without per-token bounds",
    ],
)
def test_neither_form_writes_no_op_rows_the_step_has_no_bounds_tensor_for(
    monkeypatch, next_n, change, ran_before
):
    """Where the merge writes no such rows, the push-first launch writes none: nothing is handed, and the combine
    computes its mask as before."""
    md, rows = _noop_step(False, next_n, **change)
    _, (name, (counts, bounds, noop_rows)) = _family_step(
        monkeypatch, md, rows, ran_before=ran_before
    )
    assert name == ("push_merge" if ran_before else "merge")
    assert (counts is None) == ("_helix_num_rows" in change)
    assert bounds is None and noop_rows is None
    assert md.take_helix_noop_rows(rows) is None


# --- the paged indices ---


def _backend(**change):
    """What the paged offer reads of a Helix MLA backend, over an engine prediction that fills the indexer's rows
    (``fill(offer)``) and then converts them."""
    events = []
    rows = torch.zeros(6, _TOP_K, dtype=torch.int32)

    def engine_predict(q, k, metadata, forward_args):
        events.append(("offer", backend.indexer._k31_paged_top_k is not None))
        if backend.fill is not None:
            backend.fill(backend.indexer._k31_paged_top_k)
        return backend._remap_topk_to_global(rows, metadata, True), None

    def engine_remap(topk_indices, metadata, is_generation):
        events.append(("engine remap", is_generation))
        return topk_indices + 1

    backend = SimpleNamespace(
        indexer=SimpleNamespace(
            mtp_index_share=change.get("mtp_index_share", False),
            top_k=SimpleNamespace(needs_gvr_prior=change.get("needs_gvr_prior", False)),
        ),
        sparse_params=SimpleNamespace(enable_kv_cache_offload=change.get("offload", False)),
        sparse_attn_predict=engine_predict,
        _remap_topk_to_global=engine_remap,
        get_local_layer_idx=lambda metadata: 3,
        fill=None,
    )
    return backend, events, rows


def _pool_metadata(**change):
    req_idx = torch.arange(6, dtype=change.get("req_dtype", torch.int32))
    table = torch.zeros(6, 4, dtype=change.get("table_dtype", torch.int32))
    cached = []
    return SimpleNamespace(
        shared_topk_indices=change.get("shared"),
        has_mixed_precision_high_rows=change.get("mixed", False),
        in_mtp_draft_loop=change.get("draft_loop", False),
        _ensure_pool_view_cached=lambda: cached.append(1),
        _cached_req_idx_gen=req_idx[:: change.get("req_step", 1)],
        _cached_block_table_gen=table[:, :: change.get("table_step", 1)],
        _cached_tokens_per_block=change.get("tokens_per_block", _PAGE),
        kv_cache_manager=SimpleNamespace(
            get_primary_pool_page_index_params=lambda layer: (24, layer + 100)
        ),
        cached=cached,
    )


def _generation(input_type=AttentionInputType.generation_only):
    return SimpleNamespace(attention_input_type=input_type)


@cpu_only
def test_a_fill_that_takes_the_offer_writes_the_paged_indices(monkeypatch):
    backend, events, rows = _backend()
    push_first.take_paged_top_k(backend)
    metadata = _pool_metadata()
    taken = []
    backend.fill = lambda offer: taken.append(offer.take(metadata, 6))
    out, _ = backend.sparse_attn_predict(None, None, metadata, _generation())
    # The rows as the fill wrote them: the engine's conversion did not run.
    assert out is rows and events == [("offer", True)]
    req_idx, table, page_stride, layer_base = taken[0]
    assert req_idx is metadata._cached_req_idx_gen and table is metadata._cached_block_table_gen
    # The page stride and the layer's offset in tokens, of the backend's own layer (3).
    assert (page_stride, layer_base) == (24 * _PAGE, 103 * _PAGE) and metadata.cached == [1]
    assert backend.indexer._k31_paged_top_k is None


@cpu_only
def test_a_fill_that_does_not_take_the_offer_leaves_the_engines_conversion(monkeypatch):
    backend, events, rows = _backend()
    push_first.take_paged_top_k(backend)
    out, _ = backend.sparse_attn_predict(None, None, _pool_metadata(), _generation())
    assert torch.equal(out, rows + 1) and events == [("offer", True), ("engine remap", True)]
    # The offer ends with the call, also when the prediction raises.
    backend.fill = lambda offer: (_ for _ in ()).throw(RuntimeError("stop"))
    with pytest.raises(RuntimeError, match="stop"):
        backend.sparse_attn_predict(None, None, _pool_metadata(), _generation())
    assert backend.indexer._k31_paged_top_k is None


@cpu_only
@pytest.mark.parametrize(
    "backend_change, metadata_change, input_type",
    [
        ({}, {}, AttentionInputType.context_only),
        ({}, {}, AttentionInputType.mixed),
        ({}, dict(shared=torch.zeros(1)), AttentionInputType.generation_only),
        ({}, dict(mixed=True), AttentionInputType.generation_only),
        ({}, dict(draft_loop=True), AttentionInputType.generation_only),
        (dict(offload=True), {}, AttentionInputType.generation_only),
        (dict(mtp_index_share=True), {}, AttentionInputType.generation_only),
        (dict(needs_gvr_prior=True), {}, AttentionInputType.generation_only),
    ],
    ids=[
        "context rows",
        "a mixed call",
        "a shared Top-K",
        "mixed-precision high rows",
        "the MTP draft loop",
        "KV offload",
        "an indexer that shares its rows",
        "a GVR prior",
    ],
)
def test_no_offer_where_something_else_reads_the_local_rows(
    backend_change, metadata_change, input_type
):
    backend, events, rows = _backend(**backend_change)
    push_first.take_paged_top_k(backend)
    out, _ = backend.sparse_attn_predict(
        None, None, _pool_metadata(**metadata_change), _generation(input_type)
    )
    assert torch.equal(out, rows + 1) and events == [("offer", False), ("engine remap", True)]


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(req_dtype=torch.int64),
        dict(table_dtype=torch.int64),
        dict(req_step=2),
        dict(table_step=2),
        dict(tokens_per_block=32),
    ],
    ids=[
        "int64 requests",
        "an int64 table",
        "strided requests",
        "a strided table",
        "32-token pages",
    ],
)
def test_a_pool_view_the_launch_does_not_read_is_not_taken(change):
    backend, events, rows = _backend()
    offer = push_first._PagedTopK(backend)
    assert offer.take(_pool_metadata(**change), 3) is None and not offer.taken
    assert offer.take(_pool_metadata(), 6) is not None and offer.taken
    # More rows than the view has requests for.
    assert push_first._PagedTopK(backend).take(_pool_metadata(), 7) is None


@cpu_only
def test_a_backend_without_an_indexer_is_left_as_it_is():
    backend = SimpleNamespace(indexer=None, sparse_attn_predict=len, _remap_topk_to_global=max)
    push_first.take_paged_top_k(backend)
    assert backend.sparse_attn_predict is len and backend._remap_topk_to_global is max


@cpu_only
def test_the_reference_of_the_paged_indices():
    """``_pool_indices``: the page of each kept entry in its request's table, -1 for the padding, for a page past
    the table and for a page the table does not hold; checked against the definition, entry by entry."""
    gen = torch.Generator().manual_seed(5)
    rows, pages, requests = 5, 7, 3
    table = torch.randint(0, 1000, (requests, pages), generator=gen, dtype=torch.int32)
    table[1, 3] = -1
    req_idx = torch.tensor([0, 0, 1, 2, 1], dtype=torch.int32)
    local = torch.randint(0, (pages + 2) * _PAGE, (rows, 40), generator=gen, dtype=torch.int32)
    local[:, 30:] = -1
    got = _pool_indices(local, req_idx, table, 24 * _PAGE, 5 * _PAGE)
    assert got.dtype == torch.int32
    for row in range(rows):
        for col in range(40):
            token = int(local[row, col])
            page = token // _PAGE
            want = -1
            if token >= 0 and page < pages and int(table[req_idx[row], page]) >= 0:
                want = int(table[req_idx[row], page]) * 24 * _PAGE + 5 * _PAGE + token % _PAGE
            assert int(got[row, col]) == want, (row, col)


@cpu_only
def test_padding_keys_do_not_add_up_like_unwritten_ones():
    """A rank stores two keys at a time. The checksum term of the padding key must not be one whose multiples
    vanish modulo 2**48: a row's padding keys that have not arrived read as zeros, whose terms are zero."""
    mask64, mask48 = (1 << 64) - 1, (1 << 48) - 1

    def shifted(x, n):  # arithmetic, as the kernel shifts an int64
        x &= mask64
        return ((x - (1 << 64) if x >> 63 else x) >> n) & mask64

    def mix(x):  # ``_ks_mix``
        x &= mask64
        return shifted(((x ^ shifted(x, 31)) * kernels._KS_MIX.value) & mask64, 16)

    assert mix(0) == 0 and kernels._KS_MIX.value % 2 == 1
    padding = mix(-(2**63))
    for count in range(1, KEY_SHARD_LOCAL_K + 1):
        assert (count * padding) & mask48, f"{count} padding keys add up like unwritten ones"
    # The unfolded multiple alone would fail this: two padding keys add up to 2**48.
    plain = shifted((-(2**63) * kernels._KS_MIX.value) & mask64, 16)
    assert (2 * plain) & mask48 == 0


# --- GPU: every rank of a group on one GPU, each on its own stream ---

_WORLD = 8
#: Local keys a workspace row holds: enough for a long request (``helix._KEY_SHARD_GVR_MIN_KEYS``).
_WIDTH = 24_576
_MIN_KEYS = 20_000
#: Past a row's keys: a score every kernel would select if it read there.
_PAST = 3.0e38
#: Polls of a test's push-first kernels for their peers: seconds, where a server waits minutes (the same binary).
_SPIN = 1 << 24


def _one_gpu_holds(world: int, rows: int) -> None:
    """Skip where one GPU cannot hold the programs of ``world`` ranks' steps at once (one per SM at least): a
    server's ranks each have their own."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if world * rows > sms:
        pytest.skip(f"{world} ranks x {rows} rows on one GPU of {sms} SMs")


def _group(world=_WORLD, rows_max=13, width=_WIDTH, top_k=_TOP_K, spin=_SPIN):
    """The workspaces of a CP group over plain local buffers with room for the push-first part, each rank's
    push-first part and a stream per rank."""
    need = key_shard_push_first_bytes_needed(rows_max, top_k, world, KEY_SHARD_LOCAL_K, width)
    base = torch.zeros(world, -(-need // 256) * 256, dtype=torch.uint8, device="cuda")
    bufs = [base[r] for r in range(world)]
    workspaces = [
        key_shard_workspace(bufs, r, rows_max, top_k, width, max_spin=1 << 20) for r in range(world)
    ]
    pushes = [
        key_shard_push_first(ws) if spin is None else key_shard_push_first(ws, max_spin=spin)
        for ws in workspaces
    ]
    assert all(push is not None for push in pushes)
    streams = [torch.cuda.Stream() for _ in range(world)]
    return SimpleNamespace(workspaces=workspaces, pushes=pushes, streams=streams, world=world)


def _scores(lens, gen, width=_WIDTH, *, ties=False, skew=0):
    """Every rank's scores ``[rows, width]`` for its row lengths ``lens[rank]``: distinct over the group, or small
    integers (``ties``); the first ``skew`` ranks hold the best keys of every row."""
    world, rows = len(lens), lens[0].numel()
    total = world * rows * width
    if ties:
        scores = torch.randint(-4, 5, (total,), generator=gen).float()
    else:
        scores = (torch.randperm(total, generator=gen).float() + 1) / (total + 1)
    scores = scores.view(world, rows, width).clone()
    scores[:skew] += 2.0
    columns = torch.arange(width)
    for rank in range(world):
        scores[rank][columns[None, :] >= lens[rank][:, None]] = _PAST
    return list(scores)


def _random_lens(world, rows, low, high, gen, skew=0):
    lens = [
        torch.randint(low, high + 1, (rows,), generator=gen, dtype=torch.int32)
        for _ in range(world)
    ]
    for rank in range(skew):
        lens[rank] = torch.full((rows,), high, dtype=torch.int32)
    return lens


def _radix(ws, rows, lens):
    helix.rubin_topk_decode_cute(ws.local_logits[:rows], lens, ws.local_topk[:rows], ws.local_k, 1)


def _gvr(ws, rows, lens):
    helix.indexer_topk_decode_gvr(
        ws.local_logits[:rows], lens, ws.local_topk[:rows], 1, ws.local_width
    )


#: The local Top-K kernel of each rank of a group step: the same on every rank, or one beside the other.
_GROUP_KERNELS = {
    "radix": lambda world: [_radix] * world,
    "gvr": lambda world: [_gvr] * world,
    "ranks on different kernels": lambda world: [_radix, _gvr] * (world // 2),
}


def _buffers(world, rows, top_k=_TOP_K, *, bounds_dtype=None):
    """A step's device buffers per rank: the row lengths, the rows, the counts and, with bounds, the mask."""
    return SimpleNamespace(
        lens=[torch.zeros(rows, dtype=torch.int32, device="cuda") for _ in range(world)],
        outs=[
            torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda") for _ in range(world)
        ],
        counts=[torch.full((rows,), -7, dtype=torch.int32, device="cuda") for _ in range(world)],
        bounds=None
        if bounds_dtype is None
        else [torch.zeros(rows, dtype=bounds_dtype, device="cuda") for _ in range(world)],
        masks=None
        if bounds_dtype is None
        else [torch.zeros(rows, dtype=torch.bool, device="cuda") for _ in range(world)],
    )


def _load(group, buffers, scores, cpu_lens, cpu_bounds=None):
    rows = cpu_lens[0].numel()
    for rank, ws in enumerate(group.workspaces):
        ws.local_logits[:rows, : scores[rank].shape[1]].copy_(scores[rank])
        buffers.lens[rank].copy_(cpu_lens[rank])
        buffers.outs[rank].fill_(-7)
        buffers.counts[rank].fill_(-7)
        if cpu_bounds is not None:
            buffers.bounds[rank].copy_(cpu_bounds[rank])
            buffers.masks[rank].fill_(False)
    torch.cuda.synchronize()


def _local_topk(group, buffers, rank, kernel):
    """Rank ``rank``'s local Top-K of the step, on the current stream."""
    kernel(group.workspaces[rank], buffers.lens[rank].numel(), buffers.lens[rank])


def _push_merge(group, buffers, rank, paged=None):
    """Rank ``rank``'s push-first launch of the step, on the current stream."""
    ws = group.workspaces[rank]
    rows = buffers.lens[rank].numel()
    push_merge_op(
        ws.local_topk[:rows],
        buffers.lens[rank],
        buffers.outs[rank],
        buffers.counts[rank],
        None if buffers.bounds is None else buffers.bounds[rank],
        None if buffers.masks is None else buffers.masks[rank],
        ws,
        group.pushes[rank],
        None if paged is None else paged[rank],
        failing_only=True,
    )


def _push_first_step(group, buffers, kernels_, paged=None):
    """A step of every rank in the push-first form: each rank's launches on its own stream, so the ranks' kernels
    run at once and each waits for the others' pushes.

    Every rank's local Top-K is launched ahead of the first push-first launch: a kernel the host compiles on first
    use is then not waited for inside a peer's bounded wait (a server's first eager step of a shape keeps the pack
    and the merge, whose host wait covers that)."""
    for rank, kernel in enumerate(kernels_):
        with torch.cuda.stream(group.streams[rank]):
            _local_topk(group, buffers, rank, kernel)
    for rank in range(len(kernels_)):
        with torch.cuda.stream(group.streams[rank]):
            _push_merge(group, buffers, rank, paged)
    for stream in group.streams:
        stream.synchronize()


def _base_step(group, buffers, kernels_):
    """The same step as the pack and the merge, in group order on one stream."""
    rows = buffers.lens[0].numel()
    for rank, kernel in enumerate(kernels_):
        ws = group.workspaces[rank]
        kernel(ws, rows, buffers.lens[rank])
        pack_op(ws.local_topk[:rows], buffers.lens[rank], ws)
    for rank, ws in enumerate(group.workspaces):
        merge_op(buffers.outs[rank], buffers.counts[rank], None, None, ws, failing_only=True)
    torch.cuda.synchronize()


def _equals_the_reference(
    buffers, scores, cpu_lens, why, top_k=_TOP_K, cpu_bounds=None, paged=None
):
    for rank in range(len(scores)):
        want_rows, want_counts, want_mask = push_merge_op.reference(
            scores,
            cpu_lens,
            rank,
            top_k,
            None if cpu_bounds is None else cpu_bounds[rank],
            None
            if paged is None
            else tuple(t.cpu() if torch.is_tensor(t) else t for t in paged[rank]),
        )
        assert torch.equal(buffers.outs[rank].cpu(), want_rows), f"{why}, rank {rank}: rows"
        assert torch.equal(buffers.counts[rank].cpu(), want_counts), f"{why}, rank {rank}: counts"
        if cpu_bounds is not None:
            assert torch.equal(buffers.masks[rank].cpu(), want_mask), f"{why}, rank {rank}: mask"


def _no_timeout(group, fallback=None):
    """The workspace state words: [merges, ticket, fallback rows, spin timeouts]."""
    for ws in group.workspaces:
        state = ws.state.tolist()
        assert state[3] == 0, "a launch waited out its spin bound"
        if fallback is not None:
            assert (state[2] > 0) is fallback, "the rows that take the exact re-selection"


def _pool_views(world, rows, requests, pages, gen, *, holes=True):
    """Each rank's pool view ``(req_idx, block_table, page_stride, layer_base)`` on the device: every row a
    request of the rank's table, whose pages are distinct pool pages; with ``holes`` a page the table does not
    hold."""
    views = []
    for rank in range(world):
        table = torch.randperm(4 * requests * pages, generator=gen)[: requests * pages]
        table = table.to(torch.int32).view(requests, pages).clone()
        if holes:
            table[0, pages // 2] = -1
        req_idx = (torch.arange(rows) * requests // rows).to(torch.int32)
        views.append((req_idx.cuda(), table.cuda(), 24 * _PAGE, (3 + rank) * _PAGE))
    return views


#: (rows, shortest row, longest row, equal scores, ranks holding the best keys of every row)
_STEP_CASES = {
    "distinct scores": (12, 3_000, _WIDTH, False, 0),
    "equal scores": (12, 3_000, _WIDTH, True, 0),
    "short rows and rows without a key": (6, 0, 700, False, 0),
    "equal scores on short rows": (12, 400, 1_100, True, 0),
    "one rank holds the best keys": (6, 3_000, _WIDTH, False, 1),
    "one row": (1, _MIN_KEYS, _WIDTH, False, 0),
}


@on_gpu
@pytest.mark.parametrize("case", list(_STEP_CASES), ids=list(_STEP_CASES))
def test_a_step_writes_the_references_rows_with_either_local_kernel(case):
    """The local kernels order a row differently and may keep different keys of equal boundary scores. The ranks
    use a rank's candidates as a set and the launch sorts its own, so a step writes the rows of the pack and the
    merge: with either kernel, with ranks on different kernels, as local and as paged-pool indices."""
    rows, low, high, ties, skew = _STEP_CASES[case]
    _one_gpu_holds(_WORLD, rows)
    gen = torch.Generator().manual_seed(rows + high + ties)
    cpu_lens = _random_lens(_WORLD, rows, low, high, gen, skew)
    scores = _scores(cpu_lens, gen, ties=ties, skew=skew)
    group = _group()
    buffers = _buffers(_WORLD, rows)
    # A table narrower than the widest row: its last pages are past the table.
    views = _pool_views(_WORLD, rows, max(1, rows // 2), _WIDTH // _PAGE - 3, gen)
    for name, kernels_of in _GROUP_KERNELS.items():
        for paged in (None, views):
            _load(group, buffers, scores, cpu_lens)
            _push_first_step(group, buffers, kernels_of(_WORLD), paged)
            why = f"{name}, {'paged' if paged else 'local'} indices"
            _equals_the_reference(buffers, scores, cpu_lens, why, paged=paged)
    _no_timeout(group, fallback=bool(skew) or None)


#: A row without a key, one with a single key, rows around the local Top-K's size, long rows and full ones.
_EDGE_LENS = (0, 1, 7, 511, 512, 513, 1_000, 4_000, _MIN_KEYS, _WIDTH - 1, _WIDTH, 9_999)


@on_gpu
@pytest.mark.parametrize("ties", [False, True], ids=["distinct scores", "equal scores"])
def test_rows_of_every_kind(ties):
    """Tails, short rows and rows without a key, the same lengths on every rank and then each rank its own."""
    rows = len(_EDGE_LENS)
    _one_gpu_holds(_WORLD, rows)
    gen = torch.Generator().manual_seed(21 + ties)
    group = _group()
    buffers = _buffers(_WORLD, rows)
    edge = torch.tensor(_EDGE_LENS, dtype=torch.int32)
    for why, cpu_lens in {
        "the same lengths": [edge] * _WORLD,
        "rotated lengths": [edge.roll(rank) for rank in range(_WORLD)],
        "no key at all": [torch.zeros(rows, dtype=torch.int32)] * _WORLD,
        "keys on one rank only": [edge] + [torch.zeros(rows, dtype=torch.int32)] * (_WORLD - 1),
    }.items():
        scores = _scores(cpu_lens, gen, ties=ties)
        for kernels_of in (_GROUP_KERNELS["radix"], _GROUP_KERNELS["ranks on different kernels"]):
            _load(group, buffers, scores, cpu_lens)
            _push_first_step(group, buffers, kernels_of(_WORLD))
            _equals_the_reference(buffers, scores, cpu_lens, why)
    _no_timeout(group)


@on_gpu
@pytest.mark.parametrize("rows", [1, 2, 3, 7, 16, 33, 63, 64])
def test_steps_of_1_to_64_rows(rows):
    """Two ranks, so that one GPU holds a 64-row step of the whole group; the Top-512 of the ranks' 1,024
    candidates. The workspace serves 64 rows, the most a step may have."""
    world, top_k, width = 2, 512, 2_048
    _one_gpu_holds(world, rows)
    gen = torch.Generator().manual_seed(300 + rows)
    group = _group(world=world, rows_max=70, width=width, top_k=top_k)
    assert group.pushes[0].rows == KEY_SHARD_PUSH_FIRST_MAX_ROWS
    buffers = _buffers(world, rows, top_k, bounds_dtype=torch.int32)
    views = _pool_views(world, rows, rows, width // _PAGE, gen, holes=False)
    for step, (low, high, ties) in enumerate(((300, 1_200, False), (0, width, True))):
        cpu_lens = _random_lens(world, rows, low, high, gen)
        cpu_bounds = [torch.randint(0, 3, (rows,), generator=gen, dtype=torch.int32)] * world
        scores = _scores(cpu_lens, gen, width, ties=ties)
        paged = views if step else None
        _load(group, buffers, scores, cpu_lens, cpu_bounds)
        _push_first_step(group, buffers, [_radix] * world, paged)
        _equals_the_reference(
            buffers, scores, cpu_lens, f"step {step}", top_k, cpu_bounds, paged=paged
        )
    _no_timeout(group)


def _cell_group(spec, gen):
    """``push_merge_op``'s cell as a group step: every rank's scores, row lengths and candidates, the per-token
    bounds and each rank's pool view."""
    world, rows, top_k = spec["world"], spec["rows"], spec["top_k"]
    low, high = spec["row_lens"]
    width = -(-max(high, 1) // 256) * 256
    skew = int(spec.get("skew", 0))
    cpu_lens = _random_lens(world, rows, low, high, gen, skew)
    scores = _scores(cpu_lens, gen, width, ties=bool(spec.get("ties")), skew=skew)
    cpu_bounds = None
    if spec.get("bounds"):
        cpu_bounds = [
            torch.randint(0, 3, (rows,), generator=gen, dtype=torch.int32) for _ in range(world)
        ]
    views = None
    if spec.get("paged"):
        views = _pool_views(world, rows, max(1, rows // 3), width // _PAGE, gen)
    return SimpleNamespace(
        world=world,
        rows=rows,
        top_k=top_k,
        width=width,
        cpu_lens=cpu_lens,
        scores=scores,
        cpu_bounds=cpu_bounds,
        views=views,
        skew=skew,
    )


def _host_candidates(scores, lens, k, gen):
    """A row's exact local Top-``k`` columns, in a random order, -1 padded: the launch takes them in any order."""
    rows = scores.shape[0]
    out = torch.full((rows, k), -1, dtype=torch.int32)
    for row in range(rows):
        n = int(lens[row])
        order = torch.sort(-scores[row, :n].double(), stable=True).indices[:k]
        out[row, : order.numel()] = order[torch.randperm(order.numel(), generator=gen)].int()
    return out


@on_gpu
@pytest.mark.parametrize("cell", push_merge_op.CELLS, ids=lambda c: c.why[:48])
def test_certified_cells(cell, certifying):  # noqa: F811
    spec = cell.spec
    _one_gpu_holds(spec["world"], spec["rows"])
    certifying(push_merge_op)
    gen = torch.Generator().manual_seed(spec["rows"] + spec["world"])
    step = _cell_group(spec, gen)
    group = _group(step.world, step.rows, step.width, step.top_k)
    buffers = _buffers(
        step.world, step.rows, step.top_k, bounds_dtype=torch.int32 if step.cpu_bounds else None
    )
    for repeat in range(2):
        _load(group, buffers, step.scores, step.cpu_lens, step.cpu_bounds)
        candidates = [
            _host_candidates(step.scores[rank], step.cpu_lens[rank], KEY_SHARD_LOCAL_K, gen)
            for rank in range(step.world)
        ]
        for rank, ws in enumerate(group.workspaces):
            ws.local_topk[: step.rows].copy_(candidates[rank])
        torch.cuda.synchronize()
        for rank, ws in enumerate(group.workspaces):
            with torch.cuda.stream(group.streams[rank]):
                push_merge_op(
                    ws.local_topk[: step.rows],
                    buffers.lens[rank],
                    buffers.outs[rank],
                    buffers.counts[rank],
                    None if step.cpu_bounds is None else buffers.bounds[rank],
                    None if step.cpu_bounds is None else buffers.masks[rank],
                    ws,
                    group.pushes[rank],
                    None if step.views is None else step.views[rank],
                    failing_only=spec.get("failing_only", False),
                )
        for stream in group.streams:
            stream.synchronize()
        _equals_the_reference(
            buffers,
            step.scores,
            step.cpu_lens,
            f"step {repeat}",
            step.top_k,
            step.cpu_bounds,
            paged=step.views,
        )
        # A new step's scores through the same workspace.
        step.scores = [s.flip(0) for s in step.scores]
        step.cpu_lens = [n.flip(0) for n in step.cpu_lens]
    _no_timeout(group, fallback=bool(step.skew) or None)


@on_gpu
@pytest.mark.parametrize("bounds_dtype", [torch.int32, torch.int64])
def test_the_mask_is_the_merges(bounds_dtype):
    """With per-token bounds the launch writes the Helix combine mask ``(bounds == 0) | (count == 0)``, as the
    merge does: rows this rank holds nothing of, rows it keeps nothing of, and rows it attends."""
    rows = 12
    _one_gpu_holds(_WORLD, rows)
    gen = torch.Generator().manual_seed(40)
    group = _group()
    buffers = _buffers(_WORLD, rows, bounds_dtype=bounds_dtype)
    cpu_lens = _random_lens(_WORLD, rows, 0, 900, gen)
    # Ranks 0 and 1 hold the best keys of every row: the other ranks keep nothing of the long rows.
    cpu_lens[0] = torch.full((rows,), 4_000, dtype=torch.int32)
    cpu_lens[1] = torch.full((rows,), 4_000, dtype=torch.int32)
    scores = _scores(cpu_lens, gen, skew=2)
    cpu_bounds = [
        torch.randint(0, 3, (rows,), generator=gen).to(bounds_dtype) for _ in range(_WORLD)
    ]
    _load(group, buffers, scores, cpu_lens, cpu_bounds)
    _push_first_step(group, buffers, [_radix] * _WORLD)
    _equals_the_reference(buffers, scores, cpu_lens, "mask", cpu_bounds=cpu_bounds)
    masks = torch.stack([m.cpu() for m in buffers.masks])
    counts = torch.stack([c.cpu() for c in buffers.counts])
    assert bool((counts[2:] == 0).any()) and bool(masks.any()) and not bool(masks.all())
    _no_timeout(group, fallback=True)


@on_gpu
def test_the_paged_rows_are_the_engines_conversion_of_the_merged_rows():
    """The rows a step writes as paged-pool indices are, bit for bit, what the engine's conversion
    (``convert_req_index_to_global``) gives for the rows the pack and the merge write."""
    rows = 12
    _one_gpu_holds(_WORLD, rows)
    gen = torch.Generator().manual_seed(50)
    group = _group()
    buffers = _buffers(_WORLD, rows)
    for why, (low, high, ties, skew) in {
        "long rows": (3_000, _WIDTH, False, 0),
        "short rows, equal scores": (0, 900, True, 0),
        "the exact re-selection": (3_000, _WIDTH, False, 1),
    }.items():
        cpu_lens = _random_lens(_WORLD, rows, low, high, gen, skew)
        scores = _scores(cpu_lens, gen, ties=ties, skew=skew)
        views = _pool_views(_WORLD, rows, 4, _WIDTH // _PAGE - 5, gen)
        _load(group, buffers, scores, cpu_lens)
        _base_step(group, buffers, [_radix] * _WORLD)
        want = []
        for rank, (req_idx, table, page_stride, layer_base) in enumerate(views):
            converted = convert_req_index_to_global(
                req_idx, table, buffers.outs[rank], _PAGE, _TOP_K, page_stride, layer_base // _PAGE
            )
            want.append((converted.cpu(), buffers.counts[rank].cpu()))
        _load(group, buffers, scores, cpu_lens)
        _push_first_step(group, buffers, [_radix] * _WORLD, views)
        for rank, (want_rows, want_counts) in enumerate(want):
            assert torch.equal(buffers.outs[rank].cpu(), want_rows), f"{why}, rank {rank}: rows"
            assert torch.equal(buffers.counts[rank].cpu(), want_counts), f"{why}, rank {rank}"
    _no_timeout(group)


@on_gpu
def test_steps_of_the_two_forms_alternate_over_one_workspace():
    """A deployment's steps take either form over one workspace and one epoch: the first eager step of a shape,
    a larger step and a step with a context request keep the pack and the merge between push-first steps."""
    rows = 6
    _one_gpu_holds(_WORLD, rows)
    gen = torch.Generator().manual_seed(60)
    group = _group()
    buffers = _buffers(_WORLD, rows)
    forms = "base push push base push base base push push push base push"
    for step, form in enumerate(forms.split()):
        cpu_lens = _random_lens(_WORLD, rows, 0 if step % 3 else 2_000, _WIDTH, gen)
        scores = _scores(cpu_lens, gen, ties=bool(step % 2))
        _load(group, buffers, scores, cpu_lens)
        if form == "base":
            _base_step(group, buffers, [_radix] * _WORLD)
        else:
            _push_first_step(group, buffers, [_radix] * _WORLD)
        _equals_the_reference(buffers, scores, cpu_lens, f"step {step} ({form})")
        assert [ws.state.tolist()[0] for ws in group.workspaces] == [step + 1] * _WORLD
    _no_timeout(group)


def _binaries(kernel) -> int:
    """How many binaries ``kernel`` has compiled for the current device."""
    caches = getattr(kernel, "device_caches", None)
    if caches is not None:
        return sum(len(per_device[0]) for per_device in caches.values())
    return sum(len(per_device) for per_device in kernel.cache.values())


@on_gpu
def test_the_kernels_compiled_ahead_are_the_ones_a_step_launches():
    """``key_shard_push_first_compile`` compiles a step's kernel from a stand-in workspace of one row on the host,
    launching nothing; the steps of a group then launch those binaries, whatever their rows, sizes and addresses:
    none compiles. A group and a Top-K no other test of this file compiles for, so the binaries are new here."""
    world, top_k, rows = 4, 1024, 6
    _one_gpu_holds(world, rows)
    kernel = kernels._ks_push_merge_kernel
    before = _binaries(kernel)
    for launch in push_first._LAUNCHES:
        key_shard_push_first_compile(world, top_k, failing_only=True, **launch)
    compiled = _binaries(kernel)
    assert compiled == before + len(push_first._LAUNCHES) == before + 4
    # The spin bound of a server, as the stand-in's.
    group = _group(world=world, top_k=top_k, spin=None)
    assert group.pushes[0].max_spin == kernels._PUSH_FIRST_MAX_SPIN
    gen = torch.Generator().manual_seed(70)
    views = _pool_views(world, rows, 3, _WIDTH // _PAGE, gen)
    # Without and with the combine's no-op rows over the engine's int32 bounds, as local and as paged-pool indices.
    for bounds_dtype in (None, torch.int32):
        for paged in (None, views):
            for step_rows in (rows, 1):
                buffers = _buffers(world, step_rows, top_k, bounds_dtype=bounds_dtype)
                cpu_lens = _random_lens(world, step_rows, 0, _WIDTH, gen)
                scores = _scores(cpu_lens, gen)
                cpu_bounds = None
                if bounds_dtype is not None:
                    cpu_bounds = [
                        torch.randint(0, 3, (step_rows,), generator=gen).to(bounds_dtype)
                        for _ in range(world)
                    ]
                _load(group, buffers, scores, cpu_lens, cpu_bounds)
                step_views = paged and [(v[0][:step_rows], *v[1:]) for v in paged]
                _push_first_step(group, buffers, [_radix] * world, step_views)
                _equals_the_reference(
                    buffers, scores, cpu_lens, "eager", top_k, cpu_bounds, step_views
                )
                assert _binaries(kernel) == compiled, "a step compiled a kernel"
    _no_timeout(group)


@on_gpu
@pytest.mark.parametrize("rows", [6, 12])
def test_a_captured_step_replays_on_new_scores_and_lengths(rows):
    """A decode graph freezes each rank's launches (the GVR local Top-K, then the push-first launch with the
    rank's pool view): replayed on every rank at once, it serves whatever the step holds."""
    _one_gpu_holds(_WORLD, rows)
    group = _group()
    buffers = _buffers(_WORLD, rows)
    gen = torch.Generator().manual_seed(100 + rows)
    views = _pool_views(_WORLD, rows, 2, _WIDTH // _PAGE, gen)

    def new_step(low, high, ties=False):
        cpu_lens = _random_lens(_WORLD, rows, low, high, gen)
        scores = _scores(cpu_lens, gen, ties=ties)
        _load(group, buffers, scores, cpu_lens)
        return scores, cpu_lens

    # Eager steps first, as the engine's warm-up runs one ahead of every capture: the first of a shape as the
    # pack and the merge.
    step = new_step(_MIN_KEYS, _WIDTH)
    _base_step(group, buffers, [_gvr] * _WORLD)
    _equals_the_reference(buffers, *step, "eager, the pack and the merge")
    step = new_step(_MIN_KEYS, _WIDTH)
    _push_first_step(group, buffers, [_gvr] * _WORLD, views)
    _equals_the_reference(buffers, *step, "eager", paged=views)
    compiled = _binaries(kernels._ks_push_merge_kernel)
    graphs = []
    for rank in range(_WORLD):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=group.streams[rank]):
            _local_topk(group, buffers, rank, _gvr)
            _push_merge(group, buffers, rank, views)
        graphs.append(graph)
    replays = {
        "the captured step": None,
        "other long requests": (_MIN_KEYS, _WIDTH, False),
        "shorter requests": (0, 3_000, False),
        "equal scores": (400, _WIDTH, True),
        "no key at all": (0, 0, False),
    }
    for why, change in replays.items():
        if change is not None:
            step = new_step(*change)
        else:
            _load(group, buffers, *step)
        # A graph replays on the current stream: each rank's on its own, so the ranks' programs run at once.
        for rank, graph in enumerate(graphs):
            with torch.cuda.stream(group.streams[rank]):
                graph.replay()
        torch.cuda.synchronize()
        _equals_the_reference(buffers, *step, why, paged=views)
    assert _binaries(kernels._ks_push_merge_kernel) == compiled
    _no_timeout(group)


@on_gpu
def test_a_row_whose_padding_keys_have_not_arrived_is_not_taken():
    """A rank's stores into a peer's buffer arrive in no order the peer can rely on. Here the last rank's check
    word, row header and candidates of a short row are in every rank's buffer while the row's padding keys are
    not (the cells read zero, as on a slot's first use): the other ranks' launches must keep waiting, and finish
    with the reference's rows once the padding keys are there."""
    world, rows, rows_max, width = 4, 2, 2, 2_048
    last = world - 1
    gen = torch.Generator().manual_seed(80)
    # The last rank holds few keys of each row: most of its 512 candidates are padding.
    cpu_lens = _random_lens(world, rows, 700, width, gen)
    cpu_lens[last] = torch.tensor([100, 6], dtype=torch.int32)
    scores = _scores(cpu_lens, gen, width)
    # A complete step of the same inputs, for what the last rank pushes.
    done = _group(world, rows_max, width)
    done_buffers = _buffers(world, rows)
    _load(done, done_buffers, scores, cpu_lens)
    _push_first_step(done, done_buffers, [_radix] * world)
    _equals_the_reference(done_buffers, scores, cpu_lens, "the complete step")

    # A longer wait than the other tests': the ranks spin while the host writes their buffers.
    group = _group(world, rows_max, width, spin=1 << 28)
    buffers = _buffers(world, rows)
    _load(group, buffers, scores, cpu_lens)
    local_k = KEY_SHARD_LOCAL_K
    n_recv = 2 * rows_max * world * local_k
    slot = 1  # the first step of a workspace is epoch 1

    def cells(ws, push):
        """A rank's buffer as (recv, boundary, sent and counts, check words), each indexed [slot, row, pusher]."""
        return (
            ws.keys[:n_recv].view(2, rows_max, world, local_k),
            ws.keys[n_recv:].view(2, rows_max, world),
            ws.i32.view(3, 2, rows_max, world),
            push.check.view(2, push.rows, world),
        )

    # What the last rank pushed into each of the other ranks' buffers, and the same without the padding keys of
    # its candidates. Made ready ahead of the ranks' launches: while their kernels wait, the host only copies
    # between existing tensors and reads the state words, on a stream of its own, and nothing it runs is the
    # process's first operation of its kind (on one GPU such a first launch was seen not to return before the
    # waiting kernels ended).
    arrived = []
    for rank in range(last):
        src_recv, src_boundary, src_i32, src_check = cells(done.workspaces[rank], done.pushes[rank])
        pushed = src_recv[slot, :rows, last].clone()
        valid = pushed > torch.iinfo(torch.int64).min
        assert int(valid.sum()) == 106
        assert bool(
            (cells(group.workspaces[rank], group.pushes[rank])[0][slot, :rows, last] == 0).all()
        )
        arrived.append(
            SimpleNamespace(
                partial=torch.where(valid, pushed, 0),
                pushed=pushed,
                boundary=src_boundary[slot, :rows, last].clone(),
                i32=src_i32[:2, slot, :rows, last].clone(),
                check=src_check[slot, :rows, last].clone(),
            )
        )

    def arrive(target, rank, keys):
        """The last rank's push into ``rank``'s buffer of ``target``: ``keys``, the row's header, the check word
        last."""
        recv, boundary, i32, check = cells(target.workspaces[rank], target.pushes[rank])
        recv[slot, :rows, last] = keys
        boundary[slot, :rows, last] = arrived[rank].boundary
        i32[:2, slot, :rows, last] = arrived[rank].i32
        check[slot, :rows, last] = arrived[rank].check

    host = torch.cuda.Stream()
    with torch.cuda.stream(host):
        # Once into the finished group's buffer (the values it holds), so that each kind of write and read below
        # has run before.
        arrive(done, 0, arrived[0].pushed)
        done.workspaces[0].state.tolist()
        host.synchronize()
    torch.cuda.synchronize()

    for rank in range(last):
        with torch.cuda.stream(group.streams[rank]):
            _local_topk(group, buffers, rank, _radix)
            _push_merge(group, buffers, rank)
    with torch.cuda.stream(host):
        # The last rank's push, as far as it "arrived": everything but the padding keys.
        for rank in range(last):
            arrive(group, rank, arrived[rank].partial)
        host.synchronize()
        time.sleep(0.5)
        waiting = [group.workspaces[rank].state.tolist() for rank in range(last)]
        # The padding keys arrive.
        for rank in range(last):
            recv = cells(group.workspaces[rank], group.pushes[rank])[0]
            recv[slot, :rows, last] = arrived[rank].pushed
        host.synchronize()
    assert all(state[0] == 0 and state[1] == 0 for state in waiting), (
        f"a rank took a row whose padding keys had not arrived: {waiting}"
    )
    for rank in range(last):
        group.streams[rank].synchronize()
    for rank in range(last):
        want_rows, want_counts, _ = merge_op.reference(scores, cpu_lens, rank, _TOP_K, None)
        assert torch.equal(buffers.outs[rank].cpu(), want_rows), f"rank {rank}: rows"
        assert torch.equal(buffers.counts[rank].cpu(), want_counts), f"rank {rank}: counts"
        state = group.workspaces[rank].state.tolist()
        assert state[0] == 1 and state[3] == 0


# --- GPU: the combine's no-op rows, written by the step's one launch ---

#: Generation rows of a step through the hook: the largest step a workspace compiles the GVR for.
_HOOK_ROWS = 12
#: Rows per request of such a step: verify windows with per-token bounds, or a plain decode step.
_HOOK_STEPS = {"verify windows": 3, "one row per request": 1}
#: What a step must leave in the row lengths it does not write.
_UNWRITTEN = 9


def _hook_lens(gen, shift: int = 0):
    """Every rank's row lengths of a step that holds each kind of row of the Helix combine. Rank 0, whose keys score
    best (``skew=1``), holds a whole Top-K of some rows, of which the other ranks then keep nothing whatever they
    hold; one key less; a few keys; or none (rows 5, 6 and 10). Every other rank holds no key of three rows.
    ``shift`` moves every rank's rows by as many."""
    rank0 = [_WIDTH, _MIN_KEYS, _TOP_K, 3_000, 100, 0, 0, 1, _TOP_K - 1, _WIDTH, 0, 500]
    lens = [torch.tensor(rank0, dtype=torch.int32)]
    rows = torch.arange(_HOOK_ROWS)
    for rank in range(1, _WORLD):
        row_lens = torch.randint(3_000, _WIDTH + 1, (_HOOK_ROWS,), generator=gen, dtype=torch.int32)
        row_lens[(rows + rank) % 4 == 0] = 0
        lens.append(row_lens)
    return [row_lens.roll(shift) for row_lens in lens]


class _HookGroup:
    """The ranks of a CP 8 group that agreed on the push-first form, on one GPU: each through
    ``helix._helix_key_shard_top_k`` on the family's metadata of its generation-only step and on its own stream, so
    that the ranks' launches run at once. The logits are the scores loaded into the rank's workspace. The first
    step of the shape keeps the pack and the merge (every rank's merge launches once every rank has pushed, as the
    ranks of a group run); the later ones take the form, with the rank's pool view where ``paged``."""

    def __init__(self, monkeypatch, next_n: int, paged: bool):
        rows, requests = _HOOK_ROWS, _HOOK_ROWS // next_n
        _one_gpu_holds(_WORLD, rows)
        monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
        monkeypatch.setattr(push_first, "logger", _Logs())
        self.next_n = next_n
        self.spec = next_n > 1
        self.group = _group()
        # What a server compiles where the workspace is built: no step then compiles a kernel.
        assert push_first._compiled(_WORLD, _TOP_K)
        self.binaries = _binaries(kernels._ks_push_merge_kernel)
        self.shards = [
            helix._HelixKeyShard(ws, push_first.HelixKeyShardPushFirst(push, 64))
            for ws, push in zip(self.group.workspaces, self.group.pushes)
        ]
        assert all(rows in shard.gvr_rows for shard in self.shards)
        self.kernels = [_radix] * _WORLD
        self.made = []
        self.merges = []

        def filled(dtype, fill, *shape):
            return [torch.full(shape, fill, dtype=dtype, device="cuda") for _ in range(_WORLD)]

        # The step's buffers, longer than the step as the engine's are: the per-token bounds, the requests' index
        # keys and local KV lengths, the token-sparse row lengths and the Top-K rows.
        self.kv_bounds = filled(torch.int32, 0, rows + 2)
        self.gen_lens = filled(torch.int32, 0, requests)
        self.kv_lens = filled(torch.int32, 0, requests + 1)
        self.row_lens = filled(torch.int32, _UNWRITTEN, rows + 2)
        self.topk = filled(torch.int32, -7, rows + 2, _TOP_K)
        # Each rank's no-op rows as its combine took them from the step's launch, and as a combine computes them.
        self.merged = filled(torch.bool, True, rows)
        self.computed = filled(torch.bool, True, rows)
        # The local Top-K's row lengths: the per-token bounds of verify windows, else the requests' index keys.
        self.lens = [bounds[:rows] for bounds in self.kv_bounds] if self.spec else self.gen_lens
        seq_lens = torch.tensor([next_n] * requests, dtype=torch.int32, device="cuda")
        self.metadata = [
            bare(
                K31HelixDSAMetadata,
                mapping=SimpleNamespace(cp_rank=rank),
                enable_helix=True,
                num_contexts=0,
                num_generations=requests,
                num_seqs=requests,
                helix_key_shard_next_n=next_n,
                _helix_spec_tokens_valid=self.spec,
                helix_kv_bounds=self.kv_bounds[rank],
                kv_lens_cuda=self.kv_lens[rank],
                seq_lens_cuda=seq_lens,
                gen_indexer_kv_lens_cuda_runtime=self.gen_lens[rank],
                _helix_num_rows=rows,
                _helix_rows_set=False,
                helix_row_kv_lens_cuda=self.row_lens[rank],
                kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer: None),
                indexer_k_cache_block_offsets=torch.zeros(requests, 1, dtype=torch.int32),
                scheduler_metadata_buffer=None,
            )
            for rank in range(_WORLD)
        ]
        # Each rank's pool view, which its attention call offers the fill: a table narrower than the widest row.
        self.views = None
        offer = None
        if paged:
            self.views = _pool_views(
                _WORLD, rows, requests, _WIDTH // _PAGE - 3, torch.Generator().manual_seed(7)
            )
            offer = SimpleNamespace(
                take=lambda metadata, rows: self.views[metadata.mapping.cp_rank]
            )
        self.indexer = SimpleNamespace(layer_idx=0, _k31_paged_top_k=offer)
        self.q = torch.zeros(rows, 2, 4)
        self.weights = torch.zeros(rows, 2)

        def named(name, launch):
            def run(*args, **kwargs):
                self.made.append(name)
                return launch(*args, **kwargs)

            return run

        # After the workspaces are built: the launches that compile the GVR's shapes do not count.
        for name, attr in (
            ("gvr", "indexer_topk_decode_gvr"),
            ("radix", "rubin_topk_decode_cute"),
            ("pack", "rubin_dsa_key_shard_pack"),
        ):
            monkeypatch.setattr(helix, attr, named(name, getattr(helix, attr)))
        monkeypatch.setattr(
            push_first,
            "rubin_dsa_key_shard_push_merge",
            named("push_merge", push_first.rubin_dsa_key_shard_push_merge),
        )
        monkeypatch.setattr(
            helix, "_helix_key_shard", lambda metadata, top_k: self.shards[metadata.mapping.cp_rank]
        )
        monkeypatch.setattr(
            helix,
            "_helix_local_topk_long",
            lambda metadata: self.kernels[metadata.mapping.cp_rank] is _gvr,
        )
        # The scores are in the workspace already, and the ranks of one process cannot wait for each other's push.
        monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", lambda *args: None)
        monkeypatch.setattr(helix, "rubin_dsa_key_shard_sync", lambda ws: None)
        monkeypatch.setattr(
            helix,
            "rubin_dsa_key_shard_merge",
            lambda *args, **kwargs: self.merges.append((args, kwargs)),
        )

    def load(self, gen, shift: int = 0):
        """A new step of every rank: the scores, the local Top-K's row lengths and the bounds the combine compares.
        Those are the same per-token bounds on verify windows. On one row per request they are the requests' local
        KV lengths, here unlike the index keys' on two rows, so that either half of a no-op row shows alone: a
        request without local KV whose row keeps keys, and one with local KV whose row has no index key."""
        cpu_lens = _hook_lens(gen, shift)
        scores = _scores(cpu_lens, gen, skew=1)
        cpu_bounds = cpu_lens
        if not self.spec:
            cpu_bounds = [row_lens.clone() for row_lens in cpu_lens]
            for bounds in cpu_bounds:
                bounds[(5 + shift) % _HOOK_ROWS] = 0
                bounds[(6 + shift) % _HOOK_ROWS] = 7
        for rank, ws in enumerate(self.group.workspaces):
            ws.local_logits[:_HOOK_ROWS, :_WIDTH].copy_(scores[rank])
            self.lens[rank].copy_(cpu_lens[rank])
            if not self.spec:
                self.kv_lens[rank][:_HOOK_ROWS].copy_(cpu_bounds[rank])
        torch.cuda.synchronize()
        return scores, cpu_lens, cpu_bounds

    def reset(self) -> None:
        """Overwrite whatever a step writes: a step that left any of it unwritten shows."""
        for out, row_lens, shard, merged, computed in zip(
            self.topk, self.row_lens, self.shards, self.merged, self.computed
        ):
            out.fill_(-7)
            row_lens.fill_(_UNWRITTEN)
            for noop_rows in (shard.noop_rows, merged, computed):
                noop_rows.fill_(True)
        self.made.clear()
        torch.cuda.synchronize()

    def call(self, rank: int) -> None:
        """Rank ``rank``'s call of the step, on the current stream."""
        assert helix._helix_key_shard_top_k(
            self.indexer,
            8,
            self.metadata[rank],
            self.q,
            self.weights,
            self.topk[rank],
            0,
            _HOOK_ROWS,
        )

    def combine(self, rank: int) -> None:
        """Rank ``rank``'s no-op rows as its combine takes them from the step (the workspace's rows, with no
        launch), and as a second combine computes them from the step's bounds and kept counts. Both are copied
        out, on the current stream."""
        metadata, shard, rows = self.metadata[rank], self.shards[rank], _HOOK_ROWS
        taken = helix.helix_combine_noop_rows(metadata, rows)
        assert taken.data_ptr() == shard.noop_rows.data_ptr() and taken.shape == (rows,)
        assert taken.dtype == torch.bool and taken.is_contiguous()
        self.merged[rank].copy_(taken)
        again = helix.helix_combine_noop_rows(metadata, rows)
        assert again.data_ptr() != shard.noop_rows.data_ptr() and again.shape == (rows,)
        self.computed[rank].copy_(again)

    def step(self, kernels_) -> None:
        """An eager step of the group with each rank's local Top-K on ``kernels_``: every rank's call on its own
        stream, the merges of a step that kept the pack and the merge, then each rank's combine."""
        self.kernels = kernels_
        for rank in range(_WORLD):
            with torch.cuda.stream(self.group.streams[rank]):
                self.call(rank)
        for stream in self.group.streams:
            stream.synchronize()
        for args, kwargs in self.merges:
            assert kwargs == dict(failing_only=True)
            merge_op(*args, **kwargs)
        self.merges.clear()
        torch.cuda.synchronize()
        for rank in range(_WORLD):
            self.combine(rank)

    def capture(self, kernels_) -> list:
        """Each rank's step and combine captured in a CUDA graph of its own, on the rank's stream."""
        self.kernels = kernels_
        graphs = []
        for rank in range(_WORLD):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.group.streams[rank]):
                self.call(rank)
                self.combine(rank)
            graphs.append(graph)
        assert not self.merges
        return graphs

    def replay(self, graphs) -> None:
        """A graph replays on the current stream: each rank's on its own, so the ranks' programs run at once."""
        for rank, graph in enumerate(graphs):
            with torch.cuda.stream(self.group.streams[rank]):
                graph.replay()
        torch.cuda.synchronize()

    def check(
        self, scores, cpu_lens, cpu_bounds, why: str, *, push_first_form: bool = True
    ) -> None:
        """Every rank's rows, kept counts and no-op rows equal the reference's (the rows as paged-pool indices
        where the step took the rank's pool view), and the step's no-op rows the combine's own; the step holds
        every kind of row."""
        torch.cuda.synchronize()
        rows, kinds = _HOOK_ROWS, set()
        views = self.views if push_first_form else None
        for rank in range(_WORLD):
            view = views and tuple(t.cpu() if torch.is_tensor(t) else t for t in views[rank])
            want_rows, want_counts, want_noop = push_merge_op.reference(
                scores, cpu_lens, rank, _TOP_K, cpu_bounds[rank], view
            )
            out, row_lens = self.topk[rank].cpu(), self.row_lens[rank].cpu()
            assert torch.equal(out[:rows], want_rows), f"{why}, rank {rank}: rows"
            assert torch.equal(row_lens[:rows], want_counts), f"{why}, rank {rank}: counts"
            assert bool((out[rows:] == -7).all()) and bool((row_lens[rows:] == _UNWRITTEN).all()), (
                f"{why}, rank {rank}: wrote outside the generation rows"
            )
            merged, computed = self.merged[rank].cpu(), self.computed[rank].cpu()
            assert torch.equal(merged, computed), (
                f"{why}, rank {rank}: the step's no-op rows are not the combine's"
            )
            assert torch.equal(merged, want_noop), f"{why}, rank {rank}: no-op rows"
            kinds |= set(zip((cpu_bounds[rank] == 0).tolist(), (want_counts == 0).tolist()))
        # (no local KV within the bound, nothing kept): rows that keep keys, rows of local KV whose Top-K kept
        # nothing, rows of neither; and where the bounds are not the index keys' lengths, rows without local KV
        # that keep keys.
        want_kinds = {(False, False), (False, True), (True, True)}
        if not self.spec:
            want_kinds.add((True, False))
        assert kinds == want_kinds, f"{why}: the step's kinds of rows"
        _no_timeout(self.group)

    def launched(self, kernels_, form: str) -> bool:
        """Whether the last step made each rank's local Top-K on ``kernels_`` and its ``form`` launch, and no
        other."""
        gvr = sum(kernel is _gvr for kernel in kernels_)
        want = ["gvr"] * gvr + ["radix"] * (_WORLD - gvr) + [form] * _WORLD
        return sorted(self.made) == sorted(want)


@on_gpu
@pytest.mark.parametrize("paged", [False, True], ids=["local indices", "paged-pool indices"])
@pytest.mark.parametrize("step", list(_HOOK_STEPS), ids=list(_HOOK_STEPS))
def test_a_step_in_the_form_writes_the_no_op_rows_the_combine_computes(monkeypatch, step, paged):
    """Through the step's own call, the one launch of a step in the push-first form writes the Helix combine's
    no-op rows beside the kept counts, as the merge of the shape's first step does, and the call's combine takes
    them: bit for bit the merge reference's mask and the rows a combine computes from the same step's bounds and
    counts, with either local Top-K kernel and with ranks on different kernels, as local and as paged-pool
    indices. One step holds rows without local KV, rows whose Top-K kept nothing of the rank's KV, rows of both
    and rows that keep keys. Every launch is one compiled ahead."""
    group = _HookGroup(monkeypatch, _HOOK_STEPS[step], paged)
    state = group.load(torch.Generator().manual_seed(140 + group.next_n))
    first = _GROUP_KERNELS["radix"](_WORLD)
    group.reset()
    group.step(first)
    group.check(*state, "the shape's first step", push_first_form=False)
    assert group.launched(first, "pack")
    for name, kernels_of in _GROUP_KERNELS.items():
        group.reset()
        group.step(kernels_of(_WORLD))
        group.check(*state, name)
        assert group.launched(kernels_of(_WORLD), "push_merge"), name
    assert _binaries(kernels._ks_push_merge_kernel) == group.binaries, "a step compiled a kernel"


@on_gpu
@pytest.mark.parametrize("step", list(_HOOK_STEPS), ids=list(_HOOK_STEPS))
def test_a_captured_step_in_the_form_replays_the_no_op_rows(monkeypatch, step):
    """A decode graph holds the step's one launch ahead of whatever reads its no-op rows, at the workspace's
    address: every replay writes the rows of the step it then holds, which are the rows a combine computes from
    it."""
    group = _HookGroup(monkeypatch, _HOOK_STEPS[step], paged=True)
    gen = torch.Generator().manual_seed(150 + group.next_n)
    kernels_ = _GROUP_KERNELS["ranks on different kernels"](_WORLD)
    # Eager steps first, as the engine's warm-up runs them ahead of every capture: the first of the shape as the
    # pack and the merge.
    state = group.load(gen)
    for form in ("pack", "push_merge"):
        group.reset()
        group.step(kernels_)
        group.check(*state, f"eager, {form}", push_first_form=form == "push_merge")
        assert group.launched(kernels_, form), form
    graphs = group.capture(kernels_)
    for shift in (0, 1, 6):
        if shift:
            state = group.load(gen, shift)
        group.reset()
        group.replay(graphs)
        group.check(*state, f"replay, rows moved by {shift}")
    assert _binaries(kernels._ks_push_merge_kernel) == group.binaries, "a step compiled a kernel"

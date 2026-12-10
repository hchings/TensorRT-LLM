# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The local Top-K kernel of the general targets' key-sharded decode Top-K under Helix (``ops/attention/helix.py``):
the radix kernel, or where the deployment opts in, on a small step with a long request, the deterministic GVR
(``indexer_topk_decode_gvr``).

CPU: the environment switch, off by default; which steps are long; the decode graph variant that keys the graphs of
small steps by the kernel, where it is declared, what the metadata of a graph stores of it, and the value the graph
runner gives a step on one server and on a disaggregated decode server; which kernel a step launches, and on which
arguments.

GPU (sm_103): which step sizes a workspace runs the GVR for and which it compiled, and that no step compiles it
afterwards, eager or captured; both kernels select the reference's keys of the same workspace rows (the same scores
where a row's boundary scores are equal), tails and short rows included; pushed and merged over a group's ranks on
one GPU, the rows and counts equal the merge reference bit for bit with either kernel and with ranks on different
kernels; a step captured in a CUDA graph (GVR, push, merge) replays on new scores and lengths.

The four-rank run of the whole step is ``test_modeling_v2_helix_key_shard.py``.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

from tensorrt_llm._torch.attention.backends.interface import GraphVariant
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import gvr_topk_decode_host
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_key_shard import (
    KEY_SHARD_LOCAL_K,
    key_shard_bytes_needed,
    key_shard_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import (
    HELIX_LOCAL_TOPK_GRAPH_VARIANT,
    K31HelixDSABackend,
    K31HelixDSAMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_merge as merge_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_pack as pack_op,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

cpu_only = pytest.mark.cpu_only
#: The device the family takes the deterministic GVR Top-K on (``gvr_topk_device``).
on_gpu = on_sm(103, cutedsl=True)

#: The rule's two bounds: the largest step, in generation rows, and the fewest keys of a request on a CP rank.
_GVR_ROWS = 12
_MIN_KEYS = 20_000


class _Logs:
    """Stands in for the Helix module's logger."""

    def __init__(self):
        self.lines = []

    def info(self, line):
        self.lines.append(line)

    def warning(self, line):
        self.lines.append("WARNING " + line)


# --- which step is long ---


def _step(cached, *, num_contexts=0, pinned=None):
    """What the length decision reads of a step's metadata: the requests' cached tokens on this CP rank (context
    requests first) and the kernel its decode graph was captured with (None: no graph)."""
    return SimpleNamespace(
        decode_graph_variant=lambda name: pinned if name == HELIX_LOCAL_TOPK_GRAPH_VARIANT else -1,
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=list(cached)),
        num_contexts=num_contexts,
        num_seqs=len(cached),
    )


@cpu_only
@pytest.mark.parametrize(
    "step, capturing, long",
    [
        # An eager step, by its longest generation request.
        (_step([_MIN_KEYS - 1]), False, False),
        (_step([_MIN_KEYS]), False, True),
        (_step([5, _MIN_KEYS, 7]), False, True),
        (_step([900_000, 100], num_contexts=1), False, False),  # a context request does not count
        (_step([900_000], num_contexts=1), False, False),  # no generation request at all
        # A graph's step is what the graph was captured as, at its capture and at every replay.
        (_step([100], pinned=1), True, True),
        (_step([100], pinned=1), False, True),
        (_step([900_000], pinned=0), True, False),
        (_step([900_000], pinned=0), False, False),
        # A capture keyed by no value replays at every length: it must not freeze the kernel of long requests.
        (_step([900_000]), True, False),
    ],
)
def test_which_step_is_long(monkeypatch, step, capturing, long):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    assert helix._helix_local_topk_long(step) is long


# --- the decode graph variant ---


def _mapping(cp_size=8, cp_rank=3, pp_rank=0, helix_cp=True):
    return SimpleNamespace(
        cp_size=cp_size, cp_rank=cp_rank, pp_rank=pp_rank, has_cp_helix=lambda: helix_cp
    )


def _manager(max_blocks_per_seq=2_052):
    """What the variant reads of the KV cache manager: a sequence's pages on a rank (2,052: 131,328 keys)."""
    return SimpleNamespace(max_blocks_per_seq=max_blocks_per_seq)


def _variant(monkeypatch, *, switch=True, device=True, mapping=None, manager=None, **kwargs):
    """The variant a CP rank declares (rank 3 of 8 unless ``mapping`` says otherwise) with the switch on or off,
    on a device the GVR is taken on or not."""
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: switch)
    monkeypatch.setattr(helix, "_key_shard_gvr_device", lambda: device)
    return helix._helix_local_topk_graph_variant(
        kv_cache_manager=_manager() if manager is None else manager,
        mapping=_mapping() if mapping is None else mapping,
        **kwargs,
    )


def _shards(**gvr_shapes_by_rank):
    """Key-sharded workspaces of CP 8 groups as ``helix._KEY_SHARDS`` holds them, by ``rank<cp rank>``: the step
    sizes the group runs the GVR for, of which this process compiled none."""
    return {
        (8, int(name[4:]), 0, 384, 2048, 131_328): SimpleNamespace(
            gvr_shapes=frozenset(rows), gvr_rows=frozenset()
        )
        for name, rows in gvr_shapes_by_rank.items()
    }


@cpu_only
@pytest.mark.parametrize(
    "value, enabled", [(None, False), ("0", False), ("true", False), ("1", True), (" 1 ", True)]
)
def test_the_environment_switch_is_off_by_default(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(helix._ENV_KEY_SHARD_GVR, raising=False)
    else:
        monkeypatch.setenv(helix._ENV_KEY_SHARD_GVR, value)
    monkeypatch.setattr(helix, "_key_shard_gvr_device", lambda: True)
    helix._helix_key_shard_gvr_enabled.cache_clear()
    try:
        assert helix._helix_key_shard_gvr_enabled() is enabled
        # Off, the decode graphs are keyed as before: the backend declares no variant.
        declared = helix._helix_local_topk_graph_variant(
            kv_cache_manager=_manager(), mapping=_mapping()
        )
        assert (declared is not None) is enabled
    finally:
        helix._helix_key_shard_gvr_enabled.cache_clear()


@cpu_only
def test_the_graph_variant_keys_the_small_steps_by_their_kernel(monkeypatch):
    monkeypatch.setattr(
        helix, "_KEY_SHARDS", _shards(rank3=range(1, _GVR_ROWS + 1), rank5=range(1, 100))
    )
    variant = _variant(monkeypatch)
    assert variant.name == HELIX_LOCAL_TOPK_GRAPH_VARIANT

    # Both kernels where the group's workspace runs the GVR for the shape's rows (requests x (1 + drafts)),
    # whatever this rank compiled: every rank of the group then captures the same graphs.
    for batch, draft in ((1, 0), (1, 5), (2, 5), (12, 0), (3, 3), (1, 11)):
        assert variant.values(batch, draft) == (0, 1), (batch, draft)
    for batch, draft in ((3, 5), (13, 0), (4, 5), (64, 5), (2, 6)):
        assert variant.values(batch, draft) == (0,), (batch, draft)

    # A step is long when this rank holds 20,000 keys of its longest request, whose whole length the runner
    # gives: 312 rounds of the group's 8 pages, the pages of the 3 ranks ahead of this one, and 32 tokens.
    long_from = 312 * 8 * 64 + 3 * 64 + 32
    assert variant.of_step(1, 5, [long_from - 1]) == 0
    assert variant.of_step(1, 5, [long_from]) == 1
    assert variant.of_step(2, 5, [100, 400_000]) == 1
    assert (
        variant.of_step(2, 5, [100, _MIN_KEYS]) == 0
    )  # 20,000 tokens of a sequence: 2,500 keys of a rank
    assert variant.of_step(2, 5, []) == 0

    # Either kernel serves a step of any length.
    assert variant.replayable(1, (0, 1)) == 1
    assert variant.replayable(0, (0, 1)) == 0
    assert variant.replayable(1, (0,)) == 0
    assert variant.replayable(0, (1,)) == 1
    assert variant.replayable(1, ()) == 1

    # The GVR is captured at the longest warm-up length only: the graphs of the shorter one serve short requests.
    assert variant.capture_passes([131_072, 2_042], (0, 1)) == [
        (131_072, 0),
        (131_072, 1),
        (2_042, 0),
    ]
    assert variant.capture_passes([131_072, 2_042], (0,)) == [(131_072, 0), (2_042, 0)]
    assert variant.capture_passes([131_072], (0, 1)) == [(131_072, 0), (131_072, 1)]
    assert _variant(monkeypatch, allow_capture_passes=False).capture_passes is None

    # A CP 4 group counts its own share of a sequence, and reads its own workspace: this process holds none.
    cp4 = _variant(monkeypatch, mapping=_mapping(cp_size=4))
    long_from = 312 * 4 * 64 + 3 * 64 + 32
    assert cp4.of_step(1, 5, [long_from - 1]) == 0 and cp4.of_step(1, 5, [long_from]) == 1
    assert cp4.values(1, 5) == (0,)


@cpu_only
def test_a_workspace_built_after_the_variant_is_declared_counts(monkeypatch):
    monkeypatch.setattr(helix, "_KEY_SHARDS", {})
    variant = _variant(monkeypatch)
    assert variant.values(1, 5) == (0,)
    helix._KEY_SHARDS.update(_shards(rank3=range(1, _GVR_ROWS + 1)))
    assert variant.values(1, 5) == (0, 1)


@cpu_only
def test_no_graph_variant_where_no_step_can_take_the_gvr(monkeypatch):
    assert _variant(monkeypatch) is not None
    assert _variant(monkeypatch, switch=False) is None
    assert _variant(monkeypatch, device=False) is None
    assert _variant(monkeypatch, mapping=_mapping(helix_cp=False)) is None
    # A KV cache whose sequences hold fewer than 20,000 keys on a rank: 312 pages are 19,968 keys.
    assert _variant(monkeypatch, manager=_manager(312)) is None
    assert _variant(monkeypatch, manager=_manager(313)) is not None
    asked = dict(kv_cache_manager=_manager(), mapping=_mapping())
    for missing in ("kv_cache_manager", "mapping"):
        assert helix._helix_local_topk_graph_variant(**dict(asked, **{missing: None})) is None
    # Keyword arguments only, as the family's ``resolve_key_shard_graph_variant``.
    with pytest.raises(TypeError):
        helix._helix_local_topk_graph_variant(_manager(), _mapping())


@cpu_only
def test_the_device_asked_is_the_processes_current_one(monkeypatch):
    monkeypatch.setattr(helix, "gvr_topk_device", lambda index: index == 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not helix._key_shard_gvr_device()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert helix._key_shard_gvr_device()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert not helix._key_shard_gvr_device()


@cpu_only
def test_the_backend_declares_the_variant_after_the_engines(monkeypatch):
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
    monkeypatch.setattr(helix, "_key_shard_gvr_device", lambda: True)
    engines = GraphVariant(
        name="engine", values=lambda b, d: (0,), of_step=lambda b, d, kv: 0, replayable=max
    )
    asked = dict(kv_cache_manager=_manager(), model=object(), sm_count_fn=lambda: 152)
    for declared in ([], [engines]):
        monkeypatch.setattr(
            DSATrtllmAttention,
            "decode_graph_variants",
            classmethod(lambda cls, **kwargs: list(declared)),
        )
        variants = K31HelixDSABackend.decode_graph_variants(mapping=_mapping(), **asked)
        assert [v.name for v in variants] == [v.name for v in declared] + [
            HELIX_LOCAL_TOPK_GRAPH_VARIANT
        ]
        # Only the first variant of a capture may tie its values to the warm-up lengths.
        assert (variants[-1].capture_passes is None) is bool(declared)
        # Without Helix CP, and with the switch off, the engine's variants alone.
        assert (
            K31HelixDSABackend.decode_graph_variants(mapping=_mapping(helix_cp=False), **asked)
            == declared
        )
        monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: False)
        assert K31HelixDSABackend.decode_graph_variants(mapping=_mapping(), **asked) == declared
        monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)


@cpu_only
def test_a_graphs_metadata_stores_the_kernel_it_was_captured_with():
    md = object.__new__(K31HelixDSAMetadata)
    md.fp4_mla_state = None
    # No constructor ran: the class-level default serves a metadata of no graph.
    assert md.decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT) is None
    for value in (0, 1, None):
        md.set_decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT, value)
        assert md.decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT) == value
    with pytest.raises(ValueError, match="expects 0, 1, or None"):
        md.set_decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT, 2)
    md.set_decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT, 1)
    assert (
        object.__new__(K31HelixDSAMetadata).decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT)
        is None
    ), "the kernel of one graph's metadata reached another metadata"
    # Every other variant is the engine's: this metadata serves none.
    assert md.decode_graph_variant("another") is None
    with pytest.raises(ValueError, match="serves no decode graph variant"):
        md.set_decode_graph_variant("another", 1)


# --- the value the graph runner gives a step ---


def _request(prompt: int, generated: int, *, held=None, drafts: int = 5):
    """What the graph runner reads of a generation request ``generated`` tokens after a ``prompt``-token prompt, of
    which the request's token list holds ``held`` tokens: the whole prompt on one server, this rank's slice of it
    on a disaggregated decode server (``merge_helix_requests``)."""
    held = prompt if held is None else held
    return SimpleNamespace(
        py_request_id=prompt,
        py_draft_tokens=[1] * drafts,
        py_batch_idx=None,
        is_dummy=False,
        py_prompt_len=held,
        total_input_len_cp=prompt,
        max_beam_num_tokens=held + generated,
    )


def _runner_value(variant, *requests) -> int:
    """``variant``'s value of a step of ``requests``, as the decode graph runner keys the step."""
    runner = object.__new__(CUDAGraphRunner)
    runner.spec_config = SimpleNamespace(
        max_draft_len=5, spec_dec_mode=SimpleNamespace(use_one_engine=lambda: False)
    )
    runner.set_graph_variants((variant,))
    batch = SimpleNamespace(generation_requests=list(requests), batch_size=len(requests))
    (value,) = runner._graph_variants_for_batch(batch)
    return value


@cpu_only
def test_the_runner_keys_a_step_by_the_keys_this_rank_holds(monkeypatch):
    """On one server a request's token list holds the whole prompt, on a disaggregated decode server this rank's
    slice of it: either way the step is long by the keys the rank holds of the whole sequence."""
    monkeypatch.setattr(helix, "_KEY_SHARDS", _shards(rank3=range(1, _GVR_ROWS + 1)))
    variant = _variant(monkeypatch)  # rank 3 of 8
    # One server: 18,752 keys of 150,105 tokens, 20,032 of 160,105.
    assert _runner_value(variant, _request(150_000, 100)) == 0
    assert _runner_value(variant, _request(160_000, 100)) == 1
    assert _runner_value(variant, _request(100, 50), _request(360_000, 0)) == 1
    # A disaggregated decode server, whose rank received an eighth of each prompt: the same steps.
    assert _runner_value(variant, _request(150_000, 100, held=18_750)) == 0
    assert _runner_value(variant, _request(160_000, 100, held=20_000)) == 1
    assert (
        _runner_value(variant, _request(100, 50, held=13), _request(360_000, 0, held=45_000)) == 1
    )
    # A long generation over a short prompt: the request's own lengths add up to 20,000 tokens, of which the rank
    # holds its 2,000 of the prompt and an eighth of the 18,000 generated ones, about 4,250 keys.
    short_prompt = _request(16_000, 18_000, held=2_000)
    assert short_prompt.max_beam_num_tokens == _MIN_KEYS
    assert _runner_value(variant, short_prompt) == 0
    assert _runner_value(variant, short_prompt, _request(360_000, 0, held=45_000)) == 1


# --- which kernel a step launches ---


def _launches(monkeypatch, rows: int, *, gvr_rows, long: bool):
    """One call of the key-sharded decode Top-K of a ``rows``-row plain decode step over stand-ins for its launches:
    the arguments of the local Top-K launches by kernel, how often the length decision was asked, the workspace
    and the step's row lengths. ``gvr_rows``: the step sizes this rank compiled the GVR for."""
    calls = {"gvr": [], "radix": [], "asked": 0}
    ws = SimpleNamespace(
        local_logits=torch.zeros(16, 8),
        local_topk=torch.zeros(16, 4, dtype=torch.int32),
        local_k=512,
        local_width=131_328,
    )
    shard = SimpleNamespace(ws=ws, synced={(rows, 1, 0)}, gvr_rows=frozenset(gvr_rows))

    def is_long(metadata):
        calls["asked"] += 1
        return long

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(helix, "_helix_key_shard", lambda metadata, top_k: shard)
    monkeypatch.setattr(helix, "_helix_local_topk_long", is_long)
    monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", lambda *args: args[-1])
    monkeypatch.setattr(helix, "indexer_topk_decode_gvr", lambda *args: calls["gvr"].append(args))
    monkeypatch.setattr(helix, "rubin_topk_decode_cute", lambda *args: calls["radix"].append(args))
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_pack", lambda *args: None)
    monkeypatch.setattr(helix, "rubin_dsa_key_shard_merge", lambda *args, **kwargs: None)
    lens = torch.full((rows,), _MIN_KEYS, dtype=torch.int32)
    metadata = SimpleNamespace(
        helix_key_shard_next_n=1,
        num_generations=rows,
        num_contexts=0,
        num_seqs=rows,
        gen_indexer_kv_lens_cuda_runtime=lens,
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
        torch.zeros(rows, 2048, dtype=torch.int32),
        0,
        rows,
    )
    assert taken
    return calls, ws, lens


def _same_rows(view: torch.Tensor, buffer: torch.Tensor, rows: int) -> bool:
    return view.data_ptr() == buffer.data_ptr() and view.shape == (rows, buffer.shape[1])


@cpu_only
@pytest.mark.parametrize(
    "rows, gvr_rows, long, kernel, asked",
    [
        # A small step with a long request launches the GVR.
        (1, range(1, _GVR_ROWS + 1), True, "gvr", 1),
        (_GVR_ROWS, range(1, _GVR_ROWS + 1), True, "gvr", 1),
        # Every other step launches the radix kernel, as before.
        (_GVR_ROWS, range(1, _GVR_ROWS + 1), False, "radix", 1),  # short requests only
        (_GVR_ROWS + 1, range(1, _GVR_ROWS + 1), True, "radix", 0),  # a larger step
        (6, (), True, "radix", 0),  # switched off, or a workspace the GVR does not serve
        # A size this rank did not compile, also inside a graph the group captured for the GVR.
        (6, range(1, 6), True, "radix", 0),
    ],
)
def test_the_kernel_a_step_launches(monkeypatch, rows, gvr_rows, long, kernel, asked):
    calls, ws, lens = _launches(monkeypatch, rows, gvr_rows=gvr_rows, long=long)
    other = "radix" if kernel == "gvr" else "gvr"
    assert not calls[other] and len(calls[kernel]) == 1
    logits, row_lens, local, *shape = calls[kernel][0]
    assert _same_rows(logits, ws.local_logits, rows) and _same_rows(local, ws.local_topk, rows)
    # One row per length; the GVR over the workspace's row width, the launch shape the workspace compiled.
    assert row_lens is lens
    assert shape == ([1, ws.local_width] if kernel == "gvr" else [ws.local_k, 1])
    # The step's size decides first: only a step this rank compiled the GVR for asks for its length.
    assert calls["asked"] == asked


@cpu_only
def test_off_a_gpu_a_workspace_compiles_nothing(monkeypatch):
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
    compiled = []
    monkeypatch.setattr(helix, "indexer_topk_decode_gvr", lambda *args: compiled.append(args))
    ws = SimpleNamespace(
        local_logits=torch.zeros(16, 8),
        local_topk=torch.zeros(16, 4, dtype=torch.int32),
        local_k=512,
        local_width=131_328,
        rows_max=16,
    )
    shard = helix._HelixKeyShard(ws)
    assert shard.gvr_shapes == frozenset() and shard.gvr_rows == frozenset() and not compiled


# --- GPU: every rank of a group on one GPU ---

_WORLD = 8
_TOP_K = 2048
#: Local keys a workspace row holds: enough for a long request (``_MIN_KEYS``).
_WIDTH = 24_576
#: Past a row's keys: a score every kernel would select if it read there.
_PAST = 3.0e38


def _workspaces(rows_max: int = _GVR_ROWS + 1, width: int = _WIDTH):
    """The workspaces of a CP 8 group over plain local buffers, as ``key_shard_workspace`` lays them out."""
    need = key_shard_bytes_needed(rows_max, _TOP_K, _WORLD, KEY_SHARD_LOCAL_K, width)
    base = torch.zeros(_WORLD, -(-need // 256) * 256, dtype=torch.uint8, device="cuda")
    bufs = [base[r] for r in range(_WORLD)]
    return [
        key_shard_workspace(bufs, r, rows_max, _TOP_K, width, max_spin=1 << 20)
        for r in range(_WORLD)
    ]


def _group_scores(lens, gen, *, ties: bool = False, skew: int = 0):
    """Every rank's scores ``[rows, _WIDTH]`` for its row lengths ``lens[rank]``: distinct over the group, or small
    integers (``ties``); the first ``skew`` ranks hold the best keys of every row."""
    rows = lens[0].numel()
    total = _WORLD * rows * _WIDTH
    if ties:
        scores = torch.randint(-4, 5, (total,), generator=gen).float()
    else:
        scores = (torch.randperm(total, generator=gen).float() + 1) / (total + 1)
    scores = scores.view(_WORLD, rows, _WIDTH).clone()
    scores[:skew] += 2.0
    columns = torch.arange(_WIDTH)
    for rank in range(_WORLD):
        scores[rank][columns[None, :] >= lens[rank][:, None]] = _PAST
    return list(scores)


def _radix(ws, rows: int, lens: torch.Tensor) -> None:
    helix.rubin_topk_decode_cute(ws.local_logits[:rows], lens, ws.local_topk[:rows], ws.local_k, 1)


def _gvr(ws, rows: int, lens: torch.Tensor) -> None:
    helix.indexer_topk_decode_gvr(
        ws.local_logits[:rows], lens, ws.local_topk[:rows], 1, ws.local_width
    )


#: The two local Top-K launches of ``helix._helix_key_shard_top_k``.
_KERNELS = {"radix": _radix, "gvr": _gvr}
#: The kernel of each rank of a group step: the same on every rank, or as on ranks within a page of the rule's
#: bound, or with a rank that did not compile the GVR, one beside the other.
_GROUP_KERNELS = {
    "radix": [_radix] * _WORLD,
    "gvr": [_gvr] * _WORLD,
    "ranks on different kernels": [_radix, _gvr] * (_WORLD // 2),
}


def _group_step(workspaces, lens, outs, kernels) -> None:
    """A step of every rank, in group order: local Top-K on the rank's kernel, push; then every rank's merge, as
    the step makes it."""
    rows = lens[0].numel()
    for ws, row_lens, kernel in zip(workspaces, lens, kernels):
        kernel(ws, rows, row_lens)
        pack_op(ws.local_topk[:rows], row_lens, ws)
    for ws, (out, counts) in zip(workspaces, outs):
        merge_op(out, counts, None, None, ws, failing_only=True)


def _load(workspaces, lens, scores, cpu_lens) -> None:
    rows = cpu_lens[0].numel()
    for ws, row_lens, rank_scores, rank_lens in zip(workspaces, lens, scores, cpu_lens):
        ws.local_logits[:rows].copy_(rank_scores)
        row_lens.copy_(rank_lens)


def _merged_equals_the_reference(outs, scores, cpu_lens, why: str) -> None:
    torch.cuda.synchronize()
    for rank, (out, counts) in enumerate(outs):
        want_rows, want_counts, _ = merge_op.reference(scores, cpu_lens, rank, _TOP_K, None)
        assert torch.equal(out.cpu(), want_rows), f"{why}, rank {rank}: rows"
        assert torch.equal(counts.cpu(), want_counts), f"{why}, rank {rank}: counts"


def _step_buffers(rows: int):
    lens = [torch.zeros(rows, dtype=torch.int32, device="cuda") for _ in range(_WORLD)]
    outs = [
        (
            torch.full((rows, _TOP_K), -7, dtype=torch.int32, device="cuda"),
            torch.full((rows,), -7, dtype=torch.int32, device="cuda"),
        )
        for _ in range(_WORLD)
    ]
    return lens, outs


def _random_lens(rows: int, low: int, high: int, gen, skew: int = 0):
    lens = [
        torch.randint(low, high + 1, (rows,), generator=gen, dtype=torch.int32)
        for _ in range(_WORLD)
    ]
    for rank in range(skew):
        lens[rank] = torch.full((rows,), high, dtype=torch.int32)
    return lens


@on_gpu
@pytest.mark.parametrize("rows_max, sizes", [(_GVR_ROWS + 1, _GVR_ROWS), (5, 5), (1, 1)])
def test_a_workspace_compiles_the_gvr_for_its_small_steps(monkeypatch, rows_max, sizes):
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
    compiled = []
    monkeypatch.setattr(helix, "indexer_topk_decode_gvr", lambda *args: compiled.append(args))
    ws = _workspaces(rows_max)[0]
    shard = helix._HelixKeyShard(ws)
    assert shard.gvr_shapes == shard.gvr_rows == frozenset(range(1, sizes + 1))
    assert len(compiled) == sizes
    for rows, (logits, row_lens, local, next_n, max_seq_len) in enumerate(compiled, start=1):
        # A step's own launch: its rows of the workspace, one length per row, the workspace's row width.
        assert _same_rows(logits, ws.local_logits, rows) and _same_rows(local, ws.local_topk, rows)
        assert row_lens.shape == (rows,) and row_lens.dtype == torch.int32
        assert (next_n, max_seq_len) == (1, ws.local_width)
        # Rows of that length select every key, whatever the workspace holds.
        assert bool((row_lens == ws.local_k).all())
    assert len(logs.lines) == 1 and f"for steps of 1 to {sizes} rows" in logs.lines[0]
    assert f"({sizes} launch shapes compiled in" in logs.lines[0]


@on_gpu
@pytest.mark.parametrize(
    "change",
    [dict(switch=False), dict(width=_MIN_KEYS - 32), dict(device=False)],
    ids=["switched off", "rows too short for a long request", "a device the GVR is not taken on"],
)
def test_a_workspace_the_gvr_does_not_serve_compiles_nothing(monkeypatch, change):
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: change.get("switch", True))
    monkeypatch.setattr(helix, "gvr_topk_device", lambda index: change.get("device", True))
    compiled = []
    monkeypatch.setattr(helix, "indexer_topk_decode_gvr", lambda *args: compiled.append(args))
    ws = _workspaces(width=change.get("width", _WIDTH))[0]
    shard = helix._HelixKeyShard(ws)
    assert shard.gvr_shapes == frozenset() and shard.gvr_rows == frozenset()
    assert not compiled and not logs.lines


@on_gpu
@pytest.mark.parametrize("fails_at", ["the launch", "the synchronize after it"])
def test_a_size_that_fails_only_logs_and_keeps_the_sizes_before_it(monkeypatch, fails_at):
    """The rank keeps the radix kernel from the failed size on, and the step sizes of the group as they are: it
    captures the graphs the other ranks capture."""
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
    ws = _workspaces()[0]
    launched = []
    synchronize = torch.cuda.synchronize

    def launch(logits, *args):
        launched.append(logits.shape[0])
        if fails_at == "the launch" and launched[-1] == 4:
            raise RuntimeError("no compiler")

    def synchronize_after(device=None):
        if fails_at != "the launch" and launched and launched[-1] == 4:
            raise RuntimeError("no compiler")
        return synchronize(device)

    monkeypatch.setattr(helix, "indexer_topk_decode_gvr", launch)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize_after)
    shard = helix._HelixKeyShard(ws)
    assert shard.gvr_rows == frozenset({1, 2, 3}) and launched == [1, 2, 3, 4]
    assert shard.gvr_shapes == frozenset(range(1, _GVR_ROWS + 1))
    assert len(logs.lines) == 2
    assert logs.lines[0].startswith("WARNING ") and "no compiler" in logs.lines[0]
    assert "did not compile for steps of 4 rows" in logs.lines[0]
    assert "for steps of 1 to 3 rows" in logs.lines[1]


@on_gpu
def test_after_the_workspace_is_built_no_step_compiles_the_gvr(monkeypatch):
    """Building the group's workspace compiles the GVR for every step size it serves; a step of any of them then
    finds its launcher, eager or inside a CUDA graph capture, which cannot compile one."""
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    monkeypatch.setattr(helix, "_helix_key_shard_gvr_enabled", lambda: True)
    workspaces = _workspaces()
    shard = helix._HelixKeyShard(workspaces[0])
    assert shard.gvr_rows == frozenset(range(1, _GVR_ROWS + 1))
    assert f"for steps of 1 to {_GVR_ROWS} rows" in logs.lines[0]
    launchers = set(gvr_topk_decode_host._VARLEN_CACHE)

    # Another rank's workspace lays its rows out the same way.
    ws = workspaces[1]
    assert helix._HelixKeyShard(ws).gvr_rows == shard.gvr_rows
    gen = torch.Generator().manual_seed(7)
    for rows in sorted(shard.gvr_rows):
        lens = torch.randint(0, _WIDTH + 1, (rows,), generator=gen, dtype=torch.int32).cuda()
        ws.local_logits[:rows].copy_(torch.rand(rows, _WIDTH, generator=gen))
        _gvr(ws, rows, lens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _gvr(ws, rows, lens)
        graph.replay()
        torch.cuda.synchronize()
        assert set(gvr_topk_decode_host._VARLEN_CACHE) == launchers, (
            f"a step of {rows} rows compiled a launcher"
        )


#: A row without a key, one with a single key, rows around the local Top-K's size, long rows and full ones.
_EDGE_LENS = (0, 1, 7, 511, 512, 513, 1_000, 4_000, _MIN_KEYS, _WIDTH - 1, _WIDTH, 9_999)
#: A plain decode step of one request.
_ONE_LONG_ROW = (_WIDTH - 5,)


@on_gpu
@pytest.mark.parametrize(
    "ties", [False, True], ids=["distinct scores", "equal scores at the boundary"]
)
@pytest.mark.parametrize(
    "row_lens", [_EDGE_LENS, _ONE_LONG_ROW], ids=["rows of every kind", "one long row"]
)
def test_both_kernels_select_the_reference_keys(row_lens, ties):
    """On the same workspace rows each kernel writes the keys of a stable descending sort's first 512 (keys of the
    same scores where the boundary scores are equal), every key of a shorter row, and -1 after them."""
    ws = _workspaces()[0]
    rows, k = len(row_lens), ws.local_k
    cpu_lens = torch.tensor(row_lens, dtype=torch.int32)
    gen = torch.Generator().manual_seed(11 + ties)
    scores = _group_scores([cpu_lens] * _WORLD, gen, ties=ties)[0]
    ws.local_logits[:rows].copy_(scores)
    lens = cpu_lens.cuda()
    for name, kernel in _KERNELS.items():
        ws.local_topk[:rows].fill_(-7)
        kernel(ws, rows, lens)
        torch.cuda.synchronize()
        got = ws.local_topk[:rows].cpu()
        for row, n in enumerate(row_lens):
            kept = min(n, k)
            keys, tail = got[row, :kept].long(), got[row, kept:]
            assert bool((tail == -1).all()), f"{name}, {n} keys: the tail"
            assert bool(((keys >= 0) & (keys < n)).all()), f"{name}, {n} keys: a key out of the row"
            assert keys.unique().numel() == kept, f"{name}, {n} keys: a key twice"
            want = torch.sort(-scores[row, :n].double(), stable=True).indices[:k]
            if ties:
                same = torch.equal(scores[row, keys].sort().values, scores[row, want].sort().values)
            else:
                same = torch.equal(keys.sort().values, want.sort().values)
            assert same, f"{name}, {n} keys: not the reference's selection"


#: (rows, shortest row, longest row, equal scores, ranks holding the best keys of every row)
_MERGE_CASES = {
    "distinct scores": (_GVR_ROWS, 3_000, _WIDTH, False, 0),
    "equal scores": (_GVR_ROWS, 3_000, _WIDTH, True, 0),
    "short rows": (6, 0, 700, False, 0),
    "equal scores on short rows": (_GVR_ROWS, 400, 1_100, True, 0),
    "one rank holds the best keys": (6, 3_000, _WIDTH, False, 1),
}


@on_gpu
@pytest.mark.parametrize("case", list(_MERGE_CASES), ids=list(_MERGE_CASES))
def test_the_merged_rows_are_the_references_with_either_kernel(case):
    """The two kernels order a row differently and may keep different keys of equal boundary scores; the push sorts
    a row's candidates and the merge certifies a row by their scores, so the step writes the same rows, also when
    the ranks of one step launch different kernels."""
    rows, low, high, ties, skew = _MERGE_CASES[case]
    gen = torch.Generator().manual_seed(rows + high + ties)
    cpu_lens = _random_lens(rows, low, high, gen, skew)
    scores = _group_scores(cpu_lens, gen, ties=ties, skew=skew)
    workspaces = _workspaces()
    lens, outs = _step_buffers(rows)
    _load(workspaces, lens, scores, cpu_lens)
    for name, kernels in _GROUP_KERNELS.items():
        for out, counts in outs:
            out.fill_(-7)
            counts.fill_(-7)
        _group_step(workspaces, lens, outs, kernels)
        _merged_equals_the_reference(outs, scores, cpu_lens, name)
    # The workspace state words: [merges, ticket, fallback rows, spin timeouts].
    state = workspaces[0].state.tolist()
    assert state[3] == 0, "a merge waited out its spin bound"
    if skew:
        assert state[2] > 0, "the skewed rows take the exact fallback"


@on_gpu
@pytest.mark.parametrize("rows", [6, _GVR_ROWS])
def test_a_captured_step_replays_on_new_scores_and_lengths(rows):
    """A decode graph of long requests freezes the GVR launch: it then serves whatever the step holds."""
    workspaces = _workspaces()
    lens, outs = _step_buffers(rows)
    gen = torch.Generator().manual_seed(100 + rows)

    def new_step(low, high, ties=False):
        cpu_lens = _random_lens(rows, low, high, gen)
        scores = _group_scores(cpu_lens, gen, ties=ties)
        _load(workspaces, lens, scores, cpu_lens)
        return scores, cpu_lens

    # An eager step first, as the engine's warm-up runs one ahead of every capture.
    step = new_step(_MIN_KEYS, _WIDTH)
    _group_step(workspaces, lens, outs, _GROUP_KERNELS["gvr"])
    _merged_equals_the_reference(outs, *step, "eager")
    launchers = set(gvr_topk_decode_host._VARLEN_CACHE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _group_step(workspaces, lens, outs, _GROUP_KERNELS["gvr"])
    replays = {
        "the captured step": None,
        "other long requests": (_MIN_KEYS, _WIDTH, False),
        "shorter requests": (0, 3_000, False),
        "equal scores": (400, _WIDTH, True),
    }
    for why, change in replays.items():
        if change is not None:
            step = new_step(*change)
        for out, counts in outs:
            out.fill_(-7)
            counts.fill_(-7)
        graph.replay()
        _merged_equals_the_reference(outs, *step, why)
    assert set(gvr_topk_decode_host._VARLEN_CACHE) == launchers
    assert workspaces[0].state.tolist()[3] == 0, "a merge waited out its spin bound"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The general target's Helix DSA metadata (``helix.py``: ``K31HelixDSAMetadata``) on a verify step of uniform
groups: a KV-length refresh takes the engine's decode metadata and the Helix ownership from one launch.

CPU (the two launches run their references): every buffer the refresh writes equals, entry by entry and tails
included, what the engine's launch followed by the eager ownership pass leaves, and what the fully eager chain
leaves, with FP8 and FP4 index keys; which steps take the one launch; a refresh that does not take it keeps the
engine's launch and the eager pass; the two refreshes the input preparation gives a step each equal the chain; the
engine's warm-up compiles the launch for every step the deployment can hold.

GPU (sm_103, sm_107): the same equalities with the kernels on both sides, and after the warm-up no step compiles
the kernel.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above
from _rubin_dsa_metadata_util import (  # noqa: E402
    HEAD_DIM,
    PAGE,
    bare,
    data_bytes,
    index_key_manager,
    index_key_slots,
)
from _validating import validating  # noqa: E402

import tensorrt_llm._torch.attention.backends.sparse.dsa.metadata as dsa_metadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import rubin_dsa_kernels
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fused_dsa_decode_metadata import (
    fused_dsa_decode_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import K31HelixDSAMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_fused_dsa_helix_decode_metadata import (  # noqa: E501
    rubin_fused_dsa_helix_decode_metadata,
)

cpu_only = pytest.mark.cpu_only
on_gpu = on_sm(103, 107)

#: Sentinel entries past each buffer's live extent, which a refresh must leave.
_TAIL = 5
_SENTINEL = -9
_NUM_SMS = 8
#: Every buffer a KV-length refresh of a verify step writes.
_BUFFERS = (
    "req_idx_per_token",
    "slot_mapping_fp8",
    "slot_mapping_scale",
    "gen_kv_indptr",
    "gen_cached_token_indptr",
    "kv_lens_cuda_2d",
    "kv_lens_expanded_cuda",
    "gen_indexer_kv_lens_cuda_runtime",
)


def _hand_case():
    """Two requests of a 6-token verify group, request 1's across a page edge. The tokens another CP rank owns have
    local slot -1; the last one sees no key on this rank (bound 0)."""
    seq_lens = [6, 6]
    kv_lens = [70, 129]
    local_slots = [64, 65, -1, -1, 66, 67, 126, 127, 128, -1, -1, -1]
    bounds = [65, 66, 66, 66, 67, 68, 127, 128, 129, 129, 129, 0]
    return seq_lens, kv_lens, local_slots, bounds


def _rank_case(batch: int, next_n: int, seed: int, rank: int = 3, cp: int = 8):
    """``batch`` requests of ``next_n``-token verify groups as CP rank ``rank`` of ``cp`` holds them: page ``g`` of a
    sequence lives on rank ``g % cp``, which keeps its pages back to back."""
    gen = torch.Generator().manual_seed(seed)
    global_kv = torch.randint(next_n, 60_000, (batch,), generator=gen)
    pos = global_kv.unsqueeze(1) - next_n + torch.arange(next_n)
    owner = (pos // PAGE) % cp
    local = (pos // (PAGE * cp)) * PAGE + pos % PAGE
    local_slots = torch.where(owner == rank, local, -1).reshape(-1)
    local_kv = (global_kv - 1) // (PAGE * cp) * PAGE + PAGE
    seen = torch.randint(0, 2, (batch * next_n,), generator=gen)
    bounds = seen * local_kv.repeat_interleave(next_n)
    return [next_n] * batch, local_kv.tolist(), local_slots.tolist(), bounds.tolist()


_CASES = {
    "two requests": _hand_case(),
    "one request": _rank_case(1, 6, seed=1),
    "5 requests": _rank_case(5, 6, seed=2),
    "64 requests": _rank_case(64, 6, seed=3),
    "12 requests of 8": _rank_case(12, 8, seed=4),
}


def _verify_step(index_k: str, case, *, device: str = "cpu", **changes):
    """A bare metadata object holding a Helix verify step of this CP rank, its buffers filled with a sentinel."""
    seq_lens, kv_lens, local_slots, bounds = case
    num_seqs, num_tokens, next_n = len(seq_lens), sum(seq_lens), seq_lens[0]
    max_blocks = max(kv_lens) // PAGE + 2

    def filled(shape, dtype):
        return torch.full(shape, _SENTINEL, dtype=dtype, device=device)

    def indptr():
        # Entry 0 is the 0 the step preparation uploads; of the paths compared, only the engine's launch writes it.
        buffer = filled((num_seqs + 1 + _TAIL,), torch.int64)
        buffer[0] = 0
        return buffer

    attrs = dict(
        num_contexts=0,
        num_generations=num_seqs,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        num_ctx_tokens=0,
        ragged_verify_lens=None,
        enable_ragged_verification=False,
        enable_helix=True,
        _helix_spec_tokens_valid=True,
        use_expanded_buffers_for_mtp=True,
        use_fp8_ds_mla=False,
        max_draft_tokens=next_n - 1,
        runtime_tokens_per_gen_step=0,
        num_sms=_NUM_SMS,
        _tokens_per_block=PAGE,
        indexer_quant_block_size=128,
        _indexer_compress_ratio=1,
        kv_cache_manager=index_key_manager(index_k),
        seq_lens_cuda=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        kv_lens_cuda=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        helix_local_slots=torch.tensor(local_slots, dtype=torch.int32, device=device),
        helix_kv_bounds=torch.tensor(bounds, dtype=torch.int32, device=device),
        helix_is_inactive_rank=torch.zeros(num_seqs, dtype=torch.bool, device=device),
        # One row more than the step has requests, as in the persistent table.
        indexer_k_cache_block_offsets=(
            100 + torch.arange((num_seqs + 1) * max_blocks, dtype=torch.int32, device=device)
        ).view(num_seqs + 1, max_blocks),
        req_idx_per_token=filled((num_tokens + _TAIL,), torch.int32),
        slot_mapping_fp8=filled((num_tokens + _TAIL,), torch.int64),
        slot_mapping_scale=filled((num_tokens + _TAIL,), torch.int64),
        gen_kv_indptr=indptr(),
        gen_cached_token_indptr=indptr(),
        kv_lens_cuda_2d=filled((num_seqs + 1, next_n + 1), torch.int32),
        kv_lens_expanded_cuda=filled((num_tokens + _TAIL,), torch.int32),
        scheduler_metadata_buffer=torch.zeros(_NUM_SMS + 1, 2, dtype=torch.int32, device=device),
        scheduler_metadata_buffer_expanded=torch.zeros(
            _NUM_SMS + 1, 2, dtype=torch.int32, device=device
        ),
    )
    attrs.update(changes)
    md = bare(K31HelixDSAMetadata, **attrs)
    for name in ("_invalidate_pool_view_cache", "_compute_kv_lens_row_reorder"):
        setattr(md, name, lambda *a: None)
    md.prepare_dense_topk_indices = lambda kv_lens, device=False: None
    return md


def _stubs(monkeypatch, device: str = "cpu") -> dict:
    """Count the two decode-metadata launches and record the schedules a refresh asks for, as
    ``(who, lengths, destination)``. On the CPU each launch runs its reference."""
    calls = {"helix": 0, "engine": 0, "schedules": []}
    on_cpu = device == "cpu"
    launches = {
        "helix": rubin_fused_dsa_helix_decode_metadata.reference
        if on_cpu
        else helix.rubin_fused_dsa_helix_decode_metadata,
        "engine": fused_dsa_decode_metadata.reference
        if on_cpu
        else dsa_metadata.fused_dsa_decode_metadata,
    }

    def counted(name):
        def launch(*args, **kwargs):
            calls[name] += 1
            launches[name](*args, **kwargs)

        return launch

    def engine_schedule(lens, block_kv, num_sms):
        calls["schedules"].append(("engine", lens.reshape(-1).tolist(), None))
        return torch.zeros(num_sms + 1, 2, dtype=torch.int32, device=lens.device)

    def family_schedule(lens, block_kv, num_sms, out):
        calls["schedules"].append(("family", lens.reshape(-1).tolist(), out))

    monkeypatch.setattr(TrtllmAttentionMetadata, "on_update_kv_lens", lambda self: None)
    monkeypatch.setattr(helix, "rubin_fused_dsa_helix_decode_metadata", counted("helix"))
    monkeypatch.setattr(dsa_metadata, "fused_dsa_decode_metadata", counted("engine"))
    monkeypatch.setattr(dsa_metadata, "get_paged_mqa_logits_metadata", engine_schedule)
    monkeypatch.setattr(helix, "get_paged_mqa_logits_metadata", family_schedule)
    return calls


def _refresh(monkeypatch, md, *, one_launch=True, engine_launch=True, skip_indexer_schedule=False):
    """One KV-length refresh with the Helix one launch and the engine's one launch switched on or off."""
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: one_launch)
    monkeypatch.setattr(dsa_metadata, "_fused_dsa_meta_enabled", lambda: engine_launch)
    md.on_update_kv_lens(skip_indexer_schedule=skip_indexer_schedule)
    return md


def _same_buffers(md, other, what: str) -> None:
    for name in _BUFFERS:
        assert torch.equal(getattr(md, name), getattr(other, name)), f"{name} differs from {what}"


def _one_launch_equals_the_chain(monkeypatch, index_k: str, case, device: str):
    """The refresh on the one launch against the two chains it replaces; returns its metadata."""
    calls = _stubs(monkeypatch, device)
    new = _refresh(monkeypatch, _verify_step(index_k, case, device=device))
    assert (calls["helix"], calls["engine"]) == (1, 0)
    assert new._helix_one_launch_metadata
    schedules = calls["schedules"][:]
    calls["schedules"].clear()

    today = _refresh(monkeypatch, _verify_step(index_k, case, device=device), one_launch=False)
    assert (calls["helix"], calls["engine"]) == (1, 1)
    assert not today._helix_one_launch_metadata
    _same_buffers(new, today, "the engine's launch and the eager ownership pass")
    # The same schedules of the same lengths in the same order: the request-major one, then the per-token one twice,
    # last of the Helix bounds, into the per-token schedule buffer.
    assert [s[:2] for s in schedules] == [s[:2] for s in calls["schedules"]]
    assert [s[0] for s in schedules] == ["engine", "engine", "family"]
    assert schedules[-1][1] == new.kv_lens_expanded_cuda[: new.num_tokens].tolist()
    assert schedules[-1][2] is new.scheduler_metadata_buffer_expanded

    eager = _refresh(monkeypatch, _verify_step(index_k, case, device=device), engine_launch=False)
    assert (calls["helix"], calls["engine"]) == (1, 1)
    _same_buffers(new, eager, "the eager chain")
    return new


@cpu_only
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
@pytest.mark.parametrize("case", list(_CASES.values()), ids=list(_CASES))
def test_the_one_launch_equals_the_chain_it_replaces(monkeypatch, index_k, case):
    md = _one_launch_equals_the_chain(monkeypatch, index_k, case, "cpu")
    seq_lens, kv_lens, local_slots, bounds = case
    num_seqs, num_tokens, next_n = len(seq_lens), sum(seq_lens), seq_lens[0]
    # The ownership: -1 for another rank's tokens, at least one key per row; nothing past the step is written.
    owned = torch.tensor(local_slots) >= 0
    assert torch.equal(md.slot_mapping_fp8[:num_tokens] >= 0, owned)
    assert torch.equal(md.slot_mapping_scale[:num_tokens] >= 0, owned)
    assert md.kv_lens_expanded_cuda[:num_tokens].tolist() == [max(b, 1) for b in bounds]
    assert md.kv_lens_cuda_2d[:num_seqs, :next_n].tolist() == [[kv] * next_n for kv in kv_lens]
    assert md.gen_kv_indptr[0].item() == 0 and md.gen_cached_token_indptr[0].item() == 0
    for name, live in (
        ("req_idx_per_token", num_tokens),
        ("slot_mapping_fp8", num_tokens),
        ("slot_mapping_scale", num_tokens),
        ("kv_lens_expanded_cuda", num_tokens),
        ("gen_kv_indptr", num_seqs + 1),
        ("gen_cached_token_indptr", num_seqs + 1),
    ):
        assert bool((getattr(md, name)[live:] == _SENTINEL).all()), name
    assert bool((md.kv_lens_cuda_2d[num_seqs:] == _SENTINEL).all())
    assert bool((md.kv_lens_cuda_2d[:, next_n:] == _SENTINEL).all())


@cpu_only
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
def test_the_one_launch_writes_this_ranks_slots(monkeypatch, index_k):
    """The two-request step by hand: the block table holds 4 pages per request from block 100."""
    _stubs(monkeypatch)
    md = _refresh(monkeypatch, _verify_step(index_k, _hand_case()))
    assert md.req_idx_per_token[:12].tolist() == [0] * 6 + [1] * 6
    # Request 0's local slot 64 is row 0 of its page 1 (block 101); request 1's slots 127 and 128 are the last row
    # of its page 1 (block 105) and row 0 of its page 2 (block 106).
    for token, block, in_page in ((0, 101, 0), (4, 101, 2), (7, 105, 63), (8, 106, 0)):
        slots = (md.slot_mapping_fp8[token].item(), md.slot_mapping_scale[token].item())
        assert slots == index_key_slots(index_k, block, in_page), token
    assert md.slot_mapping_fp8[:12].tolist()[2:4] == [-1, -1]
    assert md.slot_mapping_scale[:12].tolist()[9:] == [-1, -1, -1]
    assert md.gen_kv_indptr[:3].tolist() == [0, 70, 199]
    assert md.gen_cached_token_indptr[:3].tolist() == [0, 64, 187]
    assert md.kv_lens_expanded_cuda[11].item() == 1  # a zero bound scores one key


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(enable_helix=False),
        dict(_helix_spec_tokens_valid=False),
        dict(use_expanded_buffers_for_mtp=False),
        dict(indexer_schedule_stale=True),
        dict(num_ctx_tokens=3),
        dict(num_tokens=11),
        dict(enable_ragged_verification=True),
        dict(ragged_verify_lens=[6, 6]),
        dict(_indexer_compress_ratio=4),
    ],
    ids=lambda change: next(iter(change)),
)
def test_other_steps_do_not_take_the_one_launch(monkeypatch, change):
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: True)
    assert helix._helix_one_launch_metadata_applies(_verify_step("fp8", _hand_case()))
    assert not helix._helix_one_launch_metadata_applies(_verify_step("fp8", _hand_case(), **change))
    # Switched off, no step takes it.
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: False)
    assert not helix._helix_one_launch_metadata_applies(_verify_step("fp8", _hand_case()))


@cpu_only
@pytest.mark.parametrize(
    "value, enabled",
    [(None, True), ("1", True), ("0", False), ("off", False), (" False ", False)],
)
def test_the_environment_switch(monkeypatch, value, enabled):
    if value is None:
        monkeypatch.delenv(helix._ENV_ONE_LAUNCH_METADATA, raising=False)
    else:
        monkeypatch.setenv(helix._ENV_ONE_LAUNCH_METADATA, value)
    helix._helix_one_launch_metadata_enabled.cache_clear()
    try:
        assert helix._helix_one_launch_metadata_enabled() is enabled
    finally:
        helix._helix_one_launch_metadata_enabled.cache_clear()


@cpu_only
def test_a_refresh_that_keeps_the_schedule_keeps_the_engine_launch_and_the_eager_pass(monkeypatch):
    """A refresh that leaves the indexer schedule (a draft step that shares the Top-K) does not rebuild the 2D
    lengths, which the one launch would write: it runs as with the one launch switched off, after a refresh that
    took it."""
    calls = _stubs(monkeypatch)
    mds = {}
    for one_launch in (True, False):
        md = _refresh(monkeypatch, _verify_step("fp8", _hand_case()), one_launch=one_launch)
        assert md._helix_one_launch_metadata is one_launch
        md.kv_lens_cuda += 1
        calls["schedules"].clear()
        _refresh(monkeypatch, md, one_launch=one_launch, skip_indexer_schedule=True)
        assert not md._helix_one_launch_metadata
        # The eager pass's per-token schedule only.
        assert [s[0] for s in calls["schedules"]] == ["family"]
        mds[one_launch] = md
    assert (calls["helix"], calls["engine"]) == (1, 3)
    _same_buffers(mds[True], mds[False], "the refresh with the one launch switched off")
    # The 2D lengths are those of the first refresh; the index pointers follow the new lengths.
    assert mds[True].kv_lens_cuda_2d[:2, :6].tolist() == [[70] * 6, [129] * 6]
    assert mds[True].gen_kv_indptr[:3].tolist() == [0, 71, 201]


@on_gpu
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
@pytest.mark.parametrize("case", list(_CASES.values()), ids=list(_CASES))
def test_the_one_launch_equals_the_chain_it_replaces_on_the_kernels(monkeypatch, index_k, case):
    # The entry's guard runs on the metadata's own arguments (whole persistent buffers).
    with validating(rubin_fused_dsa_helix_decode_metadata):
        _one_launch_equals_the_chain(monkeypatch, index_k, case, "cuda")


# --- the two refreshes the input preparation gives a verify step ---

#: The two-request step after the input preparation re-derived its rows and lengths from the accepted counts.
_FINAL_ROWS = (
    [68, 126],
    [62, 63, -1, -1, 64, 65, 123, 124, 125, -1, -1, -1],
    [63, 64, 64, 64, 65, 66, 124, 125, 126, 126, 126, 0],
)


def _set_final_rows(md) -> None:
    kv_lens, local_slots, bounds = _FINAL_ROWS
    md.kv_lens_cuda.copy_(torch.tensor(kv_lens, dtype=torch.int32))
    md.helix_local_slots.copy_(torch.tensor(local_slots, dtype=torch.int32))
    md.helix_kv_bounds.copy_(torch.tensor(bounds, dtype=torch.int32))


def _each_of_a_steps_two_refreshes_equals_the_chain(monkeypatch, index_k: str, device: str) -> None:
    """The input preparation refreshes a verify group on the rows as the step preparation planned them and
    again on the rows it re-derived (``recompute_helix_spec_buffers``). Each refresh takes the one launch, and
    after each every buffer is what the engine's launch and the eager pass leave: the launch needs neither of
    the two refreshes skipped."""
    calls = _stubs(monkeypatch, device)
    first, last = {}, {}
    for one_launch in (True, False):
        md = _refresh(
            monkeypatch, _verify_step(index_k, _hand_case(), device=device), one_launch=one_launch
        )
        first[one_launch] = {name: getattr(md, name).clone() for name in _BUFFERS}
        _set_final_rows(md)
        last[one_launch] = _refresh(monkeypatch, md, one_launch=one_launch)
        assert md._helix_one_launch_metadata is one_launch
    assert (calls["helix"], calls["engine"]) == (2, 2)
    for name in _BUFFERS:
        assert torch.equal(first[True][name], first[False][name]), f"{name} after the first refresh"
    _same_buffers(last[True], last[False], "the engine's launch and the eager ownership pass")
    # The second refresh keeps nothing of the first: it leaves what one refresh of the final rows leaves.
    once = _verify_step(index_k, _hand_case(), device=device)
    _set_final_rows(once)
    _same_buffers(last[True], _refresh(monkeypatch, once), "one refresh of the final rows")


@cpu_only
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
def test_each_of_a_steps_two_refreshes_equals_the_chain(monkeypatch, index_k):
    _each_of_a_steps_two_refreshes_equals_the_chain(monkeypatch, index_k, "cpu")


@on_gpu
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
def test_each_of_a_steps_two_refreshes_equals_the_chain_on_the_kernels(monkeypatch, index_k):
    _each_of_a_steps_two_refreshes_equals_the_chain(monkeypatch, index_k, "cuda")


# --- the engine's warm-up ---

#: The launch's block sizes over steps of 1 to 64 requests of 6 tokens, by the smallest such step.
_BLOCKS_TO_64 = {
    1: (1, 8, 8),
    2: (2, 16, 8),
    3: (4, 32, 8),
    5: (8, 32, 8),
    6: (8, 64, 8),
    9: (16, 64, 8),
    11: (16, 128, 8),
    17: (32, 128, 8),
    33: (64, 128, 8),
}


class _Logs:
    """Stands in for the Helix module's logger."""

    def __init__(self):
        self.lines = []

    def info(self, line):
        self.lines.append(line)

    def warning(self, line):
        self.lines.append("WARNING " + line)


def _warm_up_step(index_k: str, *, device: str = "cpu", **changes):
    """The 64-request verify step as the engine's warm-up finds its metadata: 64 sequences at most, CP rank 3."""
    attrs = dict(max_num_sequences=64, mapping=SimpleNamespace(cp_rank=3))
    attrs.update(changes)
    return _verify_step(index_k, _CASES["64 requests"], device=device, **attrs)


def _recorded_prewarm(monkeypatch) -> list:
    """Replace the kernel's warm-up by a record of its arguments; it returns the block sizes it would launch."""
    calls = []

    def prewarm(device, batch_sizes, tokens_per_request, **sizes):
        calls.append((sorted(batch_sizes), tokens_per_request, sizes))
        width = min(tokens_per_request, sizes["kv_lens_2d_width"])
        variants = rubin_dsa_kernels.fused_dsa_helix_decode_metadata_variants(
            batch_sizes, tokens_per_request, width
        )
        return tuple(blocks for _, blocks in variants)

    monkeypatch.setattr(helix, "prewarm_fused_dsa_helix_decode_metadata", prewarm)
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: True)
    return calls


@cpu_only
def test_one_launch_per_block_size_triple_covers_every_batch_size():
    variants = rubin_dsa_kernels.fused_dsa_helix_decode_metadata_variants(range(1, 65), 6, 6)
    assert dict(variants) == _BLOCKS_TO_64
    for batch in range(1, 65):
        blocks = rubin_dsa_kernels.fused_dsa_helix_decode_metadata_blocks(batch, batch * 6, 6)
        assert blocks in _BLOCKS_TO_64.values(), batch
    # Sizes in any order, repeated or not positive.
    assert rubin_dsa_kernels.fused_dsa_helix_decode_metadata_variants([64, 0, 2, 64, 1], 6, 6) == (
        (1, (1, 8, 8)),
        (2, (2, 16, 8)),
        (64, (64, 128, 8)),
    )
    # Off a GPU nothing is launched.
    assert (
        rubin_dsa_kernels.prewarm_fused_dsa_helix_decode_metadata(
            torch.device("cpu"),
            range(1, 65),
            6,
            max_blocks=4,
            kv_lens_2d_width=7,
            tokens_per_block=PAGE,
            index_head_dim=HEAD_DIM,
            quant_block_size=128,
            data_bytes_per_token=HEAD_DIM,
        )
        == ()
    )


@cpu_only
def test_the_engines_warm_up_runs_its_own_then_the_one_launch(monkeypatch):
    seen = []
    monkeypatch.setattr(
        dsa_metadata.DSAtrtllmAttentionMetadata,
        "warmup_selfsampling_topk",
        lambda self, next_n, batch_sizes=None: seen.append(("engine", next_n, batch_sizes)),
    )
    monkeypatch.setattr(
        K31HelixDSAMetadata,
        "_prewarm_helix_one_launch_metadata",
        lambda self, next_n, batch_sizes=None: seen.append(("one launch", next_n, batch_sizes)),
    )
    _warm_up_step("fp8").warmup_selfsampling_topk(6, batch_sizes=[1, 4])
    assert seen == [("engine", 6, [1, 4]), ("one launch", 6, [1, 4])]


@cpu_only
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
def test_the_warm_up_covers_every_step_the_deployment_can_hold(monkeypatch, index_k):
    """Every step of 1 to ``max_num_sequences`` requests and of the CUDA-graph batch sizes, at the verify step's
    tokens per request, with this object's page, index-key and buffer sizes."""
    calls = _recorded_prewarm(monkeypatch)
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    md = _warm_up_step(index_k)
    md._prewarm_helix_one_launch_metadata(6, batch_sizes=[1, 2, 64, 96])
    assert calls == [
        (
            list(range(1, 65)) + [96],
            6,
            dict(
                max_blocks=md.indexer_k_cache_block_offsets.shape[1],
                kv_lens_2d_width=7,
                tokens_per_block=PAGE,
                index_head_dim=HEAD_DIM,
                quant_block_size=128,
                data_bytes_per_token=data_bytes(index_k),
            ),
        )
    ]
    assert md._helix_one_launch_warm == frozenset(_BLOCKS_TO_64.values()) | {(128, 128, 8)}
    assert len(logs.lines) == 1
    assert "10 kernel variants compiled before serving" in logs.lines[0]
    assert "(rank 3: steps of 1 to 96 requests, 6 tokens each)" in logs.lines[0]
    # Without CUDA-graph batch sizes: every step up to the most sequences.
    calls.clear()
    md._prewarm_helix_one_launch_metadata(6)
    assert calls[0][0] == list(range(1, 65))
    assert md._helix_one_launch_warm == frozenset(_BLOCKS_TO_64.values())


@cpu_only
@pytest.mark.parametrize(
    "next_n, change",
    [
        (6, dict(enable_helix=False)),
        (6, dict(kv_cache_manager=None)),
        (6, dict(enable_ragged_verification=True)),
        (6, dict(_indexer_compress_ratio=4)),
        (1, dict()),
        (6, dict(indexer_k_cache_block_offsets=None)),
        (6, dict(kv_lens_cuda_2d=None)),
    ],
    ids=[
        "enable_helix",
        "kv_cache_manager",
        "enable_ragged_verification",
        "_indexer_compress_ratio",
        "one token per request",
        "no block table",
        "no 2D lengths",
    ],
)
def test_a_deployment_without_the_one_launch_compiles_nothing(monkeypatch, next_n, change):
    calls = _recorded_prewarm(monkeypatch)
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    md = _warm_up_step("fp8", **change)
    md._prewarm_helix_one_launch_metadata(next_n, batch_sizes=[1, 64])
    assert calls == [] and md._helix_one_launch_warm == frozenset()
    # Only a deployment that takes the launch but has no step buffers yet says where it compiles.
    no_buffers = any(
        name in change for name in ("indexer_k_cache_block_offsets", "kv_lens_cuda_2d")
    )
    assert len(logs.lines) == (1 if no_buffers else 0)
    if no_buffers:
        assert "compiles at the first verify step of each size" in logs.lines[0]
    # Switched off, a deployment that would take it compiles nothing either.
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: False)
    md = _warm_up_step("fp8")
    md._prewarm_helix_one_launch_metadata(6, batch_sizes=[1, 64])
    assert calls == [] and md._helix_one_launch_warm == frozenset()


@cpu_only
def test_off_a_gpu_the_warm_up_leaves_the_compile_to_the_first_step(monkeypatch):
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: True)
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    md = _warm_up_step("fp8")
    md._prewarm_helix_one_launch_metadata(6, batch_sizes=[1, 64])
    assert md._helix_one_launch_warm == frozenset() and logs.lines == []


@cpu_only
def test_a_warm_up_that_fails_only_logs(monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(helix, "prewarm_fused_dsa_helix_decode_metadata", failing)
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: True)
    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    md = _warm_up_step("fp8")
    md._prewarm_helix_one_launch_metadata(6, batch_sizes=[1, 64])
    assert md._helix_one_launch_warm == frozenset()
    assert len(logs.lines) == 1 and logs.lines[0].startswith("WARNING ")
    assert "no compiler" in logs.lines[0] and "compiles at the first verify step" in logs.lines[0]


#: An index-key scale block no other test of the kernel uses, so the kernel variants below are compiled here.
_WARM_UP_QUANT_BLOCK = 64
#: The verify steps a served deployment then runs, by their number of requests.
_SERVED_STEPS = {
    batch: _rank_case(batch, 6, seed=batch) for batch in (1, 2, 3, 5, 7, 10, 16, 20, 64)
}


def _deployment_block_table(cases, device: str) -> torch.Tensor:
    """The persistent block table of a deployment that runs ``cases``: a row per sequence it can hold, and ONE width
    for every step (the engine allocates it once, by the longest sequence)."""
    rows = max(len(case[0]) for case in cases) + 1
    max_blocks = max(max(case[1]) for case in cases) // PAGE + 2
    return (100 + torch.arange(rows * max_blocks, dtype=torch.int32, device=device)).view(
        rows, max_blocks
    )


@on_gpu
@pytest.mark.parametrize("index_k", ["fp8", "fp4"])
def test_after_the_warm_up_no_step_compiles_the_kernel(monkeypatch, index_k):
    """The warm-up compiles one kernel per block-size triple, and a refresh of any step it covers then finds its
    kernel compiled: the scratch tensors of the warm-up give Triton the compile key of a step's own buffers. The
    width of the block table is part of that key (its row stride), so the steps read the deployment's one table,
    the one the warm-up sized its scratch by."""
    kernel = rubin_dsa_kernels._fused_dsa_helix_decode_metadata_kernel
    device = torch.cuda.current_device()

    def compiled() -> int:
        caches = kernel.device_caches
        return len(caches[device][0]) if device in caches else 0

    logs = _Logs()
    monkeypatch.setattr(helix, "logger", logs)
    monkeypatch.setattr(helix, "_helix_one_launch_metadata_enabled", lambda: True)
    before = compiled()
    sizes = dict(
        indexer_quant_block_size=_WARM_UP_QUANT_BLOCK,
        indexer_k_cache_block_offsets=_deployment_block_table(
            [_CASES["64 requests"], *_SERVED_STEPS.values()], "cuda"
        ),
    )
    md = _warm_up_step(index_k, device="cuda", **sizes)
    md._prewarm_helix_one_launch_metadata(6, batch_sizes=[1, 2, 4, 8, 16, 32, 64])
    assert md._helix_one_launch_warm == frozenset(_BLOCKS_TO_64.values())
    assert compiled() - before == len(_BLOCKS_TO_64)
    assert "9 kernel variants compiled before serving" in logs.lines[0]

    calls = _stubs(monkeypatch, "cuda")
    warm = compiled()
    for batch, case in _SERVED_STEPS.items():
        step = _verify_step(index_k, case, device="cuda", **sizes)
        _refresh(monkeypatch, step)
        assert step._helix_one_launch_metadata
        assert compiled() == warm, f"a step of {batch} requests compiled the kernel"
    torch.cuda.synchronize()
    assert calls["helix"] == len(_SERVED_STEPS)

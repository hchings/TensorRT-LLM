# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A step-input pack issued after input preparation, on the DSA metadata's generation steps.

The metadata's uploads that the forward reads first join such a pack: the prompt and KV lengths, the generation
index pointers, the request indices and the slot mappings. The indexer schedule reads the KV lengths on the device
inside the preparation, so it issues the pack first (``step_inputs.flush_metadata``). Several steps in a row with
the pack, with the pack in check mode and with no pack must leave the same bytes in every uploaded buffer and in
every buffer that the preparation and the forward's refresh derive from them.
"""

import pytest
import torch
from utils.util import skip_pre_hopper

from tensorrt_llm._torch.attention.backends.sparse.dsa import (
    DSACacheManager,
    DSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor import step_inputs
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig
from tensorrt_llm.mapping import Mapping

HEAD_DIM = 128
TOKENS_PER_BLOCK = 64
MAX_SEQ_LEN = 4096
#: The tokens each request holds pages for.
ALLOCATED = [1000, 1500]
#: The cached tokens of the first step; each step appends one token, and the first request's fourth step opens a
#: new page, so the page tables change inside the run.
CACHED = [957, 1400]
STEPS = 5
# One draft token keeps the full-window schedule on DeepGEMM, including SM90.
MAX_DRAFT_TOKENS = 1

#: The uploads of the preparation that join a pack issued after it, in call order.
PACKED = (
    "prompt_lens_cuda",
    "kv_lens_cuda",
    "gen_cached_token_indptr",
    "gen_kv_indptr",
    "req_idx_per_token",
    "slot_mapping_fp8",
    "slot_mapping_scale",
)
#: The uploads that stay direct copies: device work of the preparation reads them back (the clamps).
DIRECT = ("indexer_k_cache_block_offsets", "block_table", "kv_cache_block_offsets")
#: What device work derives from the uploads: the preparation's indexer schedule, then the forward's refresh.
DERIVED = (
    "kv_lens_cuda_2d",
    "scheduler_metadata_buffer",
    "scheduler_metadata_buffer_full_next_n",
)
COMPARED = PACKED + DIRECT + DERIVED


def _has_deep_gemm() -> bool:
    try:
        from tensorrt_llm import deep_gemm

        return deep_gemm is not None
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not _has_deep_gemm(), reason="DeepGEMM not available"),
    pytest.mark.skipif(
        not (torch.cuda.is_available() and hasattr(torch.ops.trtllm, "step_inputs_scatter")),
        reason="torch.ops.trtllm.step_inputs_scatter is not registered",
    ),
    skip_pre_hopper,
]


@pytest.fixture(autouse=True)
def _check_mode_off(monkeypatch):
    # A test turns check mode on where it builds a checked pack (a launch can turn it on for every pack built).
    monkeypatch.setattr(step_inputs, "CHECK_MODE", False)


class _EarlyPack(StepInputPack):
    """A model's pack issued after input preparation, which records what each issue holds."""

    issue_after_prepare = True
    RING = 8

    def __init__(self, device) -> None:
        # The destination addresses of each issue's host copies, and how many of them check mode poisoned.
        self.issued = []
        self.poisoned_at_issue = []
        super().__init__(device, parallel_scatter=True)

    def flush(self, in_graph: bool = False) -> None:
        if self.open and self.h2d:
            self.issued.append([dst for dst, _, _ in self.h2d])
            self.poisoned_at_issue.append(len(self.poisoned))
        super().flush(in_graph)


@pytest.fixture
def decode_metadata():
    """Builds prepared-to-be one-token-per-request generation metadata objects over one cache manager.

    The cache manager is shut down on teardown: it owns CUDA reservations that a garbage-collector free would
    release on a thread without a current CUDA context.
    """
    batch_size = len(ALLOCATED)
    sparse_config = DeepSeekSparseAttentionConfig(
        index_n_heads=32,
        index_head_dim=HEAD_DIM,
        index_topk=2048,
        indexer_k_dtype="fp8",
        skip_indexer_for_short_seqs=False,
        index_share_for_mtp_iteration=True,
        use_cute_dsl_paged_mqa_logits=False,
    )
    mapping = Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    kv_cache_manager = DSACacheManager(
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False, max_tokens=MAX_SEQ_LEN * batch_size
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=HEAD_DIM,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=batch_size,
        mapping=mapping,
        dtype=DataType.HALF,
        sparse_attention_config=sparse_config,
    )

    def build() -> DSAtrtllmAttentionMetadata:
        metadata = DSAtrtllmAttentionMetadata(
            seq_lens=torch.ones(batch_size, dtype=torch.int),
            request_ids=request_ids,
            max_num_requests=batch_size,
            num_contexts=0,
            prompt_lens=list(CACHED),
            max_num_tokens=batch_size * (1 + MAX_DRAFT_TOKENS),
            kv_cache_manager=kv_cache_manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=list(CACHED)),
            mapping=mapping,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
        )
        # The draft depth is set the way the engine sets it; this also sizes the buffers that follow it.
        metadata.update_spec_dec_param(
            batch_size=batch_size,
            is_spec_decoding_enabled=False,
            is_spec_dec_tree=False,
            is_spec_dec_dynamic_tree=False,
            max_draft_len=MAX_DRAFT_TOKENS,
            max_total_draft_tokens=MAX_DRAFT_TOKENS,
        )
        # The arms start from the same bytes.
        for name in COMPARED:
            getattr(metadata, name).zero_()
        return metadata

    try:
        request_ids = list(range(batch_size))
        kv_cache_manager.add_dummy_requests(
            request_ids=request_ids, token_nums=ALLOCATED, is_gen=False
        )
        yield build
    finally:
        kv_cache_manager.shutdown()


def _set_step(metadata, step: int) -> None:
    cached = [length + step for length in CACHED]
    metadata.prompt_lens = cached
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=cached)


def _prepare(metadata, pack, step: int) -> None:
    """One generation step's input preparation, as the engine runs it for a replay of a captured graph."""
    _set_step(metadata, step)
    with step_inputs.active(pack):
        step_inputs.begin()
        metadata.prepare()
        step_inputs.flush()


def _bytes(metadata) -> dict:
    torch.cuda.synchronize()
    return {
        name: getattr(metadata, name).detach().cpu().contiguous().view(-1).view(torch.uint8).clone()
        for name in COMPARED
    }


def _differing(left: dict, right: dict) -> list:
    return [name for name in COMPARED if not torch.equal(left[name], right[name])]


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def test_steps_with_a_pack_issued_after_prepare_leave_the_bytes_of_steps_without_a_pack(
    decode_metadata, monkeypatch
):
    plain = decode_metadata()
    packed, pack = decode_metadata(), _EarlyPack(_device())
    monkeypatch.setattr(step_inputs, "CHECK_MODE", True)
    checked, checked_pack = decode_metadata(), _EarlyPack(_device())
    assert checked_pack.check and not pack.check
    arms = ((plain, None), (packed, pack), (checked, checked_pack))

    for step in range(STEPS):
        issues = [len(pack.issued), len(checked_pack.issued)]
        for metadata, arm_pack in arms:
            _prepare(metadata, arm_pack, step)
        expected = _bytes(plain)
        assert _differing(expected, _bytes(packed)) == [], f"step {step}: with the pack"
        assert _differing(expected, _bytes(checked)) == [], f"step {step}: in check mode"

        # The schedule issued the pack, with every upload the forward reads first, and nothing came after it.
        for metadata, arm_pack, before in (
            (packed, pack, issues[0]),
            (checked, checked_pack, issues[1]),
        ):
            assert len(arm_pack.issued) == before + 1, f"step {step}"
            assert arm_pack.issued[-1] == [getattr(metadata, name).data_ptr() for name in PACKED]
            assert not arm_pack.open
        assert pack.poisoned_at_issue[-1] == 0
        assert checked_pack.poisoned_at_issue[-1] == len(PACKED)

        # The forward's refresh reads the uploads on the device.
        for metadata, _ in arms:
            metadata.on_update_kv_lens()
        expected = _bytes(plain)
        assert _differing(expected, _bytes(packed)) == [], f"step {step}: refresh with the pack"
        assert _differing(expected, _bytes(checked)) == [], f"step {step}: refresh in check mode"


def test_the_schedule_reads_stale_lengths_without_its_flush(decode_metadata, monkeypatch):
    """What the comparison above catches: the indexer schedule ahead of the pack's issue."""
    plain = decode_metadata()
    packed, pack = decode_metadata(), _EarlyPack(_device())
    for metadata in (plain, packed):
        _prepare(metadata, None, 0)
    assert _differing(_bytes(plain), _bytes(packed)) == []

    monkeypatch.setattr(step_inputs, "flush_metadata", lambda: None)
    issues = len(pack.issued)
    _prepare(plain, None, 1)
    _prepare(packed, pack, 1)
    differing = _differing(_bytes(plain), _bytes(packed))
    assert "kv_lens_cuda_2d" in differing
    # The uploads themselves still land, at the pack's one issue after the preparation.
    assert not set(differing) & set(PACKED + DIRECT)
    assert len(pack.issued) == issues + 1


def test_the_indexer_lengths_are_derived_behind_the_flush(decode_metadata, monkeypatch):
    """The indexer's own lengths are a device division of the step's KV lengths when it compresses the KV (a view
    of them otherwise), so the pack is issued ahead of them and not only ahead of the schedule."""
    events = []
    flush_metadata = step_inputs.flush_metadata
    get_indexer_kv_lens = DSAtrtllmAttentionMetadata.get_indexer_kv_lens

    def recorded_flush() -> None:
        events.append("flush")
        flush_metadata()

    def recorded_lengths(self, kv_lens):
        if kv_lens.is_cuda:
            events.append("device lengths")
        return get_indexer_kv_lens(self, kv_lens)

    monkeypatch.setattr(step_inputs, "flush_metadata", recorded_flush)
    monkeypatch.setattr(DSAtrtllmAttentionMetadata, "get_indexer_kv_lens", recorded_lengths)
    metadata, pack = decode_metadata(), _EarlyPack(_device())
    issues = len(pack.issued)
    _prepare(metadata, pack, 0)

    assert "flush" in events and "device lengths" in events
    assert events.index("flush") < events.index("device lengths")
    # The flush issued the pack the lengths' upload was staged in: the step's one issue.
    assert len(pack.issued) == issues + 1
    assert pack.issued[-1] == [getattr(metadata, name).data_ptr() for name in PACKED]


def test_a_compressing_indexer_divides_the_step_lengths_on_a_verify_step(
    decode_metadata, monkeypatch
):
    """The other half of the flush's condition. A verify step takes its schedule from the expanded lengths, a direct
    upload, so the schedule itself needs no issue there. An indexer that compresses the KV (ratio above 1) still
    divides the step's KV lengths on the device on that step: with no issue ahead of the division it divides what
    the previous step uploaded.

    The fixture's metadata has ratio 1 and one row per request, so the schedule's preparation is given the two
    properties of the other case for its call: the ratio, and a schedule over the expanded lengths."""
    ratio = 4
    prepare_scheduler_metadata = Indexer.prepare_scheduler_metadata

    def as_a_compressed_verify_step(metadata) -> None:
        rows = sum(metadata.gen_token_repeat_list())
        expanded = (torch.tensor(CACHED, dtype=torch.int32) // ratio).repeat_interleave(
            rows // len(CACHED)
        )
        # The expanded lengths are a direct upload of the preparation.
        metadata.kv_lens_expanded_cuda[:rows].copy_(expanded)
        metadata._indexer_compress_ratio = ratio
        metadata.use_expanded_buffers_for_mtp = True
        try:
            prepare_scheduler_metadata(metadata)
        finally:
            metadata._indexer_compress_ratio = 1
            metadata.use_expanded_buffers_for_mtp = False

    monkeypatch.setattr(
        Indexer, "prepare_scheduler_metadata", staticmethod(as_a_compressed_verify_step)
    )
    metadata, pack = decode_metadata(), _EarlyPack(_device())
    _prepare(metadata, pack, 0)
    # Three tokens later every request's quotient by the ratio has changed.
    advance = 3
    _prepare(metadata, pack, advance)

    torch.cuda.synchronize()
    uploaded = metadata.kv_lens_cuda[: len(CACHED)]
    assert not torch.any(uploaded // ratio == (uploaded - advance) // ratio)
    assert torch.equal(metadata.gen_indexer_kv_lens_cuda_runtime, uploaded // ratio)

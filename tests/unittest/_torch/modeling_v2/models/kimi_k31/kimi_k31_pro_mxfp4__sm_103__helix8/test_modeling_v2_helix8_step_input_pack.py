# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's step-input pack (``K31StepInputPack``) over a run of decode steps, on one sm_103 GPU.

A step runs what the engine runs between two forwards, in the engine's order: the Helix parameters and the Helix
DSA metadata's preparation (``K31HelixDSAMetadata.prepare``), the sampler's parameters
(``SpecMetadata.populate_sampling_params_for_one_model``), the drafter's cache preparation
(``K31HelixDSparkWorker.prepare_managed_draft_cache``) and the pack's issue; then what the forward does to the
drafter's slots, and the history snapshot after it. The run holds a context step, steps of one row per request,
verify windows, a request that arrives from a context server, a request that leaves, a mixed step, pages that
move, and a padded step.

Three runs of it, with no pack, with the pack and with the pack in check mode, must leave the same bytes after
every step in every buffer the step uploads and in every buffer device work derives from them: the indexer's
schedules and row lengths, the sparse rows' block offsets, the proposal rows of an arriving request, and the
drafter's slot lengths, position offsets and published histories. The pack must really carry the uploads (the
steady verify step's are listed), and a preparation without one of its two flushes must fail the comparison.

Stand-ins, on bare objects: the engine's base preparation (``TrtllmAttentionMetadata.prepare``) is its uploads,
issued the way it issues them; the indexer's prefill chunk planning, which reads none of the step's uploads, does
nothing; the drafter's buffers are allocated here; the KV cache manager is a host table. Outside the run: the
engine's own input uploads (token ids, positions), which no preparation reads, and ``SpecMetadata.prepare``,
which under this target's worker uploads the batch indices alone, through their own copy buffer.
"""

from collections import deque
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Callable, Optional

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._device_copy import DeviceCopyBuffer  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer  # noqa: E402
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import (  # noqa: E402
    K31HelixDSABackend,
    K31HelixDSAMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_sampling import (  # noqa: E402
    DFlash2ProposalStore,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.unified_draft_cache import (  # noqa: E402
    StandaloneDraftHistory,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (  # noqa: E402
    K31_RUNTIME_HOOKS,
    K31StepInputPack,
    with_k31_step_input_pack,
)
from tensorrt_llm._torch.pyexecutor import step_inputs  # noqa: E402
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (  # noqa: E402
    CUDA_GRAPH_DUMMY_REQUEST_ID,
    cuda_graph_dummy_request_id,
)
from tensorrt_llm._torch.pyexecutor.h2d_cache import copy_h2d_pool_shared  # noqa: E402
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState  # noqa: E402
from tensorrt_llm._torch.speculative.interface import (  # noqa: E402
    SpecMetadata,
    SpeculativeDecodingMode,
)
from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned  # noqa: E402

__extra_import_path__ = ["..", "../ops/attention"]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above
from _rubin_dsa_metadata_util import bare  # noqa: E402 — needs the path declared above


def _has_deep_gemm() -> bool:
    try:
        from tensorrt_llm import deep_gemm

        return deep_gemm is not None
    except Exception:
        return False


pytestmark = [
    on_sm(103, cutedsl=True),
    pytest.mark.skipif(not _has_deep_gemm(), reason="DeepGEMM not available"),
    pytest.mark.skipif(
        not (torch.cuda.is_available() and hasattr(torch.ops.trtllm, "step_inputs_scatter")),
        reason="torch.ops.trtllm.step_inputs_scatter is not registered",
    ),
]

#: The sequences of a step, the draft length, and the rows of a verify window.
SEQS, DRAFT = 4, 5
ROWS = 1 + DRAFT
#: The tokens of a step, the tokens of a KV page and the pages of a sequence.
TOKENS, PAGE, BLOCKS = 128, 64, 8
#: The Helix sparse rows of a step (``_create_helix_sparse_row_buffers``).
ROW_CAP = SEQS * (2 + DRAFT)
#: The sequence slots of the server, the draft pages of a sequence and the context cap of a drafter slot.
SEQ_SLOTS, DRAFT_BLOCKS, MAX_CTX = 8, 4, 48
TOPK = 512

#: The requests: A and B start here, C arrives from a context server, D starts here later, PAD is CUDA-graph padding.
A, B, C, D, PAD = 11, 12, 13, 14, CUDA_GRAPH_DUMMY_REQUEST_ID
SEQ_SLOT = {A: 5, B: 1, C: 7, D: 2, PAD: None}
SEED = {A: 1234, B: None, C: 77, D: None, PAD: None}
PROMPT = {A: 40, B: 30, C: 90, D: 20, PAD: 1}


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    # A test turns check mode on where it builds a checked pack (a launch can turn it on for every pack built).
    monkeypatch.setattr(step_inputs, "CHECK_MODE", False)
    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", _engine_base_prepare)
    monkeypatch.setattr(
        Indexer, "prepare_for_chunked_prefill", staticmethod(lambda metadata, indexer_params: None)
    )


# --- the KV cache manager ---


class _Manager:
    """The KV cache manager facts the Helix DSA metadata and the unified draft cache worker read, on the host."""

    tokens_per_block = PAGE
    index_head_dim = 128
    use_fp4 = True
    indexer_k_cache_page_scale = 2
    max_blocks_per_seq = BLOCKS
    max_seq_len = BLOCKS * PAGE
    num_pools = 1
    has_standalone_draft_cache = True
    is_disagg = True
    draft_window_size = None
    draft_max_blocks_per_seq = DRAFT_BLOCKS
    _optional_draft_group = None

    def __init__(self) -> None:
        # Request id to its cache object (a slot's binding), its pages, its draft pages and its draft history.
        self.kv_cache_map = {}
        self.pages = {}
        self.draft_pages = {}
        self.histories = {}
        self.queued = []
        self._draft_dummy_request_ids = set()

    def admit(self, request_id, pages, draft_pages=(), history=None) -> None:
        self.kv_cache_map[request_id] = object()
        self.pages[request_id] = tuple(pages)
        self.draft_pages[request_id] = tuple(draft_pages)
        if history is not None:
            self.histories[request_id] = StandaloneDraftHistory(*history)

    def release(self, request_id) -> None:
        for table in (self.kv_cache_map, self.pages, self.draft_pages, self.histories):
            table.pop(request_id, None)

    def move(self, request_id, pages, draft_pages) -> None:
        """The request's KV moved to other pages: a new cache object, the same history."""
        self.admit(request_id, pages, draft_pages)

    def get_resource_manager(self, _kind):
        return self

    def _table(self, pages_of, request_ids, width, fill) -> torch.Tensor:
        table = torch.full((len(request_ids), width), fill, dtype=torch.int32)
        for row, request_id in enumerate(request_ids):
            pages = pages_of[request_id]
            table[row, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
        return table

    def get_pool_block_indices(self, num_seqs, request_ids=None, num_contexts=0, beam_width=1):
        return self._table(self.pages, request_ids[:num_seqs], BLOCKS, -1)

    def block_offsets(self, request_ids) -> torch.Tensor:
        """The K and V block offsets of the requests' pages, [1, requests, 2, BLOCKS]."""
        pages = self._table(self.pages, request_ids, BLOCKS, 0)
        return torch.stack((pages * 2, pages * 2 + 1), dim=1)[None]

    def get_draft_block_table(self, request_ids) -> torch.Tensor:
        return self._table(self.draft_pages, request_ids, DRAFT_BLOCKS, 0)

    def get_draft_num_blocks(self, request_id) -> int:
        return len(self.draft_pages[request_id])

    def get_draft_history(self, request_id):
        return self.histories.get(request_id)

    def set_draft_history(self, request_id, valid_length, position) -> None:
        self.histories[request_id] = StandaloneDraftHistory(int(valid_length), int(position))

    def queue_draft_history_update(self, update) -> None:
        self.queued.append(update)

    def publish(self) -> None:
        """Publish the queued readbacks, once their forwards are done."""
        for update in self.queued:
            for request_id, (length, position) in zip(
                update.request_ids, update.values_host.tolist()
            ):
                if request_id in self.kv_cache_map:
                    self.set_draft_history(request_id, length, position)
        self.queued.clear()


# --- the steps ---


@dataclass(frozen=True)
class _Step:
    """One decode step. ``ids`` are its requests, context requests first; ``cached`` their rank-local KV lengths.

    Args:
        tokens: the tokens of each context request.
        rows: the tokens of each generation request.
        draft: the draft length the metadata plans with.
        owned: a verify step's new tokens that this rank owns, per generation request.
        inactive: whether this rank is not a generation request's active one.
        accepted: the tokens each generation request accepts in the forward.
        replay: whether the step replays a captured graph, for which the engine opens the pack.
        before: what happens to the cache manager ahead of the step.
    """

    name: str
    ids: tuple
    cached: tuple
    tokens: tuple = ()
    rows: int = 1
    draft: int = 0
    owned: Optional[tuple] = None
    inactive: tuple = ()
    accepted: tuple = ()
    replay: bool = True
    before: Optional[Callable] = None

    @property
    def contexts(self) -> int:
        return len(self.tokens)

    @property
    def generations(self) -> int:
        return len(self.ids) - self.contexts

    @property
    def seq_lens(self) -> list:
        return list(self.tokens) + [self.rows] * self.generations

    @property
    def positions(self) -> list:
        """The global positions of the generation tokens."""
        return [
            1000 * (request + 1) + cached + row
            for request, cached in enumerate(self.cached[self.contexts :])
            for row in range(self.rows)
        ]


def _start(manager) -> None:
    manager.admit(A, pages=(3, 9), draft_pages=(20,))
    manager.admit(B, pages=(5,), draft_pages=(21,))


def _arrive(manager) -> None:
    # C had its context step on a context server: it arrives with its KV and its draft history.
    manager.admit(C, pages=(12, 13), draft_pages=(22, 23), history=(40, 90))


def _pad(manager) -> None:
    manager.release(C)
    manager.admit(PAD, pages=(1,))


CONTEXT, ONE_ROW, VERIFY, ARRIVAL = 0, 1, 2, 3
STEPS = (
    _Step("context", (A, B), cached=(0, 0), tokens=(40, 30), replay=False, before=_start),
    _Step(
        "one row per request",
        (A, B),
        cached=(40, 30),
        inactive=(False, True),
        accepted=(1, 1),
    ),
    _Step(
        "verify windows",
        (A, B),
        cached=(41, 30),
        rows=ROWS,
        draft=DRAFT,
        owned=(4, 2),
        inactive=(False, False),
        accepted=(3, 6),
    ),
    _Step(
        "a request arrives from a context server",
        (A, C, B),
        cached=(44, 90, 33),
        rows=ROWS,
        draft=DRAFT,
        owned=(2, 3, 1),
        inactive=(False, False, True),
        accepted=(6, 2, 1),
        before=_arrive,
    ),
    _Step(
        "a request leaves",
        (A, C),
        cached=(50, 92),
        rows=ROWS,
        draft=DRAFT,
        owned=(1, 5),
        inactive=(True, False),
        accepted=(2, 4),
        before=lambda manager: manager.release(B),
    ),
    _Step(
        "mixed",
        (D, A, C),
        cached=(0, 52, 96),
        tokens=(20,),
        rows=ROWS,
        draft=DRAFT,
        owned=(3, 3),
        inactive=(False, False),
        accepted=(1, 1),
        replay=False,
        before=lambda manager: manager.admit(D, pages=(6,), draft_pages=(24,)),
    ),
    _Step(
        "pages moved",
        (A, C, D),
        cached=(53, 97, 20),
        rows=ROWS,
        draft=DRAFT,
        owned=(2, 2, 2),
        inactive=(False, False, False),
        accepted=(3, 3, 3),
        before=lambda manager: manager.move(A, pages=(30, 31), draft_pages=(40,)),
    ),
    _Step(
        # The metadata keeps the draft length of the verify steps: the full-window schedule is built too.
        "one row per request, between verify steps",
        (A, C, D),
        cached=(55, 99, 22),
        draft=DRAFT,
        inactive=(True, False, False),
        accepted=(1, 1, 1),
    ),
    _Step(
        "padded",
        (A, D, PAD),
        cached=(56, 23, 1),
        rows=ROWS,
        draft=DRAFT,
        owned=(6, 0, 1),
        inactive=(False, True, False),
        accepted=(1, 2, 1),
        before=_pad,
    ),
)
#: The times each step issues the pack: once after the preparation, and once more ahead of device work of the
#: preparation that reads an upload (the schedule of a step with one row per request, an arriving request's
#: proposal rows). The engine does not open the pack for a step that is not a replay.
ISSUES = (0, 2, 1, 2, 1, 0, 1, 2, 1)
#: The host copies of the steady verify step's one issue, in call order.
VERIFY_UPLOADS = (
    "helix_position_offsets",
    "helix_is_inactive_rank",
    "prompt_lens_cuda",
    "kv_lens_cuda",
    "gen_cached_token_indptr",
    "gen_kv_indptr",
    "req_idx_per_token",
    "slot_mapping_fp8",
    "slot_mapping_scale",
    "helix_row_kv_lens_cuda",
    "helix_row_prompt_lens_cuda",
    "request_seeds",
    "request_offsets",
    "seeds",
    "offsets",
    "batch_slot_ids",
    "_ctx_len",
    "_ctx_base_pages",
    "_ctx_position_offset",
    "_managed_snapshot_slots",
    "_ctx_block_counts",
)


# --- the step objects ---


def _engine_base_prepare(md) -> None:
    """The uploads of the engine's base preparation under Helix (``TrtllmAttentionMetadata.prepare``), issued the
    way it issues them: the prompt lengths, the rank-local KV lengths and the KV block offsets."""
    num_seqs = md.num_seqs
    md.prompt_lens_cpu[:num_seqs].copy_(torch.as_tensor(md.prompt_lens, dtype=torch.int))
    copy_h2d_pool_shared(md.prompt_lens_cuda[:num_seqs], md.prompt_lens_cpu[:num_seqs], pack=True)
    cached = torch.tensor(md.kv_cache_params.num_cached_tokens_per_seq, dtype=torch.int)
    kv_lens = md._helix_local_kv_lens(cached)
    md.kv_lens[:num_seqs].copy_(kv_lens + md.kv_cache_params.num_extra_kv_tokens)
    step_inputs.copy_(md.kv_lens_cuda[:num_seqs], maybe_pin_memory(kv_lens[:num_seqs]))
    md.kv_cache_block_offsets[:, :num_seqs].copy_(
        maybe_pin_memory(md.kv_cache_manager.block_offsets(md.request_ids)), non_blocking=True
    )
    md.kv_lens_cuda_runtime = md.kv_lens_cuda[:num_seqs]


def _metadata_buffers() -> dict:
    """The step buffers of the Helix DSA metadata (the engine's allocations), zeroed."""
    from tensorrt_llm import deep_gemm

    pinned = prefer_pinned()
    buffers = {}

    def device(name, shape, dtype) -> None:
        buffers[name] = torch.zeros(shape, dtype=dtype, device="cuda")

    def host(name, shape, dtype) -> None:
        buffers[name] = torch.zeros(shape, dtype=dtype, pin_memory=pinned)

    def pair(name, host_name, shape, dtype) -> None:
        device(name, shape, dtype)
        host(host_name, shape, dtype)

    num_sms = deep_gemm.get_num_sms()
    pair("prompt_lens_cuda", "prompt_lens_cpu", (SEQS,), torch.int32)
    pair("kv_lens_cuda", "kv_lens", (SEQS,), torch.int32)
    device("kv_cache_block_offsets", (1, SEQS, 2, BLOCKS), torch.int32)
    pair("helix_position_offsets", "helix_position_offsets_cpu", (TOKENS,), torch.int32)
    pair("helix_is_inactive_rank", "helix_is_inactive_rank_cpu", (SEQS,), torch.bool)
    pair("helix_global_kv_lens", "helix_global_kv_lens_cpu", (SEQS,), torch.int32)
    host("helix_owned_new_tokens_cpu", (SEQS,), torch.int32)
    for name in (
        "ctx_cached_token_indptr",
        "ctx_kv_indptr",
        "gen_cached_token_indptr",
        "gen_kv_indptr",
    ):
        pair(name, f"host_{name}", (SEQS + 1,), torch.int64)
    pair("req_idx_per_token", "host_req_idx_per_token", (TOKENS,), torch.int32)
    pair(
        "indexer_k_cache_block_offsets",
        "host_indexer_k_cache_block_offsets",
        (SEQS, BLOCKS),
        torch.int32,
    )
    device("block_table", (SEQS, BLOCKS), torch.int32)
    pair("kv_lens_expanded_cuda", "kv_lens_expanded_host", (SEQS * ROWS,), torch.int32)
    pair("block_table_expanded", "host_block_table_expanded", (SEQS * ROWS, BLOCKS), torch.int32)
    pair("slot_mapping_fp8", "host_slot_mapping_fp8", (TOKENS,), torch.int64)
    pair("slot_mapping_scale", "host_slot_mapping_scale", (TOKENS,), torch.int64)
    for name in (
        "scheduler_metadata_buffer",
        "scheduler_metadata_buffer_full_next_n",
        "scheduler_metadata_buffer_expanded",
    ):
        device(name, (num_sms + 1, 2), torch.int32)
    device("kv_lens_cuda_2d", (SEQS, ROWS), torch.int32)
    device("cu_seqlen_ks", (TOKENS,), torch.int32)
    device("cu_seqlen_ke", (TOKENS,), torch.int32)
    pair("helix_row_kv_lens_cuda", "helix_row_kv_lens_host", (ROW_CAP,), torch.int32)
    pair("helix_row_req_idx_cuda", "helix_row_req_idx_host", (ROW_CAP,), torch.long)
    pair("helix_row_prompt_lens_cuda", "helix_row_prompt_lens_cpu", (ROW_CAP,), torch.int32)
    host("helix_row_request_types_host", (ROW_CAP,), torch.int32)
    device("helix_row_block_offsets", (1, ROW_CAP, 2, BLOCKS), torch.int32)
    buffers["num_sms"] = num_sms
    return buffers


def _step_metadata(buffers: dict, manager: _Manager, step: _Step):
    """The Helix DSA metadata of ``step`` over the run's buffers, as the engine sets it ahead of ``prepare``."""
    seq_lens = torch.tensor(step.seq_lens, dtype=torch.int)
    return bare(
        K31HelixDSAMetadata,
        **buffers,
        request_ids=list(step.ids),
        num_contexts=step.contexts,
        num_generations=step.generations,
        num_seqs=len(step.ids),
        seq_lens=seq_lens,
        seq_lens_kv=seq_lens,
        num_tokens=int(seq_lens.sum()),
        num_ctx_tokens=sum(step.tokens),
        prompt_lens=list(step.tokens) + [PROMPT[rid] for rid in step.ids[step.contexts :]],
        kv_cache_params=SimpleNamespace(
            use_cache=True, num_cached_tokens_per_seq=list(step.cached), num_extra_kv_tokens=0
        ),
        kv_cache_manager=manager,
        enable_helix=True,
        beam_width=1,
        max_draft_tokens=step.draft,
        runtime_tokens_per_gen_step=0,
        ragged_verify_lens=None,
        enable_ragged_verification=False,
        sparse_offload_state=None,
        device_windows_mode=False,
        enable_indexer_skip=False,
        dense_topk_on_device=False,
        num_sparse_topk=TOPK,
        use_cute_dsl_paged_mqa_logits=False,
        is_spec_decoding_enabled=False,
        _indexer_compress_ratio=1,
        compress_ratios=[1],
        indexer_head_dim=128,
        indexer_quant_block_size=128,
        _tokens_per_block=PAGE,
        _group_remap_batched={},
        indexer_schedule_stale=False,
        use_expanded_buffers_for_mtp=False,
        _helix_spec_tokens_valid=False,
    )


def _spec_metadata(armed: bool) -> SpecMetadata:
    """The sampler's metadata of a server that samples with rejection sampling."""
    spec = SpecMetadata(
        max_num_requests=SEQS,
        max_draft_len=DRAFT,
        max_total_draft_tokens=DRAFT,
        spec_dec_mode=SpeculativeDecodingMode.MTP,
        use_rejection_sampling=True,
    )
    spec.num_seq_slots = SEQ_SLOTS
    spec.prepare_rejection_sampling_buffers()
    # The scratch row of padding requests, and the slot ids of rows no step has written.
    spec.dummy_slot_row = SEQ_SLOTS
    spec.batch_slot_ids.fill_(-1)
    # What the target's hooks arm with the pack (``RuntimeHooks.pack_spec_rng_uploads``).
    spec.pack_rng_uploads = armed
    return spec


def _worker(manager: _Manager):
    """The target's DSpark worker over the unified draft cache, with the buffers its lazy allocation makes."""
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    slots = SEQ_SLOTS + 1
    worker._ctx_kv_manager = manager
    worker._ctx_buf_inited = True
    worker._lazy_init_ctx_buffers = lambda *args, **kwargs: None
    worker._ctx_kv_factor = 2
    worker._max_ctx = MAX_CTX
    worker._dummy_slot = SEQ_SLOTS
    worker._graph_dummy_id_floor = cuda_graph_dummy_request_id(
        DRAFT, variant=1, max_draft_len=DRAFT
    )
    worker._free_slots = deque(range(SEQ_SLOTS))
    worker._req_to_slot = {}
    worker._req_ctx_pos = {}
    worker._managed_cache_bindings = {}
    worker._managed_context_ids = ()
    worker._managed_request_ids = ()
    worker._context_histories = {}
    worker._context_position_offsets = {}
    worker._ctx_len = torch.zeros(slots, dtype=torch.long, device="cuda")
    worker._ctx_len_host = [0] * slots
    worker._ctx_base_pages = torch.zeros(slots, dtype=torch.long, device="cuda")
    worker._ctx_base_host = [0] * slots
    worker._ctx_position_offset = torch.zeros(slots, dtype=torch.long, device="cuda")
    worker._managed_snapshot_slots = torch.zeros(SEQ_SLOTS, dtype=torch.long, device="cuda")
    worker._batch_to_slot_buffer = DeviceCopyBuffer(
        torch.zeros(SEQ_SLOTS, dtype=torch.long, device="cuda"), pin_memory=prefer_pinned()
    )
    worker._ctx_block_tables = torch.zeros((slots, DRAFT_BLOCKS), dtype=torch.int32, device="cuda")
    worker._ctx_block_counts = torch.zeros(slots, dtype=torch.long, device="cuda")
    worker._ctx_block_counts_host = None
    worker._dflash_attention_backend = "TRTLLM"
    worker._ctx_k_buf = None
    # Every sequence slot holds a walked block, so an invalidated row shows.
    worker._dflash2_proposals = DFlash2ProposalStore(SEQ_SLOTS + 1, DRAFT, 4, "cuda")
    worker._dflash2_proposals.tokens.fill_(7)
    return worker


def _request(request_id) -> SimpleNamespace:
    sampled = request_id != PAD
    return SimpleNamespace(
        py_request_id=request_id,
        py_seq_slot=SEQ_SLOT[request_id],
        py_decoding_iter=0,
        py_spec_sampling_params=None,
        state=LlmRequestState.CONTEXT_INIT,
        sampling_config=SimpleNamespace(
            temperature=0.7 if sampled else None,
            top_k=None,
            top_p=0.9 if sampled else None,
            min_p=None,
            seed=SEED[request_id],
        ),
    )


# --- a run ---


class _Run:
    """One run's objects and records: the cache manager, the metadata's buffers, the sampler's metadata and the
    drafter's worker, with ``pack`` as the engine's pack (None: an engine that arms none)."""

    #: The sampler's device buffers.
    SPEC = (
        "request_seeds",
        "request_offsets",
        "seeds",
        "offsets",
        "batch_slot_ids",
        "temperatures",
        "top_ks",
        "top_ps",
        "min_ps",
        "request_temperatures",
        "request_top_ks",
        "request_top_ps",
        "request_min_ps",
    )
    #: The drafter's device buffers.
    WORKER = (
        "_ctx_len",
        "_ctx_base_pages",
        "_ctx_position_offset",
        "_managed_snapshot_slots",
        "_ctx_block_tables",
        "_ctx_block_counts",
    )

    def __init__(self, pack: Optional[K31StepInputPack]) -> None:
        self.pack = pack
        self.manager = _Manager()
        self.buffers = _metadata_buffers()
        self.spec = _spec_metadata(armed=pack is not None)
        self.worker = _worker(self.manager)
        self.requests = {}
        # Per step: the buffers of the last issue's host copies, the issues, and the destinations check mode
        # held poisoned ahead of the last issue.
        self.uploads = []
        self.issues = []
        self.poisoned = []

    def device_buffers(self) -> dict:
        buffers = {
            name: value
            for name, value in self.buffers.items()
            if torch.is_tensor(value) and value.is_cuda
        }
        for name in self.SPEC:
            if getattr(self.spec, name) is not None:
                buffers[name] = getattr(self.spec, name)
        for name in self.WORKER:
            buffers[name] = getattr(self.worker, name)
        buffers["batch_to_slot"] = self.worker._batch_to_slot_buffer.tensor
        buffers["proposal_tokens"] = self.worker._dflash2_proposals.tokens
        return buffers

    def _buffer_of(self, address: int) -> str:
        for name, buffer in self.device_buffers().items():
            start = buffer.data_ptr()
            if start <= address < start + buffer.numel() * buffer.element_size():
                return name
        return hex(address)

    def prepare(self, step: _Step) -> None:
        """What the engine runs ahead of the step's forward."""
        if step.before is not None:
            step.before(self.manager)
        md = _step_metadata(self.buffers, self.manager, step)
        requests = []
        for row, request_id in enumerate(step.ids):
            request = self.requests.setdefault(request_id, _request(request_id))
            request.state = (
                LlmRequestState.CONTEXT_INIT
                if row < step.contexts
                else LlmRequestState.GENERATION_IN_PROGRESS
            )
            requests.append(request)
        spec = self.spec
        spec.request_ids = list(step.ids)
        spec.num_generations = step.generations
        spec.runtime_draft_len = step.rows - 1
        pack = self.pack
        parity = pack.parity if pack is not None else 0
        with step_inputs.active(pack):
            if step.replay:
                step_inputs.begin()
            md.update_helix_param(
                step.positions,
                list(step.inactive),
                list(step.owned) if step.owned is not None else None,
            )
            md.prepare()
            spec.populate_sampling_params_for_one_model(requests)
            self.worker.prepare_managed_draft_cache(None, spec, md, self.manager)
            if pack is not None:
                assert pack.open == step.replay
                self.uploads.append([self._buffer_of(dst) for dst, _, _ in pack.h2d])
                self.poisoned.append(len(pack.poisoned))
            step_inputs.flush()
        if pack is not None:
            assert not pack.open
            self.issues.append((pack.parity - parity) % pack.RING)

    def forward(self, step: _Step) -> None:
        """What the step's forward does to the drafter's slots, then the snapshot after it."""
        worker = self.worker
        lengths, offsets = {}, {}
        for row in range(step.contexts):
            # A context store: the slot's length and position offset, recorded on the host.
            slot = worker._req_to_slot[step.ids[row]]
            lengths[slot] = min(step.tokens[row], MAX_CTX)
            offsets[slot] = step.tokens[row] - lengths[slot]
        worker._context_position_offsets = offsets
        if lengths:
            worker._write_ctx_len(lengths)
            worker._write_slot_values(worker._ctx_position_offset, offsets)
        if step.generations:
            slots = worker._batch_to_slot_buffer.tensor[step.contexts : len(step.ids)]
            worker._advance_ctx_len(
                slots, torch.tensor(step.accepted, dtype=torch.long, device=slots.device)
            )
        worker.snapshot_managed_draft_history()
        torch.cuda.synchronize()
        self.manager.publish()

    def state(self) -> dict:
        """The bytes of every device buffer, and the host records of the drafter and of the cache manager."""
        torch.cuda.synchronize()
        state = {
            name: buffer.detach().cpu().contiguous().view(-1).view(torch.uint8).clone()
            for name, buffer in self.device_buffers().items()
        }
        worker = self.worker
        state["host"] = (
            list(worker._ctx_len_host),
            list(worker._ctx_base_host),
            dict(worker._req_to_slot),
            dict(worker._req_ctx_pos),
            {
                request_id: (history.valid_length, history.position)
                for request_id, history in self.manager.histories.items()
            },
        )
        return state


def _differing(left: dict, right: dict) -> list:
    assert left.keys() == right.keys()
    return [
        name
        for name, value in left.items()
        if not (torch.equal(value, right[name]) if torch.is_tensor(value) else value == right[name])
    ]


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _first_difference(steps, runs) -> tuple:
    """The first step after which a run differs from the first one, and the names that differ."""
    for step in steps:
        for when in ("prepare", "forward"):
            for run in runs:
                getattr(run, when)(step)
            expected = runs[0].state()
            for run in runs[1:]:
                differing = _differing(expected, run.state())
                if differing:
                    return f"{step.name}, after the {when}", differing
    return None, []


# --- the tests ---


def test_the_target_arms_the_family_pack():
    hooks = modeling.ModelingV2KimiK31ProMxfp4Sm103Helix8.runtime_hooks
    assert hooks == with_k31_step_input_pack(
        replace(K31_RUNTIME_HOOKS, attention_backend_cls=K31HelixDSABackend)
    )


def test_a_run_of_steps_leaves_the_same_bytes_with_the_pack_and_without(monkeypatch):
    plain = _Run(None)
    packed = _Run(K31StepInputPack(_device()))
    monkeypatch.setattr(step_inputs, "CHECK_MODE", True)
    checked = _Run(K31StepInputPack(_device()))
    assert checked.pack.check and not packed.pack.check

    assert _first_difference(STEPS, (plain, packed, checked)) == (None, [])

    for run in (packed, checked):
        assert tuple(run.issues) == ISSUES
        assert tuple(run.uploads[VERIFY]) == VERIFY_UPLOADS
        # A step the engine opens no pack for stages nothing.
        assert [run.uploads[index] for index, step in enumerate(STEPS) if not step.replay] == [
            [],
            [],
        ]
    # The drafter's writes of an arriving request's slot follow its proposal rows' flush: its length (twice, the
    # reset and the restored history), its base pages and its position offset, with the dummy slot's.
    assert packed.uploads[ARRIVAL] == (
        [
            "_ctx_len",
            "_ctx_base_pages",
            "_ctx_len",
            "_ctx_len",
            "_ctx_base_pages",
            "_ctx_base_pages",
        ]
        + ["_ctx_position_offset"] * 2
        + ["_managed_snapshot_slots", "_ctx_block_counts"]
    )
    # Check mode held every one of those destinations poisoned until the issue; the plain pack none.
    assert checked.poisoned == [len(uploads) for uploads in checked.uploads]
    assert not any(packed.poisoned)


def test_slot_values_the_pack_cannot_take_land_behind_the_staged_writes():
    """Many requests bound in one step use up the pack's descriptors. A write of every slot that no longer fits is
    scattered directly, behind the pack's issue, so a slot's staged reset does not land after it."""
    write = modeling.K31HelixDSparkWorker._write_slot_values
    count = 100
    assert 2 * count < K31StepInputPack.MAX_DESC < 3 * count
    restored = {slot: 1000 + slot for slot in range(count)}

    def run(pack) -> tuple:
        lengths = torch.full((count,), 7, dtype=torch.long, device="cuda")
        offsets = torch.full((count,), 3, dtype=torch.long, device="cuda")
        issues = None
        with step_inputs.active(pack):
            step_inputs.begin()
            before = None if pack is None else pack.parity
            for slot in range(count):
                write(None, lengths, {slot: 0})
                write(None, offsets, {slot: slot})
            write(None, lengths, restored)
            if pack is not None:
                issues = (pack.parity - before) % pack.RING
            step_inputs.flush()
        torch.cuda.synchronize()
        return lengths.tolist(), offsets.tolist(), issues

    plain = run(None)
    packed = run(K31StepInputPack(_device()))
    assert plain[:2] == (list(restored.values()), list(range(count)))
    assert packed[:2] == plain[:2]
    # The staged writes were issued once, ahead of the direct scatter.
    assert packed[2] == 1


def test_a_schedule_ahead_of_the_issue_fails_the_comparison(monkeypatch):
    """Without the flush ahead of the indexer schedule, a step with one row per request schedules the previous
    step's KV lengths."""
    monkeypatch.setattr(step_inputs, "flush_metadata", lambda: None)
    runs = (_Run(None), _Run(K31StepInputPack(_device())))
    where, differing = _first_difference(STEPS[: ONE_ROW + 1], runs)
    assert where == "one row per request, after the prepare"
    assert "kv_lens_cuda_2d" in differing


def test_an_arrival_ahead_of_the_issue_fails_the_comparison(monkeypatch):
    """Without the flush ahead of an arriving request's proposal rows, the previous step's slot ids name the row
    to invalidate."""
    monkeypatch.setattr(step_inputs, "flush_metadata", lambda: None)
    runs = (_Run(None), _Run(K31StepInputPack(_device())))
    steps = (STEPS[CONTEXT], STEPS[VERIFY], STEPS[ARRIVAL])
    where, differing = _first_difference(steps, runs)
    assert where == "a request arrives from a context server, after the prepare"
    assert differing == ["proposal_tokens"]

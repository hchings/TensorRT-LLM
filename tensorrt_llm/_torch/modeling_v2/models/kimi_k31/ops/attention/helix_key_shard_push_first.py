# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The push-first form of the key-sharded decode Top-K under Helix CP, for ``helix.py``: the switch, the
group's agreement when its workspace is built, the rule of a step and the paged indices. The launch is the
entry ``rubin_dsa_key_shard_push_merge``; no entry lives here.

After its local Top-K a key-sharded step launches the pack and the merge, and the engine backend then converts
the merged rows to paged-pool indices with one more launch. Where the deployment opts in
(``ENV_PUSH_FIRST_MAX_ROWS``), a small generation-only step makes one launch instead: every rank pushes its
candidates first, sorts and converts its own while they travel, and writes the same rows, the same counts and
the same indices for the attention, and the same no-op rows for the call's Helix combine.

The ranks of a group must take the same form of a step: a rank's kernel waits for every rank's push, and the
two forms publish a row differently. Nothing here is decided by one rank alone:

* the switch: every rank writes its value into the group's workspace ahead of the builder's barrier and reads
  every rank's after it (:func:`helix_key_shard_push_first_agreed`). A rank that runs without the switch, or
  with another value, stops the ranks that see it there, at the group's first decode step;
* whether the form runs at all: every rank compiles the kernels before that barrier and announces whether it
  can run them, so one rank that cannot keeps the whole group on the pack and the merge;
* a step: its shape, the agreed row bound, and which shapes the group has run or captured before
  (:func:`helix_key_shard_push_first_step`), all the same on every rank. The shape is the step's batch, which
  the ranks of a Helix group share. The history is the one the pack and the merge already rely on: their host
  wait at a shape's first eager step is a collective that only returns when every rank makes it for that step.

Only the paged indices and the no-op rows are a rank's own: they change what the rank writes for its own
attention and combine, not what it pushes.

What an operator sees when a rank's peer never makes a step's launch (its process ended, or it failed in the
step): the launch waits for every rank's push inside the kernel, so the step does not return. After
``2**31 - 1`` polls, about 11 minutes on a GB300, the kernel counts the timeout in the workspace's state
(``ws.state[3]``) and traps, and the rank's next CUDA call that waits for the device raises ``CUDA error:
unspecified launch failure`` (a decode graph replays the same kernel). The pack and the merge trap the same way
after the ``2**26`` polls of their flag wait, which is seconds. A server whose launcher ends every rank when one
exits is not left waiting.
"""

from __future__ import annotations

import functools
import os
import time
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_key_shard import (
    KEY_SHARD_PUSH_FIRST_MAX_ROWS,
    KEY_SHARD_TOKENS_PER_BLOCK,
    KeyShardPushFirst,
    key_shard_push_first,
    key_shard_push_first_announced,
    key_shard_push_first_compile,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_push_merge,
)
from tensorrt_llm.logger import logger

#: The largest step, in generation rows, whose key-sharded decode Top-K runs as one launch: 1 to
#: ``KEY_SHARD_PUSH_FIRST_MAX_ROWS``. Unset, empty or 0 (the default): every step keeps the pack and the merge, and
#: nothing of the form is compiled. Every rank of a Helix CP group must run with the same value.
ENV_PUSH_FIRST_MAX_ROWS = "TRTLLM_K31_HELIX_KEY_SHARD_PUSH_FIRST_MAX_ROWS"

#: The dtype of the rows' rank-local KV bounds a step's launch writes the combine's no-op rows from: the engine's
#: (``helix_gen_zero_kv_bounds``).
_BOUNDS_DTYPE = torch.int32

#: The launches a step can make of the push-first kernel, as :func:`key_shard_push_first_compile` takes them: with
#: local token indices or paged-pool indices, each without and with the combine's no-op rows. Each is one binary,
#: compiled where the group's workspace is built.
_LAUNCHES: Tuple[Dict[str, Any], ...] = (
    dict(paged=False),
    dict(paged=True),
    dict(paged=False, bounds_dtype=_BOUNDS_DTYPE),
    dict(paged=True, bounds_dtype=_BOUNDS_DTYPE),
)


@functools.lru_cache(maxsize=1)
def helix_key_shard_push_first_max_rows() -> int:
    """The deployment's row bound of the push-first form (``ENV_PUSH_FIRST_MAX_ROWS``), 0 when it is off. Read
    once; a value that is not 0 to ``KEY_SHARD_PUSH_FIRST_MAX_ROWS`` raises."""
    value = os.environ.get(ENV_PUSH_FIRST_MAX_ROWS, "").strip()
    if not value:
        return 0
    try:
        rows = int(value)
    except ValueError:
        rows = -1
    if not 0 <= rows <= KEY_SHARD_PUSH_FIRST_MAX_ROWS:
        raise ValueError(
            f"{ENV_PUSH_FIRST_MAX_ROWS}={value!r}: expected 0 (off) or the largest step in rows, "
            f"1 to {KEY_SHARD_PUSH_FIRST_MAX_ROWS}"
        )
    return rows


class HelixKeyShardPushFirst:
    """The push-first form over one group's workspace, once the group agreed on it: the workspace's push-first
    part (``push``), the largest step in rows that takes the form (``rows``), the step shapes that keep the pack
    and the merge because a decode graph replays them (``packed``) and the kinds of step already logged
    (``logged``)."""

    __slots__ = ("push", "rows", "packed", "logged")

    def __init__(self, push: KeyShardPushFirst, rows: int) -> None:
        self.push = push
        self.rows = rows
        self.packed: set = set()
        self.logged: set = set()


def _device_holds(rows: int) -> bool:
    """Whether this process's device runs ``rows`` programs at once (one per SM at least): each row's program
    waits for the same row on the other ranks, so a step's programs must all be resident."""
    if not torch.cuda.is_available():
        return False
    device = torch.cuda.current_device()
    return torch.cuda.get_device_properties(device).multi_processor_count >= rows


def _compiled(world: int, top_k: int) -> bool:
    """Compile the push-first kernel for every launch a step of this group can make (``_LAUNCHES``), launching
    nothing; False, with a warning, where one does not compile."""
    start = time.perf_counter()
    try:
        for launch in _LAUNCHES:
            key_shard_push_first_compile(world, top_k, failing_only=True, **launch)
    except Exception as error:  # A failed compile must not stop the server: the group keeps the pack and the merge.
        logger.warning(
            f"Helix DSA indexer: the push-first key-sharded Top-K did not compile ({error!r})"
        )
        return False
    logger.info(
        f"Helix DSA indexer: push-first key-sharded Top-K kernels compiled ({len(_LAUNCHES)} launches in "
        f"{time.perf_counter() - start:.1f} s)"
    )
    return True


def helix_key_shard_push_first_announce(world: int, top_k: int) -> Dict[str, Tuple[int, bool]]:
    """What this rank tells its group of ``world`` ranks about the push-first form, as the keyword argument of the
    workspace builder (``rubin_dsa_key_shard_ws``): the switch's row bound, and whether this rank can run the form.
    Empty with the switch off: the builder's call is then the one it was.

    Called where the group's workspace is built (the group's first decode step, in the engine's warm-up and
    outside CUDA graph capture): the kernels compile here, so no decode step compiles one.
    """
    rows = helix_key_shard_push_first_max_rows()
    if not rows:
        return {}
    ready = _device_holds(rows) and _compiled(world, top_k)
    return {"push_first": (rows, ready)}


def helix_key_shard_push_first_agreed(ws) -> Optional[HelixKeyShardPushFirst]:
    """The push-first form over the group's workspace ``ws``, built with this rank's announcement
    (:func:`helix_key_shard_push_first_announce`), or None where the group keeps the pack and the merge on every
    step: the workspace has no room for the form's check words behind its layout (the allocation is the one of a
    deployment without the switch), or a rank cannot run the form. Every rank reads the same announcements, so
    every rank returns the same.

    Raises where a rank of the group runs without the switch or with another value: its steps would take the
    other form. A rank whose workspace has another size (its announcement then lies elsewhere in its buffer)
    reads as unset and raises the same way.
    """
    rows = helix_key_shard_push_first_max_rows()
    announced = key_shard_push_first_announced(ws)
    if announced is None:
        logger.warning(
            f"Helix DSA indexer: no room in the key-sharded workspace for the push-first form "
            f"({ENV_PUSH_FIRST_MAX_ROWS}={rows}); every step keeps the pack and the merge"
        )
        return None
    others = {rank: word for rank, word in enumerate(announced) if word is None or word[0] != rows}
    if others:
        seen = ", ".join(
            f"rank {rank}: {'unset' if word is None else word[0]}" for rank, word in others.items()
        )
        raise RuntimeError(
            f"{ENV_PUSH_FIRST_MAX_ROWS} must be the same on every rank of a Helix CP group: rank {ws.rank} "
            f"runs with {rows}, {seen} (unset: the rank runs without it, or built a key-sharded workspace of "
            f"another size)"
        )
    unready = [rank for rank, word in enumerate(announced) if not word[1]]
    push = key_shard_push_first(ws)
    if unready or push is None:
        logger.warning(
            f"Helix DSA indexer: rank(s) {unready or [ws.rank]} cannot run the push-first key-sharded Top-K; "
            f"every step keeps the pack and the merge"
        )
        return None
    state = HelixKeyShardPushFirst(push, min(rows, push.rows))
    logger.info(
        f"Helix DSA indexer: push-first key-sharded decode Top-K for generation-only steps of 1 to "
        f"{state.rows} rows ({ENV_PUSH_FIRST_MAX_ROWS}={rows}, agreed by {ws.world} CP ranks)"
    )
    return state


def helix_key_shard_push_first_step(
    shard,
    indexer,
    metadata,
    local: torch.Tensor,
    row_lens: torch.Tensor,
    decode_rows: torch.Tensor,
    counts: Optional[torch.Tensor],
    bounds: Optional[torch.Tensor],
    noop_rows: Optional[torch.Tensor],
) -> bool:
    """Run the pack and the merge of a key-sharded step as one launch and return True, or return False: the step
    keeps the pack and the merge.

    ``shard``: the group's key-sharded state, whose ``push_first`` is the agreed form; ``local`` and ``row_lens``:
    the step's local Top-K rows and row lengths, as the pack takes them; ``decode_rows``, ``counts``, ``bounds``
    and ``noop_rows``: the step's generation rows, the destination of their kept counts, the rows' rank-local KV
    bounds and the destination of the combine's no-op rows, as the merge takes them (the last two None where the
    merge writes no such rows). Where the attention call under way offered it (:func:`take_paged_top_k`), the rows
    are written as paged-pool indices.

    A step takes the form when it has no context request and at most the agreed rows, and the group has run its
    shape before: the first eager step of a shape keeps the pack and the merge, whose host wait covers a kernel
    that a rank compiles on first use. A shape captured in a decode graph before that keeps them on every step, as
    the graph replays them. All of this is the same on every rank of the group.

    The launch writes the no-op rows the merge writes, and they are handed to the call's combine as the merge's
    are (``hand_helix_noop_rows``). Over bounds that are not the engine's int32 it writes none and nothing is
    handed: the combine computes them. Like the paged indices this changes only what the rank writes for itself.
    """
    state = shard.push_first
    rows = decode_rows.shape[0]
    num_gen = metadata.num_generations
    shape = (num_gen, rows // num_gen, metadata.num_contexts)
    if rows > state.rows or metadata.num_contexts:
        return False
    if shape not in shard.synced:
        if torch.cuda.is_current_stream_capturing():
            state.packed.add(shape)
        return False
    if shape in state.packed:
        return False
    offer = getattr(indexer, "_k31_paged_top_k", None)
    paged = None if offer is None else offer.take(metadata, rows)
    if noop_rows is not None and not (bounds.dtype == _BOUNDS_DTYPE and bounds.is_contiguous()):
        # Not a launch compiled ahead (``_LAUNCHES``), and no step compiles one.
        bounds = noop_rows = None
    rubin_dsa_key_shard_push_merge(
        local,
        row_lens,
        decode_rows,
        counts,
        bounds,
        noop_rows,
        shard.ws,
        state.push,
        paged,
        failing_only=True,
    )
    if noop_rows is not None:
        metadata.hand_helix_noop_rows(noop_rows)
    kind = (
        rows,
        torch.cuda.is_current_stream_capturing(),
        paged is not None,
        noop_rows is not None,
    )
    if kind not in state.logged:
        # Once per kind of step: a server's log then shows which steps took the form, and how.
        state.logged.add(kind)
        logger.info(
            f"Helix DSA indexer: push-first key-sharded decode Top-K on a step of {rows} rows "
            f"({'captured in a decode graph' if kind[1] else 'eager'}, "
            f"{'paged-pool' if kind[2] else 'local'} indices, "
            f"{'with' if kind[3] else 'without'} the combine's no-op rows)"
        )
    return True


class _PagedTopK:
    """One attention call's offer to take its generation Top-K rows as paged-pool indices from the indexer's fill
    (``backend``'s call; ``taken`` once a fill wrote them)."""

    __slots__ = ("backend", "taken")

    def __init__(self, backend) -> None:
        self.backend = backend
        self.taken = False

    def take(self, metadata, rows: int) -> Optional[tuple]:
        """``(req_idx, block_table, page_stride, layer_base)`` of the call's pool view, which the fill's launch
        converts with (``rubin_dsa_key_shard_push_merge``), or None where the view is not the one the launch
        reads: the backend then converts the rows as before."""
        metadata._ensure_pool_view_cached()
        req_idx = metadata._cached_req_idx_gen
        block_table = metadata._cached_block_table_gen
        if not (
            metadata._cached_tokens_per_block == KEY_SHARD_TOKENS_PER_BLOCK
            and req_idx.dtype == torch.int32
            and req_idx.is_contiguous()
            and req_idx.shape[0] >= rows
            and block_table.dtype == torch.int32
            and block_table.dim() == 2
            and block_table.stride(1) == 1
        ):
            return None
        page_index_scale, layer_offset = (
            metadata.kv_cache_manager.get_primary_pool_page_index_params(
                self.backend.get_local_layer_idx(metadata)
            )
        )
        self.taken = True
        return (
            req_idx,
            block_table,
            page_index_scale * KEY_SHARD_TOKENS_PER_BLOCK,
            layer_offset * KEY_SHARD_TOKENS_PER_BLOCK,
        )


def _paged_call(backend, metadata, forward_args) -> bool:
    """Whether nothing but the conversion to paged-pool indices reads the local Top-K rows of ``backend``'s
    prediction under way: a generation-only call that publishes no shared Top-K, without KV offload or
    mixed-precision high rows, outside the MTP draft loop, whose indexer keeps no prior of the rows."""
    indexer = backend.indexer
    return bool(
        forward_args.attention_input_type == AttentionInputType.generation_only
        and metadata.shared_topk_indices is None
        and not backend.sparse_params.enable_kv_cache_offload
        and not metadata.has_mixed_precision_high_rows
        and not metadata.in_mtp_draft_loop
        and not indexer.mtp_index_share
        and not indexer.top_k.needs_gvr_prior
    )


def take_paged_top_k(backend) -> None:
    """Let ``backend``'s sparse prediction take its generation Top-K rows as paged-pool indices from the indexer's
    fill, where the fill is the push-first launch (:func:`helix_key_shard_push_first_step`).

    The engine backend converts the indexer's rows to paged-pool indices after the indexer returns
    (``_remap_topk_to_global``, one launch). Around a prediction whose local rows nothing else reads
    (:func:`_paged_call`) this offers the fill the call's pool view (``indexer._k31_paged_top_k``); a fill that
    takes it writes the integers that conversion gives, and the conversion then returns the rows as they are.
    Every other prediction, and every fill that does not take the offer, is the engine's.
    """
    indexer = getattr(backend, "indexer", None)
    if indexer is None:
        return
    predict = backend.sparse_attn_predict
    remap = backend._remap_topk_to_global

    def sparse_attn_predict(q, k, metadata, forward_args):
        if not _paged_call(backend, metadata, forward_args):
            return predict(q, k, metadata, forward_args)
        indexer._k31_paged_top_k = _PagedTopK(backend)
        try:
            return predict(q, k, metadata, forward_args)
        finally:
            indexer._k31_paged_top_k = None

    def remap_topk_to_global(topk_indices, metadata, is_generation):
        offer = indexer._k31_paged_top_k
        if offer is not None and offer.taken:
            return topk_indices
        return remap(topk_indices, metadata, is_generation)

    indexer._k31_paged_top_k = None
    backend.sparse_attn_predict = sparse_attn_predict
    backend._remap_topk_to_global = remap_topk_to_global

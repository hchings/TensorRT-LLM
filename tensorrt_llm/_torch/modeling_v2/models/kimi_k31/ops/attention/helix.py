# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helix attention over CP-owned target and draft pages.

The general target's Helix context parallelism follows the engine's Helix support for Kimi K3, functional only: the
causal LM's mapping swap (:func:`setup_helix_mappings`), the engine attention backend of each MLA layer
(:func:`create_helix_attention`, :func:`helix_mla_attention`, with :func:`helix_mla_predict` for a caller that
predicts a call's Top-K ahead of it) and the CP combines below. The mapping swap, the target
combine and its zero-KV masks are the engine's Kimi K3 / MLA code, copied here; the attention backend is the engine's.
The engine's DSA metadata runs Helix through ``HelixDSAMetadataMixin`` (:class:`K31HelixDSAMetadata`, declared by
:class:`K31HelixDSABackend`), and the engine indexer's decode Top-K takes the Helix merge of the CP ranks' selections
(:func:`_take_helix_decode_top_k`): the key-sharded merge where the deployment and the step allow it
(:func:`_helix_key_shard_top_k`), else an all-gather of the ranks' candidate scores. Only a deployment with Helix CP
(``mapping.has_cp_helix()``) imports this module.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import time
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.attention.backends.interface import GraphVariant, merge_attention_forward_args
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.distributed import HelixAllToAllNative, alltoall_helix
from tensorrt_llm._torch.distributed.ops import cp_allgather
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_kernels import (
    prewarm_fused_dsa_helix_decode_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_key_shard import (
    KEY_SHARD_TOKENS_PER_BLOCK,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention._rubin_dsa_indexer_plan import (
    compute_slot_mappings,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    MAX_N_TILE,
    cute_dsl_fp8_paged_mqa_logits,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_attention import (
    _write_identity_rope_values,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import (
    K31Indexer,
    gvr_topk_device,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
    _fp4_max_n_tile,
    _fp4_paged_mqa_logits_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
    HelixDSAMetadataMixin,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.get_paged_mqa_logits_metadata import (
    SCHEDULE_BLOCK_KV,
    get_paged_mqa_logits_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix_key_shard_push_first import (
    helix_key_shard_push_first_agreed,
    helix_key_shard_push_first_announce,
    helix_key_shard_push_first_max_rows,
    helix_key_shard_push_first_step,
    take_paged_top_k,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_decode_gvr import (
    indexer_topk_decode_gvr,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
    rubin_dsa_key_shard_merge,
    rubin_dsa_key_shard_pack,
    rubin_dsa_key_shard_sync,
    rubin_dsa_key_shard_ws,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_fused_dsa_helix_decode_metadata import (
    rubin_fused_dsa_helix_decode_metadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_merge_helix_topk import (
    rubin_merge_helix_topk,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_topk_decode_cute import (
    rubin_topk_decode_cute,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
    HelixDraftShard,
    combine_helix_partials,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite
from tensorrt_llm._torch.utils import helix_local_len
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig
    from tensorrt_llm.mapping import Mapping


def _helix_zero_kv_mask(
    attn_metadata: AttentionMetadata,
    num_tokens: int,
    *,
    seq_start: int = 0,
    num_seqs: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Return a per-token bool mask marking tokens with zero local KV on this CP rank.

    These tokens belong to sequences for which this rank owns no KV blocks. Since
    kv_lens_cuda is per-sequence, it is expanded to per-token using the
    seq_lens_cuda query lengths, which stays correct when a sequence spans
    multiple tokens (e.g. speculative decoding). The buffers are static and
    output_size is passed to repeat_interleave, so the mask is CUDA-graph safe.
    Returns None when a length buffer is unavailable.

    Args:
        attn_metadata: Attention metadata holding the length buffers.
        num_tokens: Number of tokens covered by partial_o; used as the static
            output_size of the per-token expansion.
        seq_start: Index of the first sequence covered by partial_o. Defaults to
            0 for generation-only callers; MLA passes num_contexts to select the
            generation slice.
        num_seqs: Number of sequences covered by partial_o. Defaults to all
            sequences after seq_start.
    """
    kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
    seq_lens = getattr(attn_metadata, "seq_lens_cuda", None)
    if kv_lens is None or seq_lens is None:
        return None
    if num_seqs is None:
        num_seqs = attn_metadata.num_seqs - seq_start
    seq_slice = slice(seq_start, seq_start + num_seqs)
    per_seq_mask = kv_lens[seq_slice] == 0
    return torch.repeat_interleave(per_seq_mask, seq_lens[seq_slice], output_size=num_tokens)


def helix_gen_zero_kv_mask(
    attn_metadata: AttentionMetadata, num_tokens: int
) -> Optional[torch.Tensor]:
    """Per-token mask of the ``num_tokens`` generation tokens this CP rank owns no KV for.

    Used by the Helix generation combine (``_helix_post_process``) to make those rows a
    no-op. It only depends on the step's metadata, so callers may compute it ahead of the
    attention.
    """
    helix_kv_bounds = getattr(attn_metadata, "helix_kv_bounds", None)
    if helix_kv_bounds is not None and getattr(attn_metadata, "_helix_spec_tokens_valid", False):
        # Speculative verify groups: KV ownership is per-TOKEN. A rank
        # owning only the tail page of a group has zero visible KV for
        # the group's leading tokens while its per-sequence kv_len is
        # nonzero, so the per-sequence mask below misses those rows.
        # Their decode rows are fully masked with a finite sentinel,
        # making partial_o an average over (possibly uninitialized)
        # pool values; the combine multiplies by corr = 0 and
        # 0 * NaN would poison the token on every CP rank — sanitize
        # by the per-token bound instead.
        return helix_kv_bounds[:num_tokens] == 0
    # MLA processes only the generation token slice, so build the mask
    # from [num_contexts, num_seqs). Skip this expansion when the more
    # precise per-token bounds above are valid.
    return _helix_zero_kv_mask(
        attn_metadata,
        num_tokens,
        seq_start=attn_metadata.num_contexts,
        num_seqs=attn_metadata.num_generations,
    )


def helix_gen_zero_kv_bounds(
    attn_metadata: AttentionMetadata, num_tokens: int
) -> Optional[torch.Tensor]:
    """The int32 rank-local KV bound of each of the ``num_tokens`` generation rows, where one tensor of the step's
    metadata holds them row by row: ``helix_gen_zero_kv_mask`` is then ``bounds == 0``, value for value.

    The per-token bounds of verify groups, as that mask reads them; else, on a step of one row per generation
    request (``num_tokens`` rows of as many requests, each of which has a row), the requests' local KV lengths.
    None where the mask is an expansion over several rows per request, or absent.
    """
    helix_kv_bounds = getattr(attn_metadata, "helix_kv_bounds", None)
    if helix_kv_bounds is not None and getattr(attn_metadata, "_helix_spec_tokens_valid", False):
        return helix_kv_bounds[:num_tokens]
    kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
    if (
        kv_lens is None
        or getattr(attn_metadata, "seq_lens_cuda", None) is None
        or num_tokens != attn_metadata.num_generations
    ):
        return None
    start = attn_metadata.num_contexts
    return kv_lens[start : start + num_tokens]


def _helix_sanitize_empty_kv(
    partial_o: torch.Tensor,
    softmax_stats: torch.Tensor,
    zero_kv_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Force zero-local-KV rows to a no-op contribution for the Helix combine.

    A CP rank that owns no KV blocks for a token attends to zero keys, so the
    attention kernel normalizes by a zero softmax sum and yields NaN. The combine
    weights each rank by sum * exp(max - global_max), so such rows must contribute
    softmax_stats of (-inf, 0) and a zeroed partial_o to act as a no-op. The rows
    are selected by zero_kv_mask, which is robust regardless of what the kernel
    wrote. Passing None disables sanitization.

    Args:
        partial_o: Partial attention output, shape [num_tokens, ...].
        softmax_stats: Per (token, head) (max, sum), shape [num_tokens, num_heads, 2].
        zero_kv_mask: Bool tensor of shape [num_tokens], True where this rank has
            zero local KV.
    """
    if zero_kv_mask is None:
        return partial_o, softmax_stats
    num_tokens = partial_o.shape[0]
    mask = zero_kv_mask[:num_tokens].view(-1, 1)
    # masked_fill overwrites masked rows regardless of their current (possibly NaN)
    # value and is CUDA-graph safe due to static shapes.
    partial_o = partial_o.masked_fill(mask, 0.0)
    sm_max = softmax_stats[..., 0].masked_fill(mask, float("-inf"))
    sm_sum = softmax_stats[..., 1].masked_fill(mask, 0.0)
    softmax_stats = torch.stack([sm_max, sm_sum], dim=-1)
    return partial_o, softmax_stats


def _helix_nccl_pre_alltoall_eager(
    partial_o: torch.Tensor,
    softmax_stats: torch.Tensor,
    zero_kv_mask: Optional[torch.Tensor],
    cp_size: int,
) -> List[torch.Tensor]:
    """Sanitize zero-local-KV rows and reformat into the alltoall send layout.

    ``_helix_sanitize_empty_kv`` followed by the transpose and split into the
    all-to-all layout. Both live in one compiled region
    so inductor folds the fill into the transposed store instead of writing
    ``partial_o`` and reading it straight back. Dynamo inlines the call, so the
    sanitize has exactly one definition and the fusion is unaffected.

    """
    partial_o, softmax_stats = _helix_sanitize_empty_kv(partial_o, softmax_stats, zero_kv_mask)
    chunks = []
    for t in (partial_o, softmax_stats):
        t = t.transpose(1, 0).contiguous()
        chunks.extend(torch.split(t, t.shape[0] // cp_size))
    return chunks


def _helix_nccl_post_alltoall_eager(gathered: List[torch.Tensor]) -> List[torch.Tensor]:
    """Reformat the gathered partials into the helix_post_process layout."""
    return [t.transpose(1, 2).contiguous() for t in gathered]


def _helix_post_process(
    partial_o: torch.Tensor,
    softmax_stats: torch.Tensor,
    mapping: Mapping,
    num_heads_tp_cp: int,
    value_dim: int,
    aux_stream: Optional[torch.cuda.Stream] = None,
    ln_events: Optional[list] = None,
    zero_kv_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Helix CP post-processing: all-to-all exchange and combine partial
    attention outputs across CP ranks.

    This is shared by both MHA (Attention) and MLA modules.  The only
    dimension that differs between the two callers is *value_dim*
    (``head_dim`` for MHA; for MLA ``kv_lora_rank``, or ``v_head_dim`` when
    the V up-projection runs before the exchange).

    zero_kv_mask marks tokens this CP rank owns no KV for; those rows are forced
    to a no-op contribution before the exchange, exactly once per backend:
      NCCL     in _helix_nccl_pre_alltoall_eager, with the reformat
      fifo v2  in the all-to-all sender, while the entry is in shared memory
      fifo v1  here, via _helix_sanitize_empty_kv

    When *aux_stream* and *ln_events* are provided the two
    ``.contiguous()`` calls in the FIFO-v1 path are overlapped on
    separate CUDA streams for better performance.

    The NCCL path's reformats run eagerly: the MLA layers meet new shapes in the middle of a multi-rank forward,
    where a compile loads a module while the other ranks already wait in the NCCL all-to-all, and that load can
    block every rank.
    """
    if mapping.cp_config.get("use_nccl_for_alltoall", True):
        chunks = _helix_nccl_pre_alltoall_eager(
            partial_o, softmax_stats, zero_kv_mask, mapping.cp_size
        )
        gathered = alltoall_helix(chunks, mapping.cp_group)
        gathered = _helix_nccl_post_alltoall_eager(gathered)
        return torch.ops.trtllm.helix_post_process(gathered[0], gathered[1], 1.0)
    else:
        # FIFO-based implementation using MNNVL workspace.
        helix = HelixAllToAllNative.get(mapping)
        num_tokens = partial_o.shape[0]
        cp_size = mapping.cp_size
        fifo_version = mapping.cp_config.get("fifo_version", 2)

        if fifo_version == 1:
            partial_o, softmax_stats = _helix_sanitize_empty_kv(
                partial_o, softmax_stats, zero_kv_mask
            )

            def reshape_o():
                return (
                    partial_o.view(num_tokens, cp_size, num_heads_tp_cp, value_dim)
                    .transpose(1, 2)
                    .contiguous()
                )

            def reshape_s():
                return (
                    softmax_stats.view(num_tokens, cp_size, num_heads_tp_cp, 2)
                    .transpose(1, 2)
                    .contiguous()
                )

            if aux_stream is not None and ln_events is not None:
                partial_o, softmax_stats = maybe_execute_in_parallel(
                    reshape_o,
                    reshape_s,
                    ln_events[0],
                    ln_events[1],
                    aux_stream,
                )
            else:
                partial_o = reshape_o()
                softmax_stats = reshape_s()

            partial_o_out, softmax_stats_out = helix.alltoall_native(partial_o, softmax_stats)
            return torch.ops.trtllm.helix_post_process_native(
                partial_o_out, softmax_stats_out, 1.0, 2
            )
        else:
            # fifo_v2: one entry is one token, and the sender already streams
            # every byte through shared memory, so the sanitize rides along
            # there instead of 6 separate elementwise kernels (~40% of the block).
            partial_o = partial_o.view(num_tokens, cp_size, num_heads_tp_cp * value_dim)
            softmax_stats = softmax_stats.view(num_tokens, cp_size, num_heads_tp_cp * 2)
            partial_o_out, softmax_stats_out = helix.alltoall_native(
                partial_o,
                softmax_stats,
                None if zero_kv_mask is None else zero_kv_mask[:num_tokens],
            )
            gathered_o = partial_o_out.view(num_tokens, cp_size, num_heads_tp_cp, value_dim)
            gathered_stats = softmax_stats_out.view(num_tokens, cp_size, num_heads_tp_cp, 2)
            return torch.ops.trtllm.helix_post_process_native(gathered_o, gathered_stats, 1.0, 1)


def _setup_helix_mappings(
    self: "torch.nn.Module",
    model_config: ModelConfig,
    cfg: "PretrainedConfig",
    spec_config: Optional["DecodingBaseConfig"],
) -> None:
    """Validate helix preconditions and stage the dual-mapping swap.

    DeepseekV3 pattern: the MLA layers keep the CP original; everything
    else is built against the repurposed mapping (CP ranks become TP
    ranks). Sets ``mapping_with_cp`` (restored after construction) and
    ``_repurposed_tp_mapping`` (load_weights shard selection); both stay
    None outside helix.
    """
    self.mapping_with_cp = None
    self._repurposed_tp_mapping = None
    if not model_config.mapping.has_cp_helix():
        return
    # Helix + attention DP = helix_a2a: KDA keeps head-TP state across the
    # CP group (every CP rank holds the same requests) and only the MoE
    # layers run attention-DP on ceil(T / cp) token rows each.
    if model_config.mapping.enable_attention_dp and model_config.mapping.tp_size != 1:
        raise NotImplementedError(
            "Kimi K3 helix with enable_attention_dp requires tp_size=1 "
            f"(got tp_size={model_config.mapping.tp_size}): KDA and MLA are "
            "head-TP over the CP group, so there is no request-level DP to add."
        )
    if spec_config is not None:
        # Standalone block drafters use the V2 superblock ledger for
        # page ownership and CTX-to-GEN transfer.
        if not (spec_config.spec_dec_mode.is_dspark() or spec_config.spec_dec_mode.is_dflash()):
            raise ValueError(
                "Kimi K3 helix supports speculative decoding only with "
                f"DSpark or MLA DFlash2 (standalone drafter); got "
                f"{spec_config.decoding_type!r}."
            )
        # The SpeculationGate acceptance-rate trip permanently disables
        # speculation mid-flight while enable_spec_decode stays True;
        # in-flight helix requests then fall into the plain generation
        # loop whose position math (total_input_len_cp +
        # py_decoding_iter - 1) is stale once any draft token was
        # accepted -> silently wrong RoPE positions and KV slots. Reject
        # the trip wires until that loop is helix-group aware.
        if (
            spec_config.acceptance_rate_window_size is not None
            or spec_config.acceptance_rate_threshold is not None
        ):
            raise ValueError(
                "Kimi K3 helix does not support the speculation "
                "acceptance-rate gate (acceptance_rate_window_size / "
                "acceptance_rate_threshold): dynamically disabling "
                "speculation mid-flight leaves helix requests on a "
                "single-token position formula."
            )
        # max_concurrency is the same trip wire by another name: the
        # drafter re-evaluates should_use_spec_decode on every scheduling
        # iteration and flips enable_spec_decode off as soon as the active
        # batch exceeds the cap. In-flight helix requests then take the
        # plain generation loop, whose position formula counts ITERATIONS
        # (total_input_len_cp + py_decoding_iter - 1) rather than
        # committed tokens, so it is stale by however many draft tokens
        # were accepted -- a wrong RoPE position, and across a ledger page
        # boundary a KV write to the wrong CP rank. Mirror the drafter's
        # own "unset" test (Drafter.should_use_spec_decode returns True
        # when max_concurrency is None) so an unset value is not rejected.
        if spec_config.max_concurrency is not None:
            raise ValueError(
                "Kimi K3 helix does not support the speculation "
                "concurrency cutoff (max_concurrency): disabling "
                "speculation above the cap leaves in-flight helix "
                "requests on a position formula that assumes one "
                "committed token per iteration, which accepted draft "
                "tokens break."
            )
        # draft_len_schedule is the user-facing alternative to
        # max_concurrency (llm_args rejects setting both) and reaches the
        # same end by a route that does not go through
        # should_use_spec_decode at all: py_executor turns speculation off
        # directly once the schedule yields draft_len 0 for the active
        # batch size. Guarding only max_concurrency would leave this door
        # open. Skip the schedule that llm_args synthesized from
        # max_concurrency, so a config that set only that field raises the
        # message above naming the field the user actually wrote.
        if (
            spec_config.draft_len_schedule is not None
            and not spec_config._translated_from_max_concurrency
        ):
            raise ValueError(
                "Kimi K3 helix does not support the dynamic draft-length "
                "schedule (draft_len_schedule): a batch size past the "
                "last entry drops the draft length to 0 and turns "
                "speculation off mid-run, leaving in-flight helix "
                "requests on a position formula that assumes one "
                "committed token per iteration."
            )
    cp = model_config.mapping.cp_size
    repurposed_tp = model_config.mapping.tp_size * cp
    if cfg.num_attention_heads % repurposed_tp != 0:
        raise ValueError(
            f"Kimi K3 helix requires tp_size*cp_size ({repurposed_tp}) "
            f"to divide the MLA head count ({cfg.num_attention_heads})."
        )
    # MoE splits apply to the repurposed tp*cp group (helix
    # moe_world_size = tp*cp); default EP-only. The Mapping constructor
    # skips its product check when both sizes are 1, so validate here.
    moe_ep = repurposed_tp
    if model_config.mapping.moe_tp_ep_user_specified:
        moe_tp = model_config.mapping.moe_tp_size
        moe_ep = model_config.mapping.moe_ep_size
        if moe_tp * moe_ep != repurposed_tp:
            raise ValueError(
                f"Kimi K3 helix: moe_tensor_parallel_size ({moe_tp}) x "
                f"moe_expert_parallel_size ({moe_ep}) must equal "
                f"tp_size*cp_size ({repurposed_tp}): MoE runs on the "
                "repurposed tp*cp group."
            )
    if cfg.num_experts and cfg.num_experts % moe_ep != 0:
        raise ValueError(
            f"Kimi K3 helix requires the MoE EP size ({moe_ep}) to "
            f"divide the routed expert count ({cfg.num_experts}): each "
            "EP rank of the repurposed tp*cp group holds whole experts."
        )
    self.mapping_with_cp = copy.deepcopy(model_config.mapping)
    repurposed = model_config.mapping.repurpose_helix_cp_to_tp()
    # repurpose passes resolved moe sizes, which the Mapping constructor
    # mistakes for user-specified values; restore the flag.
    repurposed.moe_tp_ep_user_specified = self.mapping_with_cp.moe_tp_ep_user_specified
    # load_weights shard selection must use this tp_rank; the restored
    # CP original's tp_rank is 0 on every rank.
    self._repurposed_tp_mapping = repurposed
    model_config._frozen = False
    model_config.mapping = repurposed
    # Side-channel for the MLA layers (avoids threading a kwarg through
    # every intermediate signature).
    model_config._helix_mapping_with_cp = self.mapping_with_cp
    model_config._frozen = True


def helix_combine_noop_rows(metadata, rows: int) -> Optional[torch.Tensor]:
    """The bool mask of the ``rows`` generation rows this CP rank contributes nothing to in the Helix combine, or
    None where the step has no such mask: this rank's zero-KV rows and the rows whose Top-K kept nothing.

    Where the Top-K merge of the attention call under way wrote those rows beside its kept counts, the mask is the
    merge's (``take_helix_noop_rows``: the same values, with no launch here); else it is computed from the step's
    bounds and the rows' kept counts."""
    take = getattr(metadata, "take_helix_noop_rows", None)
    if take is not None:
        merged = take(rows)
        if merged is not None:
            return merged
    empty = helix_gen_zero_kv_mask(metadata, rows)
    sparse_empty = getattr(metadata, "helix_sparse_empty_rows", None)
    if sparse_empty is not None:
        sparse_empty = sparse_empty(rows)
        if sparse_empty is not None:
            empty = sparse_empty if empty is None else empty | sparse_empty
    return empty


class HelixTargetCombine(OpWrapper):
    """Drop padded query heads, exchange CP partials, and return this rank's head shard."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="96 real heads padded to 128 before a CP4 exchange",
            spec=dict(heads=96, padded=128, cp=4),
        ),
    )
    note = "Uses the engine Helix exchange, including empty-shard sanitization."

    def __call__(self, partial, stats, mapping, heads, latent_dim, metadata, stream, events):
        rows = partial.shape[0]
        partial = partial.view(rows, -1, latent_dim)[:, :heads].contiguous().view(rows, -1)
        stats = stats[:, :heads].contiguous()
        return _helix_post_process(
            partial,
            stats,
            mapping,
            heads // mapping.cp_size,
            latent_dim,
            stream,
            events,
            zero_kv_mask=helix_combine_noop_rows(metadata, rows),
        )

    def reference(self, partials, stats, cp_rank):
        """Combine rank-ordered normalized partials with natural-log maxima and exp sums."""
        maxima, sums = stats[..., 0], stats[..., 1]
        maximum = maxima.amax(dim=0, keepdim=True)
        weights = (maxima - maximum).exp().nan_to_num(0) * sums
        weights = weights / weights.sum(dim=0).clamp_min(torch.finfo(torch.float32).tiny)
        output = (partials.float().nan_to_num(0) * weights[..., None]).sum(dim=0)
        width = output.shape[1] // partials.shape[0]
        return output[:, cp_rank * width : (cp_rank + 1) * width].to(partials.dtype)


class HelixDraftAttention(OpWrapper):
    """Sliding-window MLA over manager-owned context shards and a transient proposed block.

    Query is [batch * block, heads, latent + rope]. Pool is [pages, page_size, latent + rope].
    Only window rows are gathered; the persistent cache never has a replicated full-history arena.
    """

    ARCHS = frozenset()
    CELLS = tuple(
        Cell(
            why="CP4 empty shards, partial pages and window crossing", spec=dict(block=width, cp=4)
        )
        for width in (5, 8)
    )
    note = "Eager FP32 attention and CP all-gather; CUDA graphs are not supported."

    def __call__(
        self, query, pool, tables, lengths, block_kv, block, window, scale, latent_dim, mapping
    ):
        batch = lengths.numel()
        device = query.device
        past = lengths[:, None] + torch.arange(1 - window, 0, device=device)
        future = lengths[:, None] + torch.arange(block, device=device)
        shard = HelixDraftShard(mapping.cp_size, mapping.cp_rank, pool.shape[1])
        slots, owned = shard.local_slots(past.clamp_min(0))
        valid = owned & (past >= 0)
        slots = slots.masked_fill(~valid, 0)
        pages = tables.gather(1, slots // pool.shape[1])
        # Convert before indexing for FP8 pools, whose advanced indexing is not supported everywhere.
        if pool.dtype == torch.float8_e4m3fn:
            context = (
                pool.view(torch.uint8)[pages, slots % pool.shape[1]]
                .view(torch.float8_e4m3fn)
                .float()
            )
        else:
            context = pool[pages, slots % pool.shape[1]].float()
        context.masked_fill_(~valid[..., None], 0)
        kv = torch.cat((context, block_kv.float().view(batch, block, -1)), dim=1)
        positions = torch.cat((past, future), dim=1)
        _, block_owned = shard.local_slots(future)
        visible = (positions[:, None] >= 0) & (positions[:, None] <= future[:, :, None])
        visible &= positions[:, None] > future[:, :, None] - window
        visible &= torch.cat((owned, block_owned), dim=1)[:, None]
        scores = (
            torch.einsum("bqhd,bkd->bqhk", query.float().view(batch, block, query.shape[1], -1), kv)
            * scale
        )
        scores.masked_fill_(~visible[:, :, None], -torch.inf)
        probs = scores.softmax(-1).nan_to_num(0)
        partial = (
            torch.einsum("bqhk,bkd->bqhd", probs, kv[..., :latent_dim])
            .reshape(query.shape[0], query.shape[1], latent_dim)
            .to(query.dtype)
        )
        lse = (scores.logsumexp(-1) / math.log(2)).reshape(query.shape[:2])
        return combine_helix_partials(
            cp_allgather(partial[None], mapping, dim=0), cp_allgather(lse[None], mapping, dim=0)
        )

    def reference(self, query, full_history, lengths, block_kv, block, window, scale, latent_dim):
        """Dense per-request attention, with no page layout or CP collectives."""
        outputs = []
        for row, history in enumerate(full_history):
            kv = torch.cat((history.float(), block_kv[row * block : (row + 1) * block].float()))
            qs = query[row * block : (row + 1) * block].float()
            for offset in range(block):
                end = int(lengths[row]) + offset + 1
                keys = kv[max(0, end - window) : end]
                probs = (qs[offset] @ keys.T * scale).softmax(-1)
                outputs.append(probs @ keys[:, :latent_dim])
        return torch.stack(outputs).to(query.dtype)


helix_target_combine = HelixTargetCombine()
helix_draft_attention = HelixDraftAttention()

#: Set to 0 to keep a Helix verify step's decode metadata on the engine's launch and the eager ownership pass.
_ENV_ONE_LAUNCH_METADATA = "TRTLLM_K31_HELIX_ONE_LAUNCH_METADATA"


@functools.lru_cache(maxsize=1)
def _helix_one_launch_metadata_enabled() -> bool:
    """Whether a Helix verify step may take its decode metadata from one launch (opt-out via env)."""
    value = os.environ.get(_ENV_ONE_LAUNCH_METADATA, "1")
    return value.strip().lower() not in ("0", "false", "no", "off")


#: Set to 1 to run the local Top-K of a small key-sharded decode Top-K step with a long request on the deterministic
#: GVR kernel (the rule below). Off by default: every step then keeps the radix kernel, and the server pays none of
#: the start-up cost (:func:`_helix_local_topk_graph_variant`).
_ENV_KEY_SHARD_GVR = "TRTLLM_K31_HELIX_KEY_SHARD_GVR"
#: The decode graph variant of a key-sharded step's local Top-K kernel: 0 the radix kernel, 1 the deterministic GVR.
HELIX_LOCAL_TOPK_GRAPH_VARIANT = "k31_helix_local_topk"
#: The key-sharded steps whose local Top-K runs on the deterministic GVR kernel: at most ``_KEY_SHARD_GVR_MAX_ROWS``
#: generation rows, with a request of which a CP rank holds at least ``_KEY_SHARD_GVR_MIN_KEYS`` keys. The radix
#: kernel's time follows the keys a row reads and the GVR's does not. GB300, each kernel alone inside a CUDA graph,
#: the Top-512 of 131,328-column rows, microseconds (radix / GVR) at 1,000, 8,000, 16,000, 32,000, 49,000 and 131,000
#: keys per row: 6 rows 5.0 / 9.6, 7.2 / 14.3, 8.8 / 9.0, 13.5 / 9.1, 18.5 / 9.2, 18.3 / 9.7; 12 rows 5.8 / 10.1,
#: 8.0 / 14.7, 9.2 / 9.6, 13.5 / 9.3, 16.9 / 9.4, 24.0 / 9.9. The two kernels select the same keys of a row but for
#: equal scores at its boundary, in another order; the push sorts a row's candidates and the merge certifies a row by
#: its candidates' scores, so the rows a step writes are the same with either.
_KEY_SHARD_GVR_MAX_ROWS = 12
_KEY_SHARD_GVR_MIN_KEYS = 20_000


@functools.lru_cache(maxsize=1)
def _helix_key_shard_gvr_enabled() -> bool:
    """Whether a key-sharded decode Top-K step may take its local Top-K on the deterministic GVR kernel (opt-in
    via env)."""
    return os.environ.get(_ENV_KEY_SHARD_GVR, "0").strip() == "1"


def _helix_one_launch_metadata_applies(md) -> bool:
    """Whether the refresh under way takes the Helix decode metadata from one launch
    (``rubin_fused_dsa_helix_decode_metadata``), asked where the engine takes its own one launch (a generation-only
    step on a cache manager): a verify step of uniform groups on per-token rows, whose indexer schedule the refresh
    rebuilds. The other steps keep the engine's launch and the eager ownership pass."""
    return (
        _helix_one_launch_metadata_enabled()
        and md.enable_helix
        and md._helix_spec_tokens_valid
        and md.use_expanded_buffers_for_mtp
        and not md.indexer_schedule_stale
        and md.num_ctx_tokens == 0
        and md.num_tokens == md.num_generations * md.gen_token_stride
        and not md.enable_ragged_verification
        and not md.is_ragged_verify
        and md._indexer_compress_ratio <= 1
    )


class K31HelixDSAMetadata(HelixDSAMetadataMixin, DSAtrtllmAttentionMetadata):
    """The DSA metadata of the general target under Helix CP: the engine's (``DSAtrtllmAttentionMetadata``), which the
    engine attention backend of the Helix MLA layers reads, with Helix CP (``HelixDSAMetadataMixin``) and, by
    lifecycle point:

    * init: whether the deployment's decode Top-K can be the key-sharded merge (``_helix_key_shard_served``), and on
      the metadata of a decode CUDA graph the local Top-K kernel the graph was captured with
      (``set_decode_graph_variant``, read by :func:`_helix_local_topk_long`);
    * the engine's warm-up, before serving: ``_prewarm_helix_one_launch_metadata`` compiles the one launch below for
      the steps the deployment can hold;
    * prepare input: ``_helix_prepare_step``, the step preparation on the rank-local KV lengths, and
      ``_helix_plan_verify_rows``, a verify step's per-token rows;
    * every KV-length refresh (after the input preparation's corrections and before each draft step):
      ``_apply_helix_gen_ownership``, the generation rows' indexer-K slots on the owning rank only, and
      ``helix_key_shard_next_n``, which merge the step's decode Top-K takes (``_helix_key_shard_next_n``). A verify
      step of uniform groups takes the engine's decode metadata and that ownership from one launch
      (``_run_fused_dsa_decode_metadata``);
    * attention call: the fork event of a prediction made ahead of the call, from the prediction to whatever
      records it (``hand_helix_fork_event``, ``take_helix_fork_event``; :func:`helix_mla_predict`).

    The engine methods it overrides only adapt to those methods, and are the engine's without Helix:
    ``__post_init__``, ``set_decode_graph_variant`` and ``decode_graph_variant`` (the engine's for every other
    variant), ``warmup_selfsampling_topk``, ``prepare``, ``prepare_for_spec_decode`` (with
    ``use_cute_dsl_paged_mqa_logits``), ``on_update_kv_lens`` and ``_run_fused_dsa_decode_metadata``.
    """

    # The expanded page table of the verify rows changes only when a request gains a page. While it merges into the
    # copy plan's pack, stage only its changed spans (HELIX_DECODE_COPIES lists the site in ``changed_span``).
    _changed_span_clamped_sites = frozenset(
        {CopySite.DSA_INDEXER_BLOCK_OFFSETS, CopySite.DSA_BLOCK_TABLE_EXPANDED}
    )

    #: Set while ``prepare_for_spec_decode`` plans a Helix verify step, whose rows the CuTe DSL paged logits cannot
    #: score.
    _dsl_logits_off = False
    #: Whether the deployment's decode Top-K can be the key-sharded merge: fixed at init.
    _helix_key_shard_served = False
    #: The rows per request of the step under way where the key-sharded merge serves its decode Top-K, else 0 (the
    #: all-gather merge): set on every KV-length refresh.
    helix_key_shard_next_n = 0
    #: The fork event of the prediction under way (``hand_helix_fork_event``), until it is taken; None otherwise.
    _helix_fork_event = None
    #: Whether the KV-length refresh under way took the decode metadata and the Helix ownership from one launch.
    _helix_one_launch_metadata = False
    #: Whether this object has logged its first one-launch refresh.
    _helix_one_launch_metadata_logged = False
    #: The block sizes of the one launch that the engine's warm-up compiled (``_prewarm_helix_one_launch_metadata``).
    _helix_one_launch_warm: frozenset = frozenset()
    #: The local Top-K kernel of the decode CUDA graph this metadata serves (``HELIX_LOCAL_TOPK_GRAPH_VARIANT``), set
    #: by the graph runner; None on a metadata that serves no such graph, whose steps decide on each call.
    _helix_local_topk_variant = None

    # --- init ---

    def __post_init__(self):
        super().__post_init__()
        self._helix_key_shard_served = _helix_key_shard_served(self)

    def set_decode_graph_variant(self, name: str, value: Optional[int]) -> None:
        if name == HELIX_LOCAL_TOPK_GRAPH_VARIANT:
            if value is not None and value not in (0, 1):
                raise ValueError(
                    f"{type(self).__name__} decode graph variant {name!r} expects 0, 1, or None, got {value!r}."
                )
            self._helix_local_topk_variant = value
            return
        super().set_decode_graph_variant(name, value)

    def decode_graph_variant(self, name: str) -> Optional[int]:
        if name == HELIX_LOCAL_TOPK_GRAPH_VARIANT:
            return self._helix_local_topk_variant
        return super().decode_graph_variant(name)

    # --- the engine's warm-up ---

    def warmup_selfsampling_topk(
        self, next_n: int, batch_sizes: Optional[List[int]] = None
    ) -> None:
        """The engine's metadata warm-up before serving, called with the tokens per request of a verify step and
        the CUDA-graph batch sizes: the engine's own, then the one launch of a Helix verify step's decode
        metadata."""
        super().warmup_selfsampling_topk(next_n, batch_sizes=batch_sizes)
        self._prewarm_helix_one_launch_metadata(next_n, batch_sizes)

    def _prewarm_helix_one_launch_metadata(
        self, next_n: int, batch_sizes: Optional[List[int]] = None
    ) -> None:
        """Compile the one launch of a Helix verify step's decode metadata (``_run_fused_dsa_decode_metadata``)
        before serving. Triton compiles its kernel by the block sizes of a step, which follow the number of
        requests: a warm-up forward compiles those of the steps it runs, and a step of another size would compile
        them at its first refresh, inside the serving loop. One launch per block-size triple covers every step of 1
        to ``max_num_sequences`` requests and of the CUDA-graph batch sizes, at ``next_n`` tokens per request, on
        scratch tensors as wide as this object's block table and 2D lengths. A warm-up that fails only logs."""
        if not (
            _helix_one_launch_metadata_enabled()
            and self.enable_helix
            and self.kv_cache_manager is not None
            and next_n > 1
            and not self.enable_ragged_verification
            and self._indexer_compress_ratio <= 1
        ):
            return
        block_offsets = getattr(self, "indexer_k_cache_block_offsets", None)
        kv_lens_2d = getattr(self, "kv_lens_cuda_2d", None)
        if block_offsets is None or kv_lens_2d is None:
            logger.info(
                "Helix one-launch decode metadata: the kernel compiles at the first verify step of each size (no "
                "step buffers to size it by at warm-up)"
            )
            return
        sizes = set(range(1, int(self.max_num_sequences or 1) + 1))
        sizes.update(int(size) for size in batch_sizes or ())
        index_head_dim = self.kv_cache_manager.index_head_dim
        use_fp4 = getattr(self.kv_cache_manager, "use_fp4", False)
        start = time.perf_counter()
        try:
            warm = prewarm_fused_dsa_helix_decode_metadata(
                block_offsets.device,
                sizes,
                int(next_n),
                max_blocks=block_offsets.shape[1],
                kv_lens_2d_width=kv_lens_2d.shape[1],
                tokens_per_block=self._tokens_per_block,
                index_head_dim=index_head_dim,
                quant_block_size=self.indexer_quant_block_size,
                data_bytes_per_token=index_head_dim // 2 if use_fp4 else index_head_dim,
            )
        except (
            Exception
        ) as error:  # A failed warm-up must not stop the server: the first steps compile instead.
            logger.warning(
                f"Helix one-launch decode metadata: the warm-up failed ({error!r}); the kernel compiles at the "
                "first verify step of each size"
            )
            return
        if not warm:
            return
        self._helix_one_launch_warm = frozenset(warm)
        logger.info(
            f"Helix one-launch decode metadata: {len(warm)} kernel variants compiled before serving in "
            f"{time.perf_counter() - start:.1f} s (rank {self.mapping.cp_rank}: steps of 1 to {max(sizes)} "
            f"requests, {int(next_n)} tokens each)"
        )

    # --- prepare input ---

    def _helix_prepare_step(self) -> None:
        """The engine's step preparation (``DSAtrtllmAttentionMetadata.prepare``) on the rank-local KV lengths of
        ``_helix_local_kv_lens`` instead of the engine's Helix lengths, then the Helix sparse rows."""
        self._validate_ragged_verification()
        if self.sparse_offload_state is not None:
            self._validate_dsa_sparse_offload_batch()
            self.kv_cache_manager.prepare_sparse_batch(self.request_ids)
        TrtllmAttentionMetadata.prepare(self)
        self._invalidate_pool_view_cache()

        # Get kv lengths
        assert self.kv_cache_params.use_cache is True, "DSA requires use_cache to be True"
        cached_token_lens = torch.tensor(
            self.kv_cache_params.num_cached_tokens_per_seq,
            dtype=torch.int,
            device="cpu",
        )
        kv_lens = self._helix_local_kv_lens(cached_token_lens)

        kv_lens = self._prepare_device_window_kv_lens(kv_lens)

        # For mla_rope_append_paged_kv_assign_q
        self.prepare_for_mla_rope_append(cached_token_lens, kv_lens)

        # Prepare to support skip indexer
        self.prepare_for_skip_indexer(kv_lens)

        # For indices conversion
        self.prepare_for_indices_conversion()

        # For indexer k cache
        self.prepare_for_indexer_k_cache()

        # For spec decode
        self.prepare_for_spec_decode(kv_lens)

        # Prepare metadata for indexer
        Indexer.prepare(metadata=self)

        if self.sparse_offload_state is not None:
            self.kv_cache_manager.prepare_sparse_offload(
                self.sparse_offload_state, self.request_ids, beam_width=self.beam_width
            )
        self._prepare_helix_sparse_rows(kv_lens)

    def prepare(self):
        if not self.enable_helix:
            super().prepare()
            return
        self._helix_prepare_step()

    def _helix_plan_verify_rows(self, kv_lens: torch.Tensor) -> None:
        """A Helix verify step's per-token (expanded) rows, when the engine's planning chose none: each verify token
        has its own rank-local KV bound (``helix_kv_bounds``), which the in-kernel next_n stagger cannot express. The
        rows start at the step's lengths and block table; the ownership pass sets their lengths and schedule from the
        bounds."""
        if self.use_expanded_buffers_for_mtp:
            return
        self.use_expanded_buffers_for_mtp = True
        gen_kv_lens = self.get_indexer_kv_lens(kv_lens[self.num_contexts : self.num_seqs])
        gen_kv_lens_expanded, num_tokens = self.expand_per_gen_token(gen_kv_lens)
        self.kv_lens_expanded_host[:num_tokens].copy_(gen_kv_lens_expanded)
        # As the engine's verify planning: through the step's copy plan, which may merge both uploads (and then clamps
        # the staged rows on the host instead of the device buffer).
        device_copy.copy(
            CopySite.DSA_KV_LENS_EXPANDED,
            self.kv_lens_expanded_cuda[:num_tokens],
            self.kv_lens_expanded_host[:num_tokens],
        )
        if self.kv_cache_manager is not None and self.num_generations > 0:
            max_len = self.host_indexer_k_cache_block_offsets.shape[1]
            gen_blocks = self.host_indexer_k_cache_block_offsets[
                self.num_contexts : self.num_seqs, :max_len
            ]
            expanded_blocks, _ = self.expand_per_gen_token(gen_blocks, dim=0)
            self.host_block_table_expanded[:num_tokens, :max_len].copy_(expanded_blocks)
            self._copy_clamped_rows(
                CopySite.DSA_BLOCK_TABLE_EXPANDED,
                self.block_table_expanded,
                self.host_block_table_expanded[:num_tokens],
                num_tokens,
            )

    @property
    def use_cute_dsl_paged_mqa_logits(self) -> bool:
        return not self._dsl_logits_off and super().use_cute_dsl_paged_mqa_logits

    def prepare_for_spec_decode(self, kv_lens: torch.Tensor):
        """The engine's verify planning; a Helix verify step plans without the CuTe DSL paged logits, which cannot
        score per-token bounds, and on per-token rows (``_helix_plan_verify_rows``)."""
        if not (self.enable_helix and self._helix_spec_tokens_valid):
            super().prepare_for_spec_decode(kv_lens)
            return
        self._dsl_logits_off = True
        try:
            super().prepare_for_spec_decode(kv_lens)
        finally:
            self._dsl_logits_off = False
        self._helix_plan_verify_rows(kv_lens)

    # --- every KV-length refresh ---

    def on_update_kv_lens(self, skip_indexer_schedule: bool = False) -> None:
        self._helix_one_launch_metadata = False
        super().on_update_kv_lens(skip_indexer_schedule=skip_indexer_schedule)
        if self.enable_helix and self.kv_cache_manager is not None and self.num_generations > 0:
            self._apply_helix_gen_ownership()
        self.helix_key_shard_next_n = _helix_key_shard_next_n(self)

    def _run_fused_dsa_decode_metadata(self):
        """The engine's one launch of a generation step's decode metadata. On a Helix verify step
        (``_helix_one_launch_metadata_applies``) the family's launch instead, which writes the same request indices
        and index pointers and, where the engine's launch writes generic values that the ownership pass replaces, the
        ownership pass's values: this rank's indexer-K slots (-1 for another rank's tokens) and the per-token
        bounds."""
        if not _helix_one_launch_metadata_applies(self):
            super()._run_fused_dsa_decode_metadata()
            return
        num_seqs = self.num_seqs
        if not self._helix_one_launch_metadata_logged:
            logger.info(
                "Helix one-launch decode metadata armed "
                f"(num_seqs={num_seqs}, num_tokens={self.num_tokens})."
            )
            self._helix_one_launch_metadata_logged = True
        index_head_dim = self.kv_cache_manager.index_head_dim
        use_fp4 = getattr(self.kv_cache_manager, "use_fp4", False)
        rubin_fused_dsa_helix_decode_metadata(
            self.seq_lens_cuda[:num_seqs],
            self.kv_lens_cuda[:num_seqs],
            self.indexer_k_cache_block_offsets,
            self.helix_local_slots,
            self.helix_kv_bounds,
            self.req_idx_per_token,
            self.slot_mapping_fp8,
            self.slot_mapping_scale,
            self.gen_kv_indptr,
            self.gen_cached_token_indptr,
            self.kv_lens_cuda_2d,
            self.kv_lens_expanded_cuda,
            num_tokens=self.num_tokens,
            width=min(self.gen_token_stride, self.kv_lens_cuda_2d.shape[1]),
            tokens_per_block=self._tokens_per_block,
            index_head_dim=index_head_dim,
            quant_block_size=self.indexer_quant_block_size,
            data_bytes_per_token=index_head_dim // 2 if use_fp4 else index_head_dim,
        )
        self._helix_one_launch_metadata = True

    def _apply_helix_gen_ownership(self) -> None:
        """Give generation rows this CP rank's indexer-K slot, or -1 (skipped) for tokens another rank owns; verify
        groups score one row per token against ``helix_kv_bounds``. Device-only with no host sync, so it can be
        captured."""
        num_ctx_tokens = self.num_ctx_tokens
        num_gen_tokens = self.num_tokens - num_ctx_tokens
        if num_gen_tokens <= 0:
            return
        if self._helix_one_launch_metadata:
            # The one launch wrote the slots and the bounds; the per-token schedule follows the bounds.
            get_paged_mqa_logits_metadata(
                self.kv_lens_expanded_cuda[:num_gen_tokens].view(-1, 1),
                SCHEDULE_BLOCK_KV,
                self.num_sms,
                self.scheduler_metadata_buffer_expanded,
            )
            return
        if self._helix_spec_tokens_valid:
            local = self.helix_local_slots[:num_gen_tokens].to(torch.int64)
            owned = local >= 0
            req_indices = self.req_idx_per_token[num_ctx_tokens : self.num_tokens].to(torch.int64)
        else:
            # One token per generation row; the active rank appends it locally.
            gen_kv_lens = self.kv_lens_cuda[self.num_contexts : self.num_seqs].to(torch.int64)
            local = gen_kv_lens - 1
            owned = ~self.helix_is_inactive_rank[: self.num_generations]
            req_indices = torch.arange(
                self.num_contexts, self.num_seqs, dtype=torch.int64, device=local.device
            )
        index_head_dim = self.kv_cache_manager.index_head_dim
        use_fp4 = getattr(self.kv_cache_manager, "use_fp4", False)
        fp8_indices, scale_indices = compute_slot_mappings(
            local.clamp(min=0),
            self.indexer_k_cache_block_offsets,
            req_indices,
            index_head_dim,
            self._tokens_per_block,
            self.indexer_quant_block_size,
            data_bytes_per_token=index_head_dim // 2 if use_fp4 else index_head_dim,
        )
        gen_rows = slice(num_ctx_tokens, self.num_tokens)
        self.slot_mapping_fp8[gen_rows] = torch.where(owned, fp8_indices, -1)
        self.slot_mapping_scale[gen_rows] = torch.where(owned, scale_indices, -1)

        if self._helix_spec_tokens_valid and self.use_expanded_buffers_for_mtp:
            # A rank may see no KV for a token (bound 0); scoring keeps at least
            # one row slot so the schedule never sees an all-empty batch, and
            # the indexer drops those rows' candidates (helix_spec_row_kv_lens).
            bounds = self.helix_kv_bounds[:num_gen_tokens]
            self.kv_lens_expanded_cuda[:num_gen_tokens].copy_(bounds.clamp(min=1))
            get_paged_mqa_logits_metadata(
                self.kv_lens_expanded_cuda[:num_gen_tokens].view(-1, 1),
                SCHEDULE_BLOCK_KV,
                self.num_sms,
                self.scheduler_metadata_buffer_expanded,
            )

    # --- attention call ---

    def hand_helix_fork_event(self, event: Optional[torch.cuda.Event]) -> None:
        """Hand the prediction under way the event its caller's other stream waits on (:func:`helix_mla_predict`,
        ``fork_event``), for the decode Top-K to record; None: nothing waits."""
        self._helix_fork_event = event

    def take_helix_fork_event(self) -> Optional[torch.cuda.Event]:
        """The event handed (``hand_helix_fork_event``), once: whoever takes it records it. None without one."""
        event, self._helix_fork_event = self._helix_fork_event, None
        return event


class K31HelixDSABackend(DSATrtllmAttention):
    """The DSA backend class the general targets declare under Helix CP (``RuntimeHooks.attention_backend_cls``): the
    Helix DSA metadata (:class:`K31HelixDSAMetadata`) and, besides the engine's decode graph variants, the local
    Top-K kernel of the key-sharded steps where the deployment opts in to the GVR
    (:func:`_helix_local_topk_graph_variant`); every other member is the engine backend class's, whose instances
    the MLA layers attend through (:func:`create_helix_attention`)."""

    Metadata = K31HelixDSAMetadata

    @classmethod
    def decode_graph_variants(
        cls,
        *,
        kv_cache_manager: Any,
        model: torch.nn.Module,
        mapping,
        sm_count_fn: Callable[[], int],
    ) -> List[GraphVariant]:
        variants = list(
            super().decode_graph_variants(
                kv_cache_manager=kv_cache_manager,
                model=model,
                mapping=mapping,
                sm_count_fn=sm_count_fn,
            )
        )
        local_topk = _helix_local_topk_graph_variant(
            kv_cache_manager=kv_cache_manager, mapping=mapping, allow_capture_passes=not variants
        )
        if local_topk is not None:
            variants.append(local_topk)
        return variants


def setup_helix_mappings(model, model_config, text_config, spec_config) -> None:
    """The Helix mapping swap of the Kimi K3 causal LM (:func:`_setup_helix_mappings`), on ``model`` (the target's
    causal LM).

    It checks the Helix preconditions, swaps ``model_config.mapping`` for
    the repurposed one (CP ranks become TP ranks: every layer but the MLA attention is built on it) and records the CP
    original in ``model.mapping_with_cp`` (restored after construction) and ``model_config._helix_mapping_with_cp``
    (read by the MLA layers), and the repurposed one in ``model._repurposed_tp_mapping`` (the weight loader's TP rank).
    """
    _setup_helix_mappings(model, model_config, text_config, spec_config)


def create_helix_attention(
    backend_name: str, layer_idx: int, num_heads: int, head_dim: int, **kwargs
):
    """The attention of a Helix MLA layer: the engine's backend for the layer's DSA parameters
    (``attention.backends.utils.create_attention``), which attends over this rank's CP-owned pages.

    Adapted to the family MLA in three ways. K3.1 is NoPE: the backend's RoPE table holds the identity and keeps it
    when it grows (``_ensure_rope_table_size``, also bound as ``ensure_rope_table_size``, the name the MLA's generation
    RoPE calls). Its indexer takes the rotated channels and key-norm epsilon of the family DSA parameters
    (:func:`_take_family_indexer_settings`), the family DSA ops' calls (:func:`_take_family_indexer_calls`) and the
    Helix decode Top-K (:func:`_take_helix_decode_top_k`). A call of the backend takes a sparse prediction made ahead
    of it (:func:`_take_predicted_top_k`). Where the deployment opts in to the push-first key-sharded Top-K
    (``helix_key_shard_push_first.py``), a prediction also takes its rows as paged-pool indices from that launch
    (``take_paged_top_k``); a bad value of the switch raises here.
    """
    backend = create_attention(backend_name, layer_idx, num_heads, head_dim, **kwargs)
    _install_identity_rope_table(backend)
    if getattr(backend, "indexer", None) is not None:
        _take_family_indexer_settings(backend.indexer, kwargs.get("sparse_params"))
        _take_family_indexer_calls(backend.indexer)
        _take_helix_decode_top_k(backend.indexer)
    if helix_key_shard_push_first_max_rows():
        take_paged_top_k(backend)
    _take_predicted_top_k(backend)
    return backend


def _take_predicted_top_k(backend) -> None:
    """Let ``backend``'s attention call take a sparse prediction made ahead of it.

    The engine backend predicts a call's sparse attention indices inside the call (``sparse_attn_predict``: the
    indexer's Top-K, under Helix this rank's share of the merged one, remapped to the latent pool). A caller with other
    work to launch beside the indexer predicts ahead instead (:func:`helix_mla_predict`) and hands the result to the
    call (:func:`helix_mla_partials`), which sets ``_k31_predicted_topk`` around it: the backend returns that where it
    would predict (the family attention's ``_k31_predicted_topk``, here on the engine backend).
    """
    predict = backend.sparse_attn_predict

    def sparse_attn_predict(q, k, metadata, forward_args):
        predicted = backend._k31_predicted_topk
        if predicted is not None:
            return predicted
        return predict(q, k, metadata, forward_args)

    backend._k31_predicted_topk = None
    backend.sparse_attn_predict = sparse_attn_predict


def _install_identity_rope_table(backend) -> None:
    """Identity values (cos 1, sin 0) in ``backend``'s RoPE table, its shape kept, and kept through every resize."""
    if backend.rotary_cos_sin is None:
        raise RuntimeError(
            "the Helix MLA backend has no RoPE table; check pos_embd_params has a rope dim > 0"
        )
    _write_identity_rope_values(backend.rotary_cos_sin)
    resize = backend._ensure_rope_table_size

    def identity_preserving_resize(required_max_positions: int) -> None:
        if required_max_positions <= backend.rope_params.max_positions:
            return
        resize(required_max_positions)
        _write_identity_rope_values(backend.rotary_cos_sin)

    backend._ensure_rope_table_size = identity_preserving_resize
    # The targets' MLA generation RoPE calls ``mqa.ensure_rope_table_size`` (the family DSA backend's name).
    backend.ensure_rope_table_size = identity_preserving_resize


def _take_family_indexer_settings(indexer, sparse_params) -> None:
    """The indexer settings the family DSA parameters (``K31DSAParams``) state, on the engine indexer, which is built
    with the MLA's rotated channels (``qk_rope_head_dim``) and DeepSeek-V3.2's key-norm epsilon (1e-6).

    ``index_k_norm_eps``, when set, is the key LayerNorm's epsilon. ``index_rope_dim`` 0 is a position-free indexer
    (K3.1's): no RoPE, and :func:`_position_free_qk_projection` passes each head's query and key unrotated, as two
    halves, to the fused concatenate + quantize. Any other set value must be the MLA's own rotated channels.
    """
    k_norm_eps = getattr(sparse_params, "index_k_norm_eps", None)
    if k_norm_eps is not None:
        indexer.k_norm.variance_epsilon = k_norm_eps
    rope_dim = getattr(sparse_params, "index_rope_dim", None)
    if rope_dim == 0:
        indexer.rope_dim = 0
        indexer.rotary_emb = None
        indexer._qk_projection_and_rope = functools.partial(_position_free_qk_projection, indexer)
    elif rope_dim is not None and rope_dim != indexer.rope_dim:
        raise ValueError(
            f"index_rope_dim {rope_dim}: the Helix MLA indexer rotates no channels or the MLA's "
            f"{indexer.rope_dim}"
        )


def _position_free_qk_projection(
    indexer, qr: torch.Tensor, indexer_k: torch.Tensor, position_ids: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The engine indexer's ``_qk_projection_and_rope`` without RoPE: ``(q_pe, q_nope, k_pe, k_nope)``, the two
    halves of each projected query head and of the normed key. ``position_ids`` is not read."""
    q = indexer.wq_b(qr)
    k = indexer.k_norm(indexer_k)
    q = q.view(-1, indexer.n_heads, indexer.head_dim)
    half = indexer.head_dim // 2
    q_pe, q_nope = q.split([half, indexer.head_dim - half], dim=-1)
    k_pe, k_nope = k.split([half, indexer.head_dim - half], dim=-1)
    return q_pe, q_nope, k_pe, k_nope


def _take_family_indexer_calls(indexer) -> None:
    """Give the engine indexer the family DSA ops' calls.

    The family ops call ``pre_indexer_proj(qr, hidden_states)`` for the intermediates ``[q_fp8, k_fp8, k_scale,
    weights]`` and pass those to ``forward_from_projected``. The engine's also take the token positions, which a
    position-free indexer (K3.1's, ``index_rope_dim`` 0) does not read, and carry the query scale that only FP4 index
    keys read. With FP4 index keys the family ops carry it too (``[q_fp4, k_fp4, k_scale, weights, q_scale]``), and
    their fused prologue (``dsa_graph_ops._fused_index_prologue``) calls the family indexer's
    ``run_fp4_decode_prologue``, whose one launch reads the interface the engine's indexer has.
    """
    project = indexer.pre_indexer_proj
    predict = indexer.forward_from_projected

    if indexer.use_fp4:

        def pre_indexer_proj(qr, hidden_states):
            return project(qr, hidden_states, None)

        indexer.pre_indexer_proj = pre_indexer_proj
        indexer.run_fp4_decode_prologue = functools.partial(
            K31Indexer.run_fp4_decode_prologue, indexer
        )
        return

    def pre_indexer_proj(qr, hidden_states):
        q_fp8, k_fp8, k_scale, weights, _ = project(qr, hidden_states, None)
        return q_fp8, k_fp8, k_scale, weights

    def forward_from_projected(metadata, hidden_states, indexer_intermediates, is_generation=None):
        return predict(metadata, hidden_states, [*indexer_intermediates, None], is_generation)

    indexer.pre_indexer_proj = pre_indexer_proj
    indexer.forward_from_projected = forward_from_projected


def _take_helix_decode_top_k(indexer) -> None:
    """Give the engine indexer's decode Top-K the Helix merge of the CP ranks' selections.

    Under Helix each CP rank holds a slice of every sequence's KV cache, so its indexer only ranks local tokens. The
    global Top-K is a subset of the union of the local Top-Ks, so gathering every rank's candidate scores and taking
    the Top-K of that union reproduces the selection of an unsharded indexer (``rubin_merge_helix_topk``). On a decode
    call the indexer's ``top_k`` (``_helix_decode_top_k``):

    * scores a Helix verify step one row per token against its rank-local bound (``helix_spec_row_kv_lens``), as
      ragged rows are scored, and drops the candidates of a token this rank holds no KV for;
    * keeps this rank's share of each row's global Top-K, kept entries first and the rest -1;
    * presents each row to the token-sparse MLA with exactly its kept entries (``set_helix_sparse_row_lens``).

    A Helix verify step's rows carry per-token bounds the CuTe DSL paged logits cannot take, so those calls score
    with DeepGEMM's paged logits on the per-token schedule. Prefill calls are the engine's. ``forward_from_projected``
    hands each call's metadata to the Top-K and sets the logits kernel for the call.

    Where the deployment and the step allow it (``K31HelixDSAMetadata.helix_key_shard_next_n``), the key-sharded merge
    fills the generation rows ahead of that path, through the indexer's ``_fill_decode_topk``
    (:func:`_helix_key_shard_top_k`): the same rows, with no all-gather. It scores a request's rows as one tile of the
    CuTe DSL paged logits (query rows x index heads, at most ``MAX_N_TILE`` over FP8 index keys and the FP4 kernel's
    widest tile over FP4 ones), so it takes steps of up to that many rows per request, a boundary fixed here. The
    engine's hook carries no query scale, which the FP4 logits read: ``forward_from_projected`` keeps the call's.
    Nor does it carry the fork event of a prediction made ahead of its attention call (:func:`helix_mla_predict`):
    the hook's call takes it from the metadata (``take_helix_fork_event``) and hands it to the merge.
    """
    top_k = indexer.top_k
    select = top_k.forward
    predict = indexer.forward_from_projected
    dsl_logits = indexer.use_cute_dsl_paged_mqa_logits
    call = {"metadata": None, "q_scale": None}
    max_n_tile = _fp4_max_n_tile() if indexer.use_fp4 else MAX_N_TILE
    key_shard_top_k = functools.partial(
        _helix_key_shard_top_k, indexer, max_n_tile // indexer.n_heads
    )

    def fill_decode_topk(metadata, q, weights, topk_indices_buffer, token_offset, num_gen_tokens):
        # The call's query scales (None over FP8 index keys) and the fork event of a prediction made ahead.
        return key_shard_top_k(
            metadata,
            q,
            weights,
            topk_indices_buffer,
            token_offset,
            num_gen_tokens,
            call["q_scale"],
            fork_event=metadata.take_helix_fork_event(),
        )

    indexer._fill_decode_topk = fill_decode_topk

    def forward_from_projected(metadata, hidden_states, indexer_intermediates, is_generation=None):
        num_gen_tokens = metadata.num_tokens - metadata.num_ctx_tokens
        indexer.use_cute_dsl_paged_mqa_logits = (
            dsl_logits and metadata.helix_spec_row_kv_lens(num_gen_tokens) is None
        )
        call["metadata"] = metadata
        if indexer.use_fp4:
            # The generation rows' query scales, as the hook's rows are counted (from its ``token_offset``).
            q_scale = indexer_intermediates[4]
            call["q_scale"] = (
                q_scale if is_generation is None else q_scale[metadata.num_ctx_tokens :]
            )
        try:
            return predict(metadata, hidden_states, indexer_intermediates, is_generation)
        finally:
            call["metadata"] = call["q_scale"] = None
            indexer.use_cute_dsl_paged_mqa_logits = dsl_logits

    top_k.forward = functools.partial(_helix_decode_top_k, select, call)
    indexer.forward_from_projected = forward_from_projected


def _helix_decode_top_k(
    select,
    call: dict,
    scores: torch.Tensor,
    output_indices: torch.Tensor,
    *,
    is_prefill: bool,
    row_kv_lens: Optional[torch.Tensor] = None,
    next_n: int = 1,
    **kwargs,
) -> torch.Tensor:
    """The engine Top-K (``select``) of one indexer call, with the Helix bounds and merge on a decode call (see
    :func:`_take_helix_decode_top_k`). ``scores`` are the call's local indexer logits, ``output_indices`` its
    ``[num_gen_tokens, k]`` int32 rows."""
    metadata = call["metadata"]
    if is_prefill or metadata is None:
        return select(
            scores,
            output_indices,
            is_prefill=is_prefill,
            row_kv_lens=row_kv_lens,
            next_n=next_n,
            **kwargs,
        )
    bounds = metadata.helix_spec_row_kv_lens(output_indices.shape[0])
    if bounds is not None:
        # Helix verify tokens carry per-token rank-local bounds, like ragged rows.
        row_kv_lens, next_n = bounds, 1
    result = select(
        scores, output_indices, is_prefill=False, row_kv_lens=row_kv_lens, next_n=next_n, **kwargs
    )
    mapping = metadata.mapping
    if metadata.enable_helix and mapping.cp_size > 1:
        if bounds is not None:
            # Tokens that see no KV on this rank were scored over a placeholder slot; they must not offer candidates.
            output_indices.masked_fill_((bounds == 0).unsqueeze(1), -1)
        valid = output_indices >= 0
        candidates = torch.gather(scores.float(), 1, output_indices.clamp(min=0).long())
        candidates = candidates.masked_fill(~valid, float("-inf"))
        gathered = cp_allgather(candidates.unsqueeze(0), mapping, dim=0)
        rubin_merge_helix_topk(gathered, output_indices, mapping.cp_rank)
        metadata.set_helix_sparse_row_lens(output_indices)
    return result


#: The key-sharded decode Top-K state of this process's Helix CP groups (:class:`_HelixKeyShard`), by this rank's
#: place in the group and the workspace's size (:func:`_helix_key_shard`).
_KEY_SHARDS: dict = {}


class _HelixKeyShard:
    """The key-sharded decode Top-K of one Helix CP group: the merge workspace (``rubin_dsa_key_shard_ws``), which
    every DSA layer's call reuses, the step shapes every rank has pushed once (``synced``), the step sizes, in
    generation rows, whose local Top-K the group runs on the deterministic GVR kernel for long requests
    (``gvr_shapes``, :func:`_key_shard_gvr_shapes`: the same on every rank) and those of them this rank compiled
    the GVR for (``gvr_rows``, :func:`_key_shard_gvr_rows`: a step of any other size launches the radix kernel),
    and the rows the merge writes the Helix combine's no-op rows of a call into (``noop_rows``, bool, one per
    workspace row: allocated with the workspace, so outside CUDA graph capture and at one address for every
    graph of the group). ``push_first``: the push-first form the group agreed on
    (``helix_key_shard_push_first_agreed``), None where every step keeps the pack and the merge (the default)."""

    __slots__ = ("ws", "synced", "gvr_shapes", "gvr_rows", "noop_rows", "push_first")

    def __init__(self, ws, push_first=None) -> None:
        self.ws = ws
        self.push_first = push_first
        self.synced: set = set()
        self.gvr_shapes: frozenset = _key_shard_gvr_shapes(ws)
        self.gvr_rows: frozenset = _key_shard_gvr_rows(ws, self.gvr_shapes)
        self.noop_rows = torch.empty(ws.rows_max, dtype=torch.bool, device=ws.local_topk.device)


def _key_shard_gvr_shapes(ws) -> frozenset:
    """The step sizes, in generation rows, whose local Top-K may run on the deterministic GVR kernel
    (``indexer_topk_decode_gvr``) over ``ws``'s logits rows: 1 to ``_KEY_SHARD_GVR_MAX_ROWS`` rows, as far as the
    workspace holds them.

    Empty when the switch is off (``_ENV_KEY_SHARD_GVR``, the default), on a device the GVR op is not certified on
    (``gvr_topk_device``) or over rows too short to hold ``_KEY_SHARD_GVR_MIN_KEYS`` keys. None of this differs
    between the ranks of a CP group (the switch, the device's architecture, the workspace's size), so every rank
    keys the same decode graph shapes by the kernel (:func:`_helix_local_topk_graph_variant`) and the ranks'
    capture passes pair up, whatever each rank managed to compile.
    """
    logits = ws.local_logits
    if not (
        _helix_key_shard_gvr_enabled()
        and ws.local_width >= _KEY_SHARD_GVR_MIN_KEYS
        and logits.is_cuda
        and gvr_topk_device(logits.device.index)
    ):
        return frozenset()
    return frozenset(range(1, min(_KEY_SHARD_GVR_MAX_ROWS, ws.rows_max) + 1))


def _key_shard_gvr_rows(ws, sizes: frozenset) -> frozenset:
    """The step sizes of ``sizes`` (:func:`_key_shard_gvr_shapes`) that this rank compiled the GVR for over
    ``ws``'s logits rows.

    The GVR compiles one launcher per row count of a logits layout, and only outside CUDA graph capture. The
    workspace is built at the group's first decode step, in the engine's warm-up and ahead of every capture, so
    compiling every size there leaves no step to compile one and every captured step finds its launcher. The rows
    compiled are the workspace's own: a row length of ``local_k`` keys selects every key, whatever the logits hold.

    A size counts once its launch has run on the device. A size whose compile or launch fails keeps the radix
    kernel on this rank, as do the sizes after it; the failure only logs. The rank still captures the decode graphs
    the other ranks capture and launches the radix kernel inside those of the sizes it lacks.
    """
    if not sizes:
        return frozenset()
    logits = ws.local_logits
    row_lens = torch.full((max(sizes),), ws.local_k, dtype=torch.int32, device=logits.device)
    warm = []
    start = time.perf_counter()
    try:
        for rows in sorted(sizes):
            indexer_topk_decode_gvr(
                logits[:rows], row_lens[:rows], ws.local_topk[:rows], 1, ws.local_width
            )
            # An error of the launch surfaces here at the latest: the size counts after it.
            torch.cuda.synchronize(logits.device)
            warm.append(rows)
    except (
        Exception
    ) as error:  # A failed compile must not stop the server: those steps keep the radix kernel.
        logger.warning(
            f"Helix DSA indexer: the GVR local Top-{ws.local_k} did not compile for steps of {len(warm) + 1} rows "
            f"({error!r}); steps of that size and larger keep the radix kernel"
        )
    if warm:
        logger.info(
            f"Helix DSA indexer: local Top-{ws.local_k} on the deterministic GVR kernel for steps of 1 to "
            f"{warm[-1]} rows with a request of {_KEY_SHARD_GVR_MIN_KEYS} or more local keys ({len(warm)} launch "
            f"shapes compiled in {time.perf_counter() - start:.1f} s); the other steps keep the radix kernel"
        )
    return frozenset(warm)


def _helix_local_topk_long(metadata) -> bool:
    """Whether ``metadata``'s step is a long one for its local Top-K, whose kernel is then the deterministic GVR
    (``_KEY_SHARD_GVR_MIN_KEYS``): a request of the step has that many keys on this CP rank.

    A host decision of the rank for its own rows: the kernel changes only how the rank finds the local Top-K it
    pushes. A step replayed from a decode CUDA graph is what the graph was captured as
    (``HELIX_LOCAL_TOPK_GRAPH_VARIANT``: the graph runner keys the graphs by
    :func:`_helix_local_topk_graph_variant` and picks each step's graph from the requests' lengths); an eager step
    decides from its generation requests' cached lengths, which under Helix count this rank's own tokens
    (``_helix_local_kv_lens``).
    """
    pinned = metadata.decode_graph_variant(HELIX_LOCAL_TOPK_GRAPH_VARIANT)
    if pinned is not None:
        return pinned == 1
    if torch.cuda.is_current_stream_capturing():
        # A graph keyed by no value replays at every length: it keeps the radix kernel.
        return False
    cached = metadata.kv_cache_params.num_cached_tokens_per_seq
    longest = max(cached[metadata.num_contexts : metadata.num_seqs], default=0)
    return longest >= _KEY_SHARD_GVR_MIN_KEYS


def _replayable_local_topk(value: int, captured: Sequence[int]) -> int:
    """Either kernel serves a step of any length: a step whose own value has no graph replays a captured one."""
    if not captured or value in captured:
        return value
    return int(captured[0])


def _local_topk_capture_passes(
    warmup_lengths: Sequence[int], values: Tuple[int, ...]
) -> List[Tuple[int, int]]:
    """Capture passes ``(warm-up length, value)`` of a graph shape: every value at the longest warm-up length, the
    first one (the radix kernel) at a shorter length, whose graphs serve only requests shorter than the Top-K."""
    longest = max(warmup_lengths)
    return [
        (int(length), int(value))
        for length in warmup_lengths
        for value in (values if length == longest else values[:1])
    ]


def _key_shard_gvr_device() -> bool:
    """Whether this process's device is one the deterministic GVR Top-K is taken on (``gvr_topk_device``)."""
    return torch.cuda.is_available() and gvr_topk_device(torch.cuda.current_device())


def _helix_local_topk_graph_variant(
    *, kv_cache_manager: Any, mapping: Any, allow_capture_passes: bool = True
) -> Optional[GraphVariant]:
    """The decode ``GraphVariant`` that keys the graphs of small key-sharded steps by their local Top-K kernel
    (``HELIX_LOCAL_TOPK_GRAPH_VARIANT``: 0 the radix kernel, 1 the deterministic GVR), or None where no step can
    take the GVR: with the switch off (``_ENV_KEY_SHARD_GVR``, the default), without Helix CP, on a device the GVR
    op is not certified on, or over a KV cache whose sequences hold fewer than ``_KEY_SHARD_GVR_MIN_KEYS`` keys on
    a rank. The decode graphs are then keyed as before.

    A shape has both values when the group's key-sharded workspace runs the GVR for its rows
    (``_HelixKeyShard.gvr_shapes``; the workspace is built in the engine's warm-up, ahead of the capture), else the
    radix kernel alone: a shape of more rows, and every shape of a deployment whose decode Top-K is not the
    key-sharded merge, which builds no workspace. ``gvr_shapes`` is the same on every rank of the group, so the
    ranks capture the same graphs; a rank that did not compile the GVR for a size launches the radix kernel inside
    its graphs of value 1 (``_HelixKeyShard.gvr_rows``). The variant does not see a ragged verify bucket, whose
    steps keep the all-gather merge: such a bucket of a small shape is captured with both values to no use.

    A step of a two-valued shape is long (1) when this rank holds ``_KEY_SHARD_GVR_MIN_KEYS`` keys or more of the
    step's longest request: ``helix_local_len`` of the request's whole sequence, which the runner gives on one
    server and on a disaggregated decode server alike. That is the count an eager step reads
    (:func:`_helix_local_topk_long`), up to the tokens of the step itself. The value changes only the kernel a rank
    launches on its own rows, so ranks within a page of the bound may differ.

    The start-up cost, paid only with the switch on: one more graph per two-valued shape and sampling mode, at the
    longest warm-up length (:func:`_local_topk_capture_passes`), and the GVR's launchers of the workspace
    (:func:`_key_shard_gvr_rows`). On the GB300 helix8 deployment measured: 4 graphs more than the 44 (2 shapes x 2
    sampling modes) and about 21 s of compiling on each decode rank.
    """
    if not (
        _helix_key_shard_gvr_enabled()
        and mapping is not None
        and kv_cache_manager is not None
        and mapping.has_cp_helix()
        and getattr(kv_cache_manager, "max_blocks_per_seq", 0) * KEY_SHARD_TOKENS_PER_BLOCK
        >= _KEY_SHARD_GVR_MIN_KEYS
        and _key_shard_gvr_device()
    ):
        return None
    cp_size, cp_rank = mapping.cp_size, mapping.cp_rank
    group = (cp_size, cp_rank, mapping.pp_rank)

    def values(batch_size: int, draft_len: int) -> Tuple[int, ...]:
        rows = int(batch_size) * (int(draft_len) + 1)
        gvr = any(
            rows in shard.gvr_shapes for key, shard in _KEY_SHARDS.items() if key[:3] == group
        )
        return (0, 1) if gvr else (0,)

    def of_step(batch_size: int, draft_len: int, kv_lens: List[int]) -> int:
        local_keys = helix_local_len(
            max(kv_lens, default=0), KEY_SHARD_TOKENS_PER_BLOCK, cp_size, cp_rank
        )
        return int(local_keys >= _KEY_SHARD_GVR_MIN_KEYS)

    return GraphVariant(
        name=HELIX_LOCAL_TOPK_GRAPH_VARIANT,
        values=values,
        of_step=of_step,
        replayable=_replayable_local_topk,
        capture_passes=_local_topk_capture_passes if allow_capture_passes else None,
    )


def _helix_key_shard_served(metadata) -> bool:
    """Whether ``metadata``'s deployment takes the key-sharded decode Top-K (:func:`_helix_key_shard_top_k`).

    It needs what the merge and its workspace assume: Helix over a power-of-two CP group with tp 1 and no attention
    DP (the CP group is then one TP group of the repurposed mapping), the CP exchange over MNNVL (the workspace is
    symmetric memory over the same group), uncompressed index keys (FP8 or FP4) on 64-token pages, and the CuTe DSL
    paged logits. None of this differs between CP ranks. A deployment without it keeps the all-gather merge on every
    step.
    """
    if not metadata.enable_helix or metadata.kv_cache_manager is None:
        return False
    mapping = metadata.mapping
    cp = mapping.cp_size
    return bool(
        cp & (cp - 1) == 0
        and mapping.tp_size == 1
        and not mapping.enable_attention_dp
        and not mapping.cp_config.get("use_nccl_for_alltoall", True)
        and metadata.use_cute_dsl_paged_mqa_logits
        and metadata._indexer_compress_ratio <= 1
        and metadata._tokens_per_block == KEY_SHARD_TOKENS_PER_BLOCK
    )


def _helix_key_shard_next_n(metadata) -> int:
    """The rows per request of ``metadata``'s step where the key-sharded merge serves the step's decode Top-K, else 0
    (the all-gather merge serves it).

    The merge serves generation rows that divide evenly among the requests: one row each, or verify windows with
    per-token bounds (``helix_spec_row_kv_lens``). A ragged verify step and a window without the bounds keep the
    all-gather merge; so does a step whose indexer schedule was not rebuilt, which computes no Top-K. A host function
    of the step's shape, the same on every CP rank: the ranks' pushes and merges pair up, and each CUDA graph
    captures one path.
    """
    num_gen = metadata.num_generations
    rows = metadata.num_tokens - metadata.num_ctx_tokens
    if (
        not metadata._helix_key_shard_served
        or num_gen <= 0
        or metadata.is_ragged_verify
        or rows % num_gen
        or metadata.indexer_schedule_stale
    ):
        return 0
    next_n = rows // num_gen
    if next_n > 1 and metadata.helix_spec_row_kv_lens(rows) is None:
        return 0
    return next_n


def _helix_key_shard(metadata, top_k: int) -> Optional[_HelixKeyShard]:
    """The key-sharded decode Top-K state of ``metadata``'s CP group; None inside a CUDA graph capture that no eager
    step of the group preceded.

    The workspace holds the server's largest decode step (max requests x (1 + max draft) rows) over this rank's
    pages of a sequence, so every metadata of an engine shares one. Collective: the group's first decode step that
    takes the merge builds it on every CP rank, in the engine's warmup and outside CUDA graph capture (the eager runs
    ahead of a capture reach it first).
    """
    mapping = metadata.mapping
    manager = metadata.kv_cache_manager
    # The cap the engine sizes its own decode buffers by; a cache manager that knows the server's draft length
    # gives it ahead of the first step with draft tokens.
    draft = max(
        metadata._draft_sizing_cap,
        int(getattr(manager, "max_draft_len", 0) or 0),
        int(getattr(manager, "max_total_draft_tokens", 0) or 0),
    )
    size = (
        metadata.max_num_sequences * (1 + draft),
        top_k,
        manager.max_blocks_per_seq * KEY_SHARD_TOKENS_PER_BLOCK,
    )
    key = (mapping.cp_size, mapping.cp_rank, mapping.pp_rank, *size)
    shard = _KEY_SHARDS.get(key)
    if shard is None and not torch.cuda.is_current_stream_capturing():
        # With the push-first switch set, this rank's row bound and whether it can run the form (empty otherwise).
        announce = helix_key_shard_push_first_announce(mapping.cp_size, top_k)
        ws = rubin_dsa_key_shard_ws(mapping.repurpose_helix_cp_to_tp(), *size, **announce)
        shard = _HelixKeyShard(ws, helix_key_shard_push_first_agreed(ws) if announce else None)
        _KEY_SHARDS[key] = shard
        logger.info_once(
            f"Helix DSA indexer: key-sharded decode Top-K over {mapping.cp_size} CP ranks "
            f"({size[0]} rows x {size[2]} local keys)",
            key=f"k31_helix_key_shard_{size}",
        )
    return shard


def _helix_key_shard_top_k(
    indexer,
    max_next_n: int,
    metadata,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    token_offset: int,
    num_gen_tokens: int,
    q_scale: Optional[torch.Tensor] = None,
    fork_event: Optional[torch.cuda.Event] = None,
) -> bool:
    """The engine indexer's ``_fill_decode_topk`` under Helix: fill the generation rows of ``topk_indices_buffer``
    with this rank's share of each row's global Top-K by the key-sharded merge, and return True; or return False,
    and the decode branch fills them (:func:`_helix_decode_top_k`).

    ``q_scale``: the queries' scales over FP4 index keys (``q_fp8`` then holds the packed FP4 queries), rows as
    ``q_fp8``'s; None over FP8 index keys.

    Four launches and no all-gather: this rank's logits over its own pages, written into the merge workspace, one
    tile per request (the verify rows of a request read its keys once); each row's local Top-``local_k`` within its
    rank-local bound; the push of those candidates to every CP rank; and the merge, which keeps this rank's entries
    of each row's global Top-K (kept entries first, in ascending local position, the rest -1) and writes their count
    as the row's token-sparse MLA length. The merge orders candidates by score, then by global token index, so the
    kept set is the one :func:`_helix_decode_top_k` keeps wherever a row's scores at the Top-K boundary differ.

    The same launch writes the rows this rank contributes nothing to in the Helix combine (no local KV within the
    row's bound, or nothing kept), where one tensor holds the bounds (:func:`helix_gen_zero_kv_bounds`): the values
    :func:`helix_combine_noop_rows` computes from those bounds and counts, which the call's combine then takes in
    place of computing them. The merge stores a row's flag right after its count and does not release the next
    launch early, so whatever reads the counts (the attention, launched after this call on the same stream) and
    whatever follows it (the combine) finds both written; a decode CUDA graph holds the launches in that order.

    A step takes it when its metadata says so (``helix_key_shard_next_n``, decided on the host before the step) and
    a request's rows score as one tile (``max_next_n``, fixed with the hook). Every CP rank decides the same way, so
    the pushes and merges pair up. The first eager step of a shape waits for every rank's push before its merge
    (``rubin_dsa_key_shard_sync``): a kernel a rank compiles on first use is then waited for there, not inside its
    peers' merge, whose wait is bounded.

    Where the group agreed on the push-first form (``_HelixKeyShard.push_first``), a small generation-only step
    whose shape the group has run before makes the push and the merge as one launch
    (``helix_key_shard_push_first_step``): the same rows, counts and no-op rows, handed to the combine as the
    merge's are.

    ``fork_event``: the event of a prediction made ahead of its attention call, which the work its caller runs on
    another stream waits on (:func:`helix_mla_predict`); None: nothing waits. It is recorded here, once: right
    after the logits launch, so that work starts behind the logits and runs beside the launches after them (the
    local Top-K, then the pack and the merge or the one push-first launch); on a step left to the decode branch,
    before returning, ahead of that branch's logits.
    """
    next_n = metadata.helix_key_shard_next_n
    shard = None
    if 0 < next_n <= max_next_n:
        shard = _helix_key_shard(metadata, topk_indices_buffer.shape[1])
    if shard is None:
        if fork_event is not None:
            fork_event.record()
        return False
    ws = shard.ws
    num_gen = metadata.num_generations
    rows = slice(token_offset, token_offset + num_gen_tokens)
    # Rank-local: each request's keys on this rank, and each row's bound among them.
    context_lens = metadata.gen_indexer_kv_lens_cuda_runtime
    bounds = metadata.helix_spec_row_kv_lens(num_gen_tokens)
    row_lens = context_lens if bounds is None else bounds
    q = q_fp8[rows].view(num_gen, next_n, *q_fp8.shape[1:])
    k_cache = metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    block_table = metadata.indexer_k_cache_block_offsets[metadata.num_contexts : metadata.num_seqs]
    logits = ws.local_logits[:num_gen_tokens]
    if q_scale is None:
        cute_dsl_fp8_paged_mqa_logits(
            q,
            k_cache,
            weights[rows],
            context_lens,
            block_table,
            metadata.scheduler_metadata_buffer,
            ws.local_width,
            1,
            None,
            logits,
        )
    else:
        # FP4 index keys: the engine's CuTe DSL FP4 paged logits, written into the workspace as the FP8 ones are.
        _fp4_paged_mqa_logits_into(
            q,
            q_scale[rows].view(num_gen, next_n, q.shape[2]),
            k_cache,
            weights[rows],
            context_lens,
            block_table,
            metadata.scheduler_metadata_buffer,
            ws.local_width,
            1,
            None,
            logits,
        )
    if fork_event is not None:
        # The logits take every SM: what waits for the event starts here, beside the launches that follow.
        fork_event.record()
    local = ws.local_topk[:num_gen_tokens]
    if num_gen_tokens in shard.gvr_rows and _helix_local_topk_long(metadata):
        indexer_topk_decode_gvr(logits, row_lens, local, 1, ws.local_width)
    else:
        rubin_topk_decode_cute(logits, row_lens, local, ws.local_k, 1)
    counts = metadata.helix_sparse_row_lens_dest(num_gen_tokens)
    # Where one tensor bounds the rows' local KV, the merge also writes the Helix combine's no-op rows beside the
    # counts, (bound == 0) | (kept count == 0), and the call's combine takes them (``helix_combine_noop_rows``).
    zero_kv = None if counts is None else helix_gen_zero_kv_bounds(metadata, num_gen_tokens)
    noop_rows = None if zero_kv is None else shard.noop_rows[:num_gen_tokens]
    if getattr(shard, "push_first", None) is not None and helix_key_shard_push_first_step(
        shard,
        indexer,
        metadata,
        local,
        row_lens,
        topk_indices_buffer[rows],
        counts,
        zero_kv,
        noop_rows,
    ):
        # The push and the merge as one launch: a small step of a deployment that opts in.
        return True
    rubin_dsa_key_shard_pack(local, row_lens, ws)
    shape = (num_gen, next_n, metadata.num_contexts)
    if shape not in shard.synced and not torch.cuda.is_current_stream_capturing():
        rubin_dsa_key_shard_sync(ws)
        shard.synced.add(shape)
    rubin_dsa_key_shard_merge(
        topk_indices_buffer[rows], counts, zero_kv, noop_rows, ws, failing_only=True
    )
    if noop_rows is not None:
        metadata.hand_helix_noop_rows(noop_rows)
    return True


def helix_mla_predict(
    mla, q: torch.Tensor, metadata, *, fork_event: Optional[torch.cuda.Event] = None, **kwargs
):
    """The sparse prediction of ``mla``'s next :func:`helix_mla_partials` call, made ahead of it: what the engine
    backend's ``sparse_attn_predict`` returns for the call (this rank's share of each row's Top-K, in latent-pool
    indices). Pass it to that call as ``predicted``.

    ``q`` carries only the row count; ``kwargs`` are the call's ``attention_input_type`` and ``sparse_backend_args``.
    For a call whose prediction reads nothing else of its forward arguments: an FP8 or BF16 latent pool without KV
    offload (over an NVFP4 pool, and with offload, the prediction also fills the call's runtime parameters).

    ``fork_event``: the event the caller's other stream waits on, to start the work it runs beside the prediction
    (``maybe_execute_in_parallel``'s ``event0`` with ``fork_recorded_by_fn0``). The prediction records it on the
    calling stream, once:

    * right after the index logits launch, where the key-sharded merge serves the step
      (:func:`_helix_key_shard_top_k`). Those logits take every SM, so a kernel launched with them queues with them
      and holds back the Top-K behind both: the other stream's work starts behind the logits and runs beside the
      local Top-K, the push and the merge;
    * before its first launch, as a caller without the argument forks, where no such logits are ahead: a layer
      without an indexer (it shares a Top-K) and a step the all-gather merge serves;
    * otherwise before it returns: at the merge's hook, ahead of the decode branch's logits, on a step the hook
      leaves to that branch after all; once the backend's call is over, where the hook was never asked (a reused
      Top-K, a failed prediction).
    """
    if fork_event is not None and not (
        mla.mqa.indexer is not None and metadata.helix_key_shard_next_n
    ):
        fork_event.record()
        fork_event = None
    metadata.hand_helix_fork_event(fork_event)
    try:
        with metadata.token_sparse_call():
            return mla.mqa.sparse_attn_predict(q, None, metadata, merge_attention_forward_args(None, kwargs))
    finally:
        fork_event = metadata.take_helix_fork_event()
        if fork_event is not None:
            fork_event.record()


def helix_mla_partials(
    mla, q: torch.Tensor, metadata, *, predicted=None, **kwargs
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``mla``'s absorbed attention over this Helix rank's CP-owned pages, before the CP combine: the partials
    ``[rows, num_heads_attn * kv_lora_rank]`` and their softmax statistics ``[rows, num_heads_attn, 2]``.

    The engine backend (``mla.mqa``, :func:`create_helix_attention`) attends and returns the statistics. ``kwargs``
    are the backend's forward arguments, including the MLA scale keywords. ``predicted`` is the call's sparse
    prediction where the caller made it ahead (:func:`helix_mla_predict`); None: the call predicts.
    """
    backend = mla.mqa
    stats = torch.empty((q.shape[0], mla.num_heads_attn, 2), device=q.device, dtype=torch.float32)
    kwargs["softmax_stats_tensor"] = stats
    backend._k31_predicted_topk = predicted
    try:
        # A token-sparse MLA call: under Helix the backend attends one row per generation token, each as long as
        # this rank's kept Top-K entries (``K31HelixDSAMetadata.token_major_gen_view``).
        with metadata.token_sparse_call():
            partial = backend.forward(
                q,
                None,
                None,
                metadata,
                forward_args=merge_attention_forward_args(None, kwargs),
            )
    finally:
        backend._k31_predicted_topk = None
    return partial, stats


def helix_mla_combine(mla, partial: torch.Tensor, stats: torch.Tensor, metadata) -> torch.Tensor:
    """This rank's head shard of the CP combine of :func:`helix_mla_partials`' outputs,
    ``[rows, num_heads_tp_cp * kv_lora_rank]`` (:data:`helix_target_combine`)."""
    return helix_target_combine(
        partial,
        stats,
        mla.mapping,
        mla.num_heads_tp,
        mla.kv_lora_rank,
        metadata,
        mla.aux_stream,
        mla.ln_events,
    )


def helix_mla_attention(
    mla, q: torch.Tensor, metadata, *, predicted=None, **kwargs
) -> torch.Tensor:
    """``mla``'s absorbed attention on a Helix rank: ``[rows, num_heads_tp_cp * kv_lora_rank]``.

    :func:`helix_mla_partials` attends over this rank's CP-owned pages, with ``predicted`` where the caller made the
    call's sparse prediction ahead; :func:`helix_mla_combine` exchanges the CP partials and returns this rank's head
    shard.
    """
    partial, stats = helix_mla_partials(mla, q, metadata, predicted=predicted, **kwargs)
    return helix_mla_combine(mla, partial, stats, metadata)

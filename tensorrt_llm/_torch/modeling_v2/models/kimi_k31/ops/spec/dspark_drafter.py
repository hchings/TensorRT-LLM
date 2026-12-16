# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3.1 DSpark drafter: a standalone GQA drafter with the DSpark heads.

The drafter is a stack of Qwen3-style layers (per-head RMSNorm of Q and K, RoPE, grouped-query attention, a SwiGLU
MLP) that decodes a block with one causal sliding window, the projection of the captured target features (``fc`` +
``hidden_norm``) and the DSpark heads: the ``shift_label`` slot convention and the vanilla Markov head. The
embedding and the LM head are the target's. The confidence head is not built: the K3.1 targets verify a fixed block
on every step.

:class:`K31DSparkDraftModel` is a plain ``nn.Module`` with the declarations the K3.1 DFlash worker and the engine's
``DFlashWorker`` read off a drafter. Its context is one row per token and layer, ``[K | V]`` of every KV head (K
normalized and rotated), which it declares as a single-latent cache (``_kv_factor`` 1, one ``_head_dim``-wide head).
The worker's context ring, the draft pages of the unified draft cache and the Helix page sharding therefore carry it
as they carry the DFlash2 drafter's MLA latent, and a row is the same on every rank of every layout, so a context
server's rows serve any generation layout.

Sharding. Under attention TP the query heads (``q_proj`` rows, ``o_proj`` columns) and the MLP are split over the
TP group and their outputs all-reduced; ``k_proj`` / ``v_proj`` stay whole on every rank, which reads its own KV
heads out of the row. Attention DP keeps every projection whole. Under Helix (TP x CP) the context rows are sharded
by page over the ranks of each CP group, as the target's pages are, and every CP group holds all of them: a rank
projects the queries of its TP rank's heads (every head's at TP 1), attends over the pages it owns
(``ops/attention/dspark_window.helix_gqa_window_attention``, merged over its CP group) and keeps its ``1 / cp`` of
those heads before ``o_proj``, which is row-parallel over the TP x CP group. A target that hands the drafter its
Helix CP mapping (``helix_exchange_mapping``) has the ranks exchange those head shards and merge them in one kernel
instead (``ops/attention/dspark_window.helix_gqa_window_shard_attention``), and may have each rank attend over its pages in
one kernel launch (``helix_one_launch_partial``: ``kernels/attention/dspark_helix_window_partial``, compiled when
the weights load). A target may also have the row-parallel projections (``o_proj``, the MLP down projection, and
``fc`` split over the group) run with their all-reduce and the norm after it in two kernel launches each
(``tp_fusions``: ``ops/spec/dspark_push_add_rmsnorm``, compiled when the weights load, which also decides the row
counts that are fused).

Two further options change the kernels of the drafter's projections, not their layout. A target may name row bounds
(``mxfp8_max_rows``) up to which the large projections (``fc``, the context rows' ``[K | V]`` stack, the block
decode's stacked ``[q | k | v]`` and MLP down projections, the draft head) run on MXFP8 copies of their weights
through the family's MXFP8 projection (``ops/gemm/mxfp8_linear``), and may have each layer's MLP gate / up projection
run with its SiLU-and-multiply in one kernel launch (``fused_gate_up_silu``: ``kernels/gemm/splitk_chunked``). The
copies are made and the kernels compiled when the weights load.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import Dict, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.silu_and_mul import silu_and_mul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    dspark_window_rows,
    gqa_window_attention,
    helix_gqa_window_attention,
    helix_gqa_window_past_rows,
    helix_gqa_window_plan,
    helix_gqa_window_shard_attention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
    FUSION_NONE,
    allreduce_module,
    mnnvl_group,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.bf16_linear import (
    K31Linear,
    bf16_linear,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.rms_norm import K31RMSNorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_ring import (
    dflash2_ring_positions,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.mla_norm_rope import (
    build_mla_yarn_freqs_cis,
)
from tensorrt_llm._torch.speculative.vocab_parallel import markov_chain_logits
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

#: The spellings of a DSpark head switch in a drafter config.
_HEAD_KEY_ALIASES = {"use_confidence_head": ("use_confidence_head", "enable_confidence_head")}
#: Checkpoint names of the Markov head's tensors.
_MARKOV_WEIGHT_NAMES = {
    "markov_w1": ("markov_head.markov_w1.weight", "markov_w1.weight"),
    "markov_w2": ("markov_head.markov_w2.weight", "markov_w2.weight"),
}
#: Context tokens whose rows are normalized and rotated at once: bounds the FP32 intermediates of a long prefill
#: chunk.
_CONTEXT_SLAB = 8192
#: Checkpoint tensors the drafter does not load: the confidence head (not built) and the embedding and LM head it
#: takes from the target (the embedding's mask-token row aside).
_UNUSED_WEIGHT_PREFIXES = ("confidence_head.", "confidence_proj.", "lm_head.", "embed_tokens.")
#: The row counts of a projection that no fused form serves.
_NO_ROWS = frozenset()
#: The row counts the one-launch MLP gate / up kernel is asked a tactic for (its tactics serve a few rows only), and
#: the widest ``[gate | up]`` projection it is set up for: a rank's shard of the rows, not the whole projection.
_GATE_UP_SILU_MAX_ROWS = 64
_GATE_UP_SILU_MAX_FEATURES = 4096


class DSparkMxfp8Rows(NamedTuple):
    """The largest call, in rows, that each of the drafter's large projections runs on an MXFP8 copy of its weight
    (``mxfp8_max_rows`` of :class:`K31DSparkDraftModel`). 0 keeps the projection's BF16 call at every row count and
    builds no copy. A bound is at most the rows the MXFP8 projection's few-row kernels serve
    (``ops/gemm/mxfp8_linear.MXFP8_LOWM_MAX_M``): the drafter refuses a larger one.

    Attributes:
        fc: ``fc`` over the captured target features.
        context_kv: the ``[K | V]`` stack of every layer that projects the context rows.
        qkv: each layer's stacked ``[q | k | v]`` projection of the block decode.
        down: each layer's MLP down projection.
        head: the draft head, which is the target's LM head.
    """

    fc: int = 0
    context_kv: int = 0
    qkv: int = 0
    down: int = 0
    head: int = 0


def _row_spans(rows) -> str:
    """A set of row counts for a log line: ``1 to 80``, ``1 to 15, 32 to 80``; ``no`` for none."""
    spans = []
    for row in sorted(rows):
        if spans and spans[-1][1] == row - 1:
            spans[-1][1] = row
        else:
            spans.append([row, row])
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in spans) or "no"


def dspark_head_config(pretrained_config, key: str):
    """One DSpark head switch of a parsed drafter config, in the order the engine resolves it (``dspark_config``,
    ``dflash_config``, ``dspark_<key>``, ``<key>``, for each spelling of ``key``); None where it is declared nowhere."""
    dspark_cfg = getattr(pretrained_config, "dspark_config", None) or {}
    dflash_cfg = getattr(pretrained_config, "dflash_config", None) or {}
    for name in _HEAD_KEY_ALIASES.get(key, (key,)):
        for value in (
            dspark_cfg.get(name),
            dflash_cfg.get(name),
            getattr(pretrained_config, f"dspark_{name}", None),
            getattr(pretrained_config, name, None),
        ):
            if value is not None:
                return value
    return None


def rms_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, eps: float, rotation: torch.Tensor
) -> torch.Tensor:
    """``RoPE(RMSNorm(x) * weight)`` over the last dimension, in FP32, rounded once to ``x``'s dtype.

    The rotation is the half-split one of the Qwen3 backbone: lanes ``i`` and ``i + head_dim / 2`` rotate by
    ``rotation[..., i]``. The drafter's context keys go through this function; so do its block keys and queries,
    unless the one-launch kernel takes them (:func:`fused_block_norm_rope`), which rounds once more, before the
    rotation.

    Args:
        x: ``[..., head_dim]`` projections.
        weight: the norm weight, broadcastable to ``x``.
        eps: the norm epsilon.
        rotation: complex64 ``cos + i sin`` of each position's angles, broadcastable to ``[..., head_dim / 2]``.
    """
    head_dim = x.shape[-1]
    normed = F.rms_norm(x.float(), (head_dim,), eps=eps) * weight.float()
    first, second = normed[..., : head_dim // 2], normed[..., head_dim // 2 :]
    cos, sin = rotation.real, rotation.imag
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.to(x.dtype)


def dspark_norm_rope_kernel_enabled() -> bool:
    """Whether a target that asks for the Helix block decode's one-launch norm and RoPE gets it
    (``TRTLLM_K31_DSPARK_HELIX_NORM_ROPE_KERNEL=0`` keeps :func:`rms_norm_rope`)."""
    return os.environ.get("TRTLLM_K31_DSPARK_HELIX_NORM_ROPE_KERNEL", "1") != "0"


def dspark_tp_fusions_enabled() -> bool:
    """Whether a target that asks for the drafter's row-parallel projections fused with their all-reduce and the
    norm after it gets them (``TRTLLM_K31_DSPARK_TP_FUSIONS=1``; off without it)."""
    return os.environ.get("TRTLLM_K31_DSPARK_TP_FUSIONS", "0") == "1"


def dspark_gate_up_silu_kernel_enabled() -> bool:
    """Whether a target that asks for the drafter's MLP gate / up projection and its SiLU-and-multiply in one kernel
    launch gets it (``TRTLLM_K31_DSPARK_GATE_UP_SILU_KERNEL=1``; off without it).

    The kernel has another switch, ``TRTLLM_K31_DSPARK_FUSED_GATE_UP_SILU`` (``kernels/gemm/splitk_chunked``), for
    the tuned TEP and DEP targets' drafters, which run the kernel where it serves a call unless that one is 0. This
    drafter does not read it: here the one launch is an option that stays off until it is asked for, because it
    changes the drafter's outputs and keeps a reordered copy of every layer's ``[gate | up]`` weight beside the
    layer's own, so a switch that is on by default would change a target that never ran the kernel."""
    return os.environ.get("TRTLLM_K31_DSPARK_GATE_UP_SILU_KERNEL", "0") == "1"


def fused_block_norm_rope(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    q_eps: float,
    k_norm_weight: torch.Tensor,
    k_eps: float,
    cos_sin: torch.Tensor,
    row_index: torch.Tensor,
    row_zero: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
):
    """One layer's queries and block rows of the Helix block decode in one kernel launch.

    ``qkv`` is ``[T, (num_heads + 2 * num_kv_heads) * head_dim]``, the layer's ``[q | k | v]`` projections of the
    block's tokens; ``cos_sin`` is ``[T, head_dim]`` float32, each token's ``[cos | sin]``; ``row_index`` and
    ``row_zero`` are ``arange(T)`` and ``T`` zeros. Returns ``(query, block_rows)``: ``[T, num_heads, head_dim]``
    normalized, rotated queries and ``[T, 2 * num_kv_heads * head_dim]`` rows ``[K | V]`` of every KV head, K
    normalized and rotated: what two :func:`rms_norm_rope` calls and a concatenation give.

    The kernel is the family's ``k31_gqa_qk_norm_rope_append`` (the tuned TEP targets run it too), which appends K
    and V to an HND pool ``[pages, 2, KV heads, page_size, head_dim]``: the block rows are that pool with one row
    per page, token ``t`` at page ``t``, offset 0. It rounds the normalized vector to the activation dtype before
    the rotation, as FlashInfer's RMSNorm then RoPE do; :func:`rms_norm_rope` rounds once, after the rotation.
    """
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.k31_dspark_gqa_ops import (
        k31_gqa_qk_norm_rope_append,
    )

    num_tokens = qkv.shape[0]
    block_rows = qkv.new_empty((num_tokens, 2 * num_kv_heads * head_dim))
    query = k31_gqa_qk_norm_rope_append(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin,
        row_index,
        row_index,
        row_zero,
        block_rows.view(num_tokens, 2, num_kv_heads, 1, head_dim),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=q_eps,
        k_eps=k_eps,
    )
    return query, block_rows


def _helix_exchange_mapping(
    helix_mapping: Optional[Mapping], exchange_mapping: Optional[Mapping]
) -> Optional[Mapping]:
    """``exchange_mapping`` when it can carry the block decode's partials: the Helix CP mapping of the very group
    and rank that ``helix_mapping`` shards the context rows over. None without one."""
    if exchange_mapping is None:
        return None
    if helix_mapping is None:
        raise ValueError(
            "The DSpark drafter exchanges Helix partials only over a page-sharded context."
        )
    if not exchange_mapping.has_cp_helix() or (
        exchange_mapping.cp_size,
        exchange_mapping.cp_rank,
        list(exchange_mapping.cp_group),
    ) != (helix_mapping.cp_size, helix_mapping.cp_rank, list(helix_mapping.cp_group)):
        raise ValueError(
            "The DSpark drafter's Helix exchange needs the CP group that shards its context rows: got CP"
            f"{exchange_mapping.cp_size} rank {exchange_mapping.cp_rank} for a context sharded over CP"
            f"{helix_mapping.cp_size} rank {helix_mapping.cp_rank}."
        )
    return exchange_mapping


def _one_rank_groups(mapping: Mapping) -> Mapping:
    """``mapping`` with its TP group folded into one-rank subgroups (attention DP: whole projections per rank)."""
    return Mapping(
        world_size=mapping.pp_size * mapping.tp_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        tp_size=1,
        pp_size=mapping.pp_size * mapping.tp_size,
        enable_attention_dp=mapping.enable_attention_dp,
    )


class DSparkAttention(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's grouped-query attention projections and per-head norms. ``q_proj`` is column-sharded by
    head and ``o_proj`` row-sharded over the attention TP group, which attention DP collapses to one rank;
    ``k_proj`` / ``v_proj`` are whole on every rank. ``context_kv_only`` keeps only ``k_proj``, ``v_proj`` and
    ``k_norm`` (the other names stay, as None). Under Helix (``mapping_with_cp``) ``q_proj`` is column-sharded over
    the TP ranks alone, so every rank of a CP group projects the same heads' queries (every head's at TP 1), and
    ``o_proj`` stays row-parallel over the flattened TP x CP group (``model_config.mapping``, already repurposed):
    the rank with TP rank ``t`` and CP rank ``c`` projects the ``c``-th ``1 / cp`` of TP rank ``t``'s heads.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        dtype = config.torch_dtype
        hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or hidden_size // self.num_heads
        o_mapping = model_config.mapping
        mapping = o_mapping if mapping_with_cp is None else mapping_with_cp
        tp_size, replicas = mapping.tp_size, 1
        cp_size = 1 if mapping_with_cp is None else mapping_with_cp.cp_size
        if mapping.enable_attention_dp:
            tp_size, replicas = 1, mapping.tp_size
        # The ranks of a CP group hold identical head projections: the group keeps its place in the mapping, so
        # a rank's TP rank is its CP group's.
        self.mapping = Mapping(
            world_size=mapping.pp_size * replicas * tp_size * cp_size,
            tp_size=tp_size,
            pp_size=mapping.pp_size * replicas,
            cp_size=cp_size,
            cp_config=mapping.cp_config if cp_size > 1 else None,
            rank=mapping.rank,
            gpus_per_node=mapping.gpus_per_node,
            enable_attention_dp=mapping.enable_attention_dp,
        )
        if self.num_heads % tp_size or self.num_kv_heads % tp_size:
            raise ValueError(
                f"The DSpark drafter's {self.num_heads} query heads and {self.num_kv_heads} KV heads do not split "
                f"over {tp_size} attention TP ranks."
            )
        self.num_heads_tp = self.num_heads // tp_size
        self.num_kv_heads_tp = self.num_kv_heads // tp_size
        # This rank's KV heads within a context row, which holds every KV head.
        self.kv_head_start = self.mapping.tp_rank * self.num_kv_heads_tp
        if self.num_heads_tp % cp_size:
            raise ValueError(
                f"The DSpark drafter's {self.num_heads_tp} query heads of a TP rank do not split over {cp_size} "
                "Helix CP ranks."
            )
        self.num_heads_tp_cp = self.num_heads_tp // cp_size
        eps = config.rms_norm_eps
        kv_size = self.num_kv_heads * self.head_dim
        self.k_proj = K31Linear(hidden_size, kv_size, dtype=dtype)
        self.v_proj = K31Linear(hidden_size, kv_size, dtype=dtype)
        self.k_norm = K31RMSNorm(self.head_dim, eps, dtype=dtype)
        if context_kv_only:
            self.q_proj = self.q_norm = self.o_proj = None
            return
        self.q_proj = K31Linear(
            hidden_size,
            self.num_heads * self.head_dim,
            dtype=dtype,
            mapping=self.mapping,
            tp_mode="column",
        )
        self.q_norm = K31RMSNorm(self.head_dim, eps, dtype=dtype)
        # The row-parallel o_proj sums over the group only when the heads are split.
        self.o_proj = K31Linear(
            self.num_heads * self.head_dim,
            hidden_size,
            dtype=dtype,
            mapping=self.mapping if mapping_with_cp is None else o_mapping,
            tp_mode="row",
            reduce_output=not o_mapping.enable_attention_dp and o_mapping.tp_size > 1,
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DSparkMLP(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's SwiGLU MLP weights: ``gate_up_proj`` holds this rank's ``[gate | up]`` rows
    (column-parallel), ``down_proj`` the matching input columns (row-parallel, summed over the group). Attention DP
    replicates it (a one-rank group)."""

    def __init__(self, model_config: ModelConfig):
        super().__init__()
        config = model_config.pretrained_config
        mapping = model_config.mapping
        if mapping.enable_attention_dp:
            mapping = _one_rank_groups(mapping)
        self.gate_up_proj = K31Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="column",
        )
        self.down_proj = K31Linear(
            config.intermediate_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="row",
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DSparkDecoderLayer(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's weights: attention projections, SwiGLU MLP and the two norms (``context_kv_only``: the K and
    V projections and the K norm alone)."""

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.self_attn = DSparkAttention(model_config, context_kv_only, mapping_with_cp)
        if context_kv_only:
            self.mlp = self.input_layernorm = self.post_attention_layernorm = None
            return
        self.mlp = DSparkMLP(model_config)
        self.input_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.post_attention_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )


class DSparkBackbone(nn.Module):
    """Parameter holder; not a layer.

    The drafter's layers and final norm. ``embed_tokens`` is the target's (set when the target's weights are shared
    with the drafter); a context-only drafter has neither it nor the final norm."""

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.embed_tokens = None
        self.layers = nn.ModuleList(
            DSparkDecoderLayer(model_config, context_kv_only, mapping_with_cp)
            for _ in range(config.num_hidden_layers)
        )
        self.norm = (
            None
            if context_kv_only
            else K31RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype)
        )


def split_fused_qkv(weights: Dict, q_size: int, kv_size: int) -> Dict:
    """``weights`` with every fused ``self_attn.qkv_proj.weight`` split into ``q_proj`` / ``k_proj`` / ``v_proj``
    rows (``[q | k | v]``), and a leading ``model.`` dropped from every name."""
    split = {}
    for name, value in weights.items():
        if name.startswith("model."):
            name = name[len("model.") :]
        if name.endswith("self_attn.qkv_proj.weight"):
            base = name[: -len("qkv_proj.weight")]
            split[base + "q_proj.weight"] = value[:q_size]
            split[base + "k_proj.weight"] = value[q_size : q_size + kv_size]
            split[base + "v_proj.weight"] = value[q_size + kv_size :]
        else:
            split[name] = value
    return split


class K31DSparkDraftModel(nn.Module):
    """The GQA DSpark drafter of Kimi K3.1 (see the module docstring).

    The worker stores the context rows (``precompute_context_kv``) in a paged pool, runs ``dflash_forward`` and draws
    the draft tokens from the target's LM head with the Markov head's bias (``apply_markov_chain_logits``); the
    attributes below are the ones it and the engine ``DFlashWorker`` it subclasses read.

    Args:
        draft_config: the drafter's ``ModelConfig`` (its checkpoint under the target's execution layout).
        max_draft_len: the draft length the worker verifies; the block is that wide under ``shift_label``, one
            wider without it.
        window: the drafter's causal sliding window (``ops/spec/dspark_config.dspark_sliding_window``).
        mask_token_id: the speculative config's mask token, which overrides the drafter config's.
        context_kv_only: a disaggregated context server's drafter, which only stores the prompt's context rows.
        helix_mapping: the drafter's own Helix mapping when its context rows are sharded by page over the CP ranks;
            ``draft_config.mapping`` is then that mapping.
        helix_exchange_mapping: the target's Helix CP mapping, when the drafter's CP group is the target's. The
            block decode then exchanges the ranks' partials as the target's attention layers do, over the
            transport that mapping's ``cp_config`` picks; without it the partials are all-gathered.
        helix_one_launch_partial: with ``helix_exchange_mapping``, each rank's partial of the block decode in one
            kernel launch (``kernels/attention/dspark_helix_window_partial``) instead of a chain of torch kernels.
            The kernel is compiled when the weights load, for the page size in that mapping's ``cp_config``
            (``tokens_per_block``); a context-only drafter, which decodes no block, ignores the option.
        helix_fused_norm_rope: with ``helix_mapping``, each layer's query / key norm and RoPE of the block decode in
            one kernel launch (:func:`fused_block_norm_rope`) on one stacked ``[q | k | v]`` projection, instead of
            three projections and two :func:`rms_norm_rope` chains. Not bit for bit: the kernel rounds before the
            rotation, and the stacked projection is a GEMM of another shape. The stacks hold K and V a second time
            (``_build_fused_qkv_weights``); the kernel is compiled when the weights load. Query heads that are no
            whole groups per KV head on this rank, hidden states that are not BF16 on a GPU and a context-only
            drafter keep the PyTorch chain.
        helix_plan_kernel: with ``helix_mapping``, the rows each rank's block decode reads planned in one kernel
            launch (``kernels/attention/dspark_helix_window_plan``) instead of the PyTorch plan's chain of kernels:
            the same integers and flags, bit for bit. The kernel is compiled when the weights load, for the page
            size in the Helix mapping's ``cp_config`` (``tokens_per_block``); without one it compiles at the first
            decode step, which the load says. A page table, rows or lengths the kernel does not take and a
            context-only drafter keep the PyTorch plan.
        tp_fusions: each row-parallel projection, its all-reduce and the norm after it in two kernel launches
            (``ops/spec/dspark_push_add_rmsnorm``). ``o_proj`` with the post-attention norm and the MLP down
            projection with the next layer's input norm or the final norm: two launches instead of the three of the
            projection, its all-reduce and the fused add and norm. ``fc`` with ``hidden_norm``: the whole
            projection and its norm are two launches and no all-reduce; with the option each rank keeps its
            columns of ``fc`` beside the whole weight (64 MB a rank on a group of eight) and projects its columns
            of the captured features, and the group's all-reduce applies the norm: still two launches, on a
            rank's share of the columns, with a collective that the whole projection does not have.
            Not bit for bit: the push GEMM is not the library GEMM (the fused ``o_proj`` and down projection give
            the three launches' bits in all but a few elements in ten thousand), and the split ``fc`` sums the
            ranks' rounded partials where the whole projection rounds once. The kernels a step runs follow its row
            count (the push GEMM's tactic, the fused form or the launches it replaces), so with the option a
            request's draft depends on how many rows share its step.
            The load compiles the kernels and decides the row counts that are fused: up to 192 rows that the push
            GEMM has a tactic for, where the projections' all-reduce group runs MNNVL. It decides from the group,
            the weights and the norms, which the ranks of the group have in common, and a step is fused by its row
            count alone, so every rank takes the same branch (a rank that pushed alone would wait in the finish
            kernel for the others); every other call runs as without the option. A context-only drafter ignores
            the option.
        mxfp8_max_rows: row bounds (:class:`DSparkMxfp8Rows`) up to which a projection runs on an MXFP8 copy of its
            weight through the family's MXFP8 projection (``ops/gemm/mxfp8_linear.mxfp8_project``), which also
            rounds the input rows to MXFP8: ``fc``, the context rows' ``[K | V]`` stack, each layer's stacked
            ``[q | k | v]`` projection (the one of ``helix_fused_norm_rope``: a drafter without it keeps its three
            BF16 projections), each layer's MLP down projection (before its all-reduce, which is unchanged) and the
            draft head (:meth:`mxfp8_head_logits`, for the worker that asks it: the head's own call, and so any
            worker that does not ask, keeps the BF16 head). The outputs differ from the BF16 projections', so the
            drafts do; the target's verification reads none of them.
            The copies are quantized from the BF16 weights when the weights load (the head's when the target's
            weights are shared), which also compiles the projection's few-row kernels for every row count up to
            the bound; a step makes no copy and compiles nothing. A bound is at most the rows those kernels serve
            (``MXFP8_LOWM_MAX_M``), and a larger one is refused. The BF16 weights stay resident beside the
            copies: a call above its bound, and every call of a projection whose bound is 0, runs as without the
            option, and a step takes the copy by its row count alone, so every rank takes the same branch.
            ``fc`` and the down projection get no copy where ``tp_fusions`` fuses them, nor does a weight that is
            not BF16 on a GPU or that the few-row kernels do not serve. A context-only drafter ignores the option.
        fused_gate_up_silu: each layer's MLP gate / up projection and its SiLU-and-multiply in one kernel launch
            (``kernels/gemm/splitk_chunked``) instead of the projection and the activation, at the row counts the
            kernel has a tactic for. Not bit for bit: the kernel applies the activation to the FP32 sums, which
            the projection rounds to BF16 first. The kernel reads the ``[gate | up]`` rows in the order of its
            tiles, so each layer keeps a reordered BF16 weight beside its own; the load builds those and compiles
            the kernel for every tactic. Any other call runs the projection and the activation: another row
            count, rows that are not contiguous BF16 at a 32-byte address, weights that are not BF16 on a GPU. A
            context-only drafter ignores the option.
    """

    # The engine DFlashWorker pages the context for a drafter that asks; dflash_forward reads a paged pool only.
    _paged_ctx_cache = True
    # One row per token and layer in the worker's context cache: [K | V] of every KV head.
    _kv_factor = 1
    _num_kv_heads = 1
    # Rows per slot of the worker's context ring (ops/spec/dflash2_ring), which it sets when it sizes its private
    # arena by _ctx_ring_window; None reads the table densely by position.
    _ctx_ring_rows = None
    # The positions the worker serves, published before the first forward; None keeps the config's table length.
    _runtime_position_ceiling = None
    # The Helix block decode's partial in one kernel launch (``helix_one_launch_partial``), the ``(block, past
    # rows)`` that kernel was compiled for at load, and whether the first block decode has reported its path.
    _helix_one_launch = False
    _helix_one_launch_warm = None
    _helix_one_launch_reported = False
    # The Helix block decode's query / key norm and RoPE in one kernel launch per layer (``helix_fused_norm_rope``),
    # whether the first block decode has reported its path, every layer's stacked ``[q_proj | k_proj | v_proj]``
    # (built on first use), and ``(arange(T), T zeros)`` per token count ``T``: the block rows' slots. A count's
    # tensors are built outside graph capture and never replaced: a captured graph reads them.
    _helix_fused_norm_rope = False
    _helix_fused_norm_rope_reported = False
    _fused_qkv_weight = None
    _block_row_slots_by_count = None
    # The Helix block decode's window plan in one kernel launch (``helix_plan_kernel``), what that kernel was
    # compiled for at load (``(block, window, page size)`` and the dtypes of the page table, the table rows and the
    # lengths), and whether the first block decode has reported its path.
    _helix_plan_kernel = False
    _helix_plan_kernel_warm = None
    _helix_plan_kernel_reported = False
    # The row-parallel projections fused with their all-reduce and the norm after it (``tp_fusions``): the module of
    # the two-launch forms once the load found the group they serve (None: every call runs the three launches), the
    # row counts the load compiled each projection's fused form for (``o_proj`` and the MLP down projection of every
    # layer, ``fc``; none: the projection is not fused), this rank's columns of ``fc`` with their slice of the
    # captured features (None: ``fc`` is not split; the split reduces over the first layer's MLP group, read from
    # that layer at the call: an ``AllReduce`` kept here would register as a submodule, which a class-level default
    # hides), and whether the first fused block decode and ``fc`` call have been reported.
    _tp_fusions = False
    _tp_fusion_ops = None
    _o_proj_rows = _NO_ROWS
    _down_rows = _NO_ROWS
    _fc_rows = _NO_ROWS
    _fc_shard = None
    _fc_columns = None
    _tp_fusions_reported = False
    _fc_shard_reported = False
    # The opt-in MXFP8 copies (``mxfp8_max_rows``): the row bounds, the module of the family's MXFP8 projection once
    # a load built a copy (None: every projection runs its BF16 call), and each projection's ``(E4M3 values, R128c4
    # scales)`` (None: no copy): ``fc``, the context rows' stack, every layer's stacked ``[q | k | v]`` and MLP down
    # projection (one copy per layer) and the draft head; and whether the first block decode on a copy has been
    # reported.
    _mxfp8_max_rows = DSparkMxfp8Rows()
    _mxfp8_ops = None
    _fc_mxfp8 = None
    _context_kv_mxfp8 = None
    _qkv_mxfp8 = None
    _down_mxfp8 = None
    _head_mxfp8 = None
    _mxfp8_reported = False
    # The MLP gate / up projection and its SiLU-and-multiply in one kernel launch (``fused_gate_up_silu``): the
    # kernel's module once the load set it up (None: every call runs the projection and the activation), the tactic
    # of each row count the load compiled the kernel for, every layer's reordered weight by the tile height of
    # those tactics (transposed, as the kernel reads it), whether the kernel launches with PDL, and whether the
    # first block decode on it has been reported.
    _fused_gate_up_silu = False
    _gate_up_ops = None
    _gate_up_tactics = None
    _gate_up_tiled = None
    _gate_up_pdl = False
    _gate_up_silu_reported = False
    # No LiLiCorr head, DFlash2 convolutions or candidate selector, and no logit transform.
    _uses_lilicorr = False
    is_dflash2 = False
    has_candidate_selector = False
    logit_multiplier = 1.0
    logit_softcap = None
    # The trained embedding row of the mask token, when the checkpoint ships an embedding.
    mask_token_embedding = None
    # Checkpoint tensors the drafter builds outside its backbone, and requires.
    WRAPPER_OWNED_WEIGHTS = ("fc.weight", "hidden_norm.weight")

    def __init__(
        self,
        draft_config: ModelConfig,
        *,
        max_draft_len: int,
        window: int,
        mask_token_id: Optional[int] = None,
        context_kv_only: bool = False,
        helix_mapping: Optional[Mapping] = None,
        helix_exchange_mapping: Optional[Mapping] = None,
        helix_one_launch_partial: bool = False,
        helix_fused_norm_rope: bool = False,
        helix_plan_kernel: bool = False,
        tp_fusions: bool = False,
        mxfp8_max_rows: Optional[DSparkMxfp8Rows] = None,
        fused_gate_up_silu: bool = False,
    ):
        super().__init__()
        cfg = draft_config.pretrained_config
        if getattr(cfg, "kv_lora_rank", None) or not getattr(cfg, "num_key_value_heads", None):
            raise ValueError(
                "The Kimi K3.1 DSpark drafter is a GQA drafter (num_key_value_heads, no kv_lora_rank)."
            )
        if getattr(cfg, "attention_bias", False):
            raise ValueError("The Kimi K3.1 DSpark drafter's attention projections have no bias.")
        # The block decode is the drafter's own (the engine worker's attention op sets do not run it).
        self.dflash_attention_backend = "VANILLA"
        self._helix_mapping = helix_mapping
        self._helix_exchange_mapping = _helix_exchange_mapping(
            helix_mapping, helix_exchange_mapping
        )
        if self._helix_exchange_mapping is not None:
            exchange_cp_config = self._helix_exchange_mapping.cp_config
            transport = (
                "NCCL" if exchange_cp_config.get("use_nccl_for_alltoall", True) else "MNNVL FIFO"
            )
            logger.info(
                f"DSpark block decode exchanges its Helix partials by head shard over CP{helix_mapping.cp_size} "
                f"({transport} all-to-all); rank {helix_mapping.cp_rank} merges its own heads"
            )
        if helix_one_launch_partial and self._helix_exchange_mapping is None:
            raise ValueError(
                "The DSpark drafter's one-launch window partial is the partial of its Helix exchange."
            )
        self._helix_one_launch = bool(helix_one_launch_partial) and not context_kv_only
        self._helix_fused_norm_rope = (
            bool(helix_fused_norm_rope) and helix_mapping is not None and not context_kv_only
        )
        self._helix_plan_kernel = (
            bool(helix_plan_kernel) and helix_mapping is not None and not context_kv_only
        )
        self._tp_fusions = bool(tp_fusions) and not context_kv_only
        if mxfp8_max_rows is not None and not context_kv_only:
            if min(mxfp8_max_rows) < 0:
                raise ValueError(
                    f"The DSpark drafter's MXFP8 row bounds are 0 (off) or row counts: {mxfp8_max_rows}"
                )
            if max(mxfp8_max_rows) > 0:
                # The MXFP8 projection's kernels are CuTe DSL kernels: imported only for a drafter that asks for a
                # copy. The load compiles its few-row kernels for 1 to the bound rows, and they serve no more rows
                # than this: the rows of a larger bound would run the general MXFP8 GEMM, which no load compiled.
                from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.mxfp8_linear import (
                    MXFP8_LOWM_MAX_M,
                )

                if max(mxfp8_max_rows) > MXFP8_LOWM_MAX_M:
                    raise ValueError(
                        f"The DSpark drafter's MXFP8 row bounds are at most {MXFP8_LOWM_MAX_M} rows, the most "
                        f"the MXFP8 projection's few-row kernels serve: {mxfp8_max_rows}"
                    )
            self._mxfp8_max_rows = mxfp8_max_rows
        self._fused_gate_up_silu = bool(fused_gate_up_silu) and not context_kv_only
        model_config = replace(draft_config, spec_config=None, lm_head_gather_output=False)
        # ModelConfig.extra_attrs is init=False, so replace() does not carry the shared custom-op registries.
        model_config.extra_attrs = draft_config.extra_attrs
        self.model_config = model_config
        self.config = model_config.pretrained_config

        dflash_config = getattr(cfg, "dflash_config", None) or {}
        config_mask = dflash_config.get(
            "mask_token_id", getattr(cfg, "mask_token_id", cfg.vocab_size)
        )
        self.mask_token_id = int(config_mask if mask_token_id is None else mask_token_id)
        shift_label = dspark_head_config(cfg, "shift_label")
        # On unless the checkpoint turns it off: block slot j predicts draft token j + 1, and slot 0 holds the
        # anchor.
        self.shift_label = True if shift_label is None else bool(shift_label)
        self._markov_rank = int(dspark_head_config(cfg, "markov_rank") or 0)
        head_type = str(dspark_head_config(cfg, "markov_head_type") or "vanilla").lower()
        if self._markov_rank > 0 and head_type != "vanilla":
            raise ValueError(
                f"The Kimi K3.1 DSpark drafter runs the vanilla Markov head, got markov_head_type {head_type!r}."
            )
        self.markov_w1 = None  # [vocab, rank]
        self.markov_w2 = None  # [vocab, rank]
        # The configured width replaces the checkpoint's block_size for the draft block and the worker.
        self.block_size = int(max_draft_len) + (0 if self.shift_label else 1)
        # The target's, set after construction (logits processor) and at load (embedding and LM head).
        self.logits_processor = None
        self.lm_head = None
        self.context_kv_only = context_kv_only

        if helix_mapping is not None:
            # Only the attention sees CP: the rest is built on the repurposed mapping (CP ranks become TP ranks),
            # which is then restored.
            frozen, model_config._frozen = model_config._frozen, False
            model_config.mapping = helix_mapping.repurpose_helix_cp_to_tp()
            model_config._frozen = frozen
        self.model = DSparkBackbone(model_config, context_kv_only, helix_mapping)
        if helix_mapping is not None:
            frozen, model_config._frozen = model_config._frozen, False
            model_config.mapping = helix_mapping
            model_config._frozen = frozen

        self._window = int(window)
        # Every read is inside the window, so the worker may keep a window-bounded context ring.
        self._ctx_ring_window = self._window
        # Set by the worker (max requests x block width); this drafter sizes nothing by it.
        self._max_block_rows = 0

        attn0 = self.model.layers[0].self_attn
        self.num_kv_heads = attn0.num_kv_heads
        self.head_dim = attn0.head_dim
        self._helix_fused_norm_rope = (
            self._helix_fused_norm_rope and self._fused_norm_rope_takes_heads(attn0.num_heads_tp)
        )
        # The worker's cache contract: one [K | V] row of every KV head per token and layer.
        self._num_attn_layers = len(self.model.layers)
        self._num_heads = attn0.num_heads_tp
        self._head_dim = 2 * self.num_kv_heads * self.head_dim
        # Every layer's [k_proj | v_proj] stacked and its K norms: built on first use.
        self._fused_kv_weight = None
        self._k_norm_stacked = None
        self._k_norm_eps = cfg.rms_norm_eps

        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        rope_type = rope.get("rope_type") or rope.get("type") or "default"
        if rope_type != "default":
            raise ValueError(
                f"The Kimi K3.1 DSpark drafter rotates with plain RoPE, got rope_type {rope_type!r}."
            )
        self._rope_theta = float(rope.get("rope_theta") or getattr(cfg, "rope_theta", 10000.0))
        self._rope_positions = int(
            getattr(draft_config, "max_seq_len", None)
            or getattr(cfg, "max_position_embeddings", 163840)
        )
        self._rope_freqs = None
        self._rope_freqs_cap = None
        logger.info(
            f"K3.1 DSpark drafter: {self._num_attn_layers} layers, {self._num_heads} query heads per rank over "
            f"{self.num_kv_heads} KV heads, block {self.block_size} (shift_label {self.shift_label}), window "
            f"{self._window}, Markov rank {self._markov_rank}, mask token {self.mask_token_id}"
        )

    @property
    def draft_model_full(self) -> "K31DSparkDraftModel":
        """The drafter itself: the engine worker's input preparation for a Helix drafter reads the embedding as
        ``draft_model_full.model.embed_tokens``."""
        return self

    @property
    def has_markov_head(self) -> bool:
        return self._markov_rank > 0 and self.markov_w1 is not None

    def reads_managed_ctx_pages(self, tokens_per_block: int) -> bool:
        """The engine does not append this drafter's layers to the target's KV cache manager: its context lives in
        the worker's ring or the family's unified draft cache."""
        del tokens_per_block
        return False

    @property
    def reads_helix_sharded_ctx_pages(self) -> bool:
        """Not through the engine's appended draft layers (:meth:`reads_managed_ctx_pages`); the family's unified
        draft cache carries the Helix-sharded context."""
        return False

    # -- weights -----------------------------------------------------------

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs) -> None:
        """The drafter checkpoint: ``fc`` / ``hidden_norm``, the Markov head, the mask token's trained embedding
        row, and this rank's shards of the backbone. A context-only drafter takes only ``fc`` / ``hidden_norm`` and
        each layer's K and V projections and K norm. The checkpoint's names are the modules' own, so
        ``weight_mapper`` is not used."""
        del weight_mapper, kwargs
        attn0 = self.model.layers[0].self_attn
        weights = split_fused_qkv(
            weights, attn0.num_heads * attn0.head_dim, attn0.num_kv_heads * attn0.head_dim
        )
        missing = [k for k in self.WRAPPER_OWNED_WEIGHTS if k not in weights]
        if missing:
            raise ValueError(f"The DSpark drafter checkpoint is missing {missing}.")
        device = torch.device("cuda")
        fc = weights["fc.weight"]
        self.fc = nn.Linear(fc.shape[1], fc.shape[0], bias=False, device=device, dtype=fc.dtype)
        self.fc.weight.data.copy_(fc)
        norm = weights["hidden_norm.weight"]
        self.hidden_norm = nn.RMSNorm(
            norm.shape[0],
            eps=getattr(self.config, "rms_norm_eps", 1e-6),
            device=device,
            elementwise_affine=True,
            dtype=norm.dtype,
        )
        self.hidden_norm.weight.data.copy_(norm)
        consumed = set(self.WRAPPER_OWNED_WEIGHTS)
        if not self.context_kv_only:
            consumed |= self._load_markov_head(weights, device)
            self._load_mask_row(weights, device)
        consumed |= self._load_backbone_weights(weights, device)
        unused = sorted(
            k for k in weights if k not in consumed and not k.startswith(_UNUSED_WEIGHT_PREFIXES)
        )
        if unused and not self.context_kv_only:
            logger.warning(
                f"K3.1 DSpark drafter: {len(unused)} checkpoint tensors are not loaded: "
                f"{unused[:8]}{' ...' if len(unused) > 8 else ''}"
            )
        if self._helix_one_launch:
            self._prewarm_helix_window_kernel(device)
        if self._helix_fused_norm_rope:
            self._refresh_fused_qkv_weights()
            self._prewarm_fused_norm_rope(device)
        if self._helix_plan_kernel:
            self._prewarm_helix_plan_kernel(device)
        if self._tp_fusions:
            self._load_tp_fusions()
        if self._fused_gate_up_silu:
            self._load_gate_up_silu_kernel()
        self._load_mxfp8_copies()

    def _mxfp8_copy(self, ops, weight: torch.Tensor, max_rows: int):
        """``(E4M3 values, R128c4 scales)`` of a projection ``weight`` for the family's MXFP8 projection
        (``ops.mxfp8_project``) at 1 to ``max_rows`` rows, with that projection's few-row kernels compiled (here, not
        at the first step of each row count). None where the bound is 0, the weight is not a BF16 ``[N, K]`` on a
        GPU, or the few-row kernels do not serve it (``TRTLLM_K31_MXFP8_LOWM=0``, a shape they have no tiles for,
        where the projection would quantize the rows and run the general MXFP8 GEMM): the projection then keeps its
        BF16 call."""
        if (
            max_rows <= 0
            or weight.dim() != 2
            or weight.device.type != "cuda"
            or weight.dtype != torch.bfloat16
            or weight.shape[1] % ops.MXFP8_SF_VEC
            or not ops.mxfp8_lowm_enabled()
        ):
            return None
        values, scale = ops.mxfp8_quantize_weight(weight)
        if not ops.mxfp8_prewarm_project(values, scale, max_rows):
            return None
        return values, scale

    def _load_mxfp8_copies(self) -> None:
        """Build the MXFP8 copies of the drafter's own projections (``mxfp8_max_rows``) from the weights just
        loaded, in place of an earlier load's: ``fc``, the context rows' ``[K | V]`` stack (stacked here, as the
        first context rows would stack it), every layer's stacked ``[q | k | v]`` and every layer's MLP down
        projection, each where its bound is above 0. A projection ``tp_fusions`` fuses keeps its BF16 weight
        alone, and the layers' projections are copied for every layer or for none."""
        rows = self._mxfp8_max_rows
        if not (rows.fc or rows.context_kv or rows.qkv or rows.down):
            return
        # The MXFP8 projection's kernels are CuTe DSL kernels: imported only for a drafter that asks for a copy.
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import mxfp8_linear as ops

        layers = self.model.layers
        start = time.perf_counter()
        self._fc_mxfp8 = self._context_kv_mxfp8 = self._qkv_mxfp8 = self._down_mxfp8 = None
        if rows.fc and not self._fc_rows:
            self._fc_mxfp8 = self._mxfp8_copy(ops, self.fc.weight.data, rows.fc)
        if rows.context_kv:
            self._build_fused_kv_buffers()
            self._context_kv_mxfp8 = self._mxfp8_copy(ops, self._fused_kv_weight, rows.context_kv)
        if rows.qkv and self._fused_qkv_weight is not None:
            copies = tuple(
                self._mxfp8_copy(ops, stack, rows.qkv) for stack in self._fused_qkv_weight
            )
            self._qkv_mxfp8 = copies if all(copy is not None for copy in copies) else None
        if rows.down and not self._down_rows:
            copies = tuple(
                self._mxfp8_copy(ops, layer.mlp.down_proj.weight.data, rows.down)
                for layer in layers
            )
            self._down_mxfp8 = copies if all(copy is not None for copy in copies) else None
        asked = (
            ("fc", self._fc_mxfp8 and (self._fc_mxfp8,), rows.fc),
            (
                "the context rows' [K | V] stack",
                self._context_kv_mxfp8 and (self._context_kv_mxfp8,),
                rows.context_kv,
            ),
            ("every layer's [q | k | v] stack", self._qkv_mxfp8, rows.qkv),
            ("every layer's MLP down projection", self._down_mxfp8, rows.down),
        )
        self._report_mxfp8_copies(ops, asked, time.perf_counter() - start)

    def _report_mxfp8_copies(self, ops, asked, seconds: float) -> None:
        """Keep the MXFP8 projection's module where a load built a copy, and say which projections run on one, up
        to how many rows, what the copies hold beside the BF16 weights, and which projections a bound was given
        for that keep their BF16 call. ``asked`` is ``(name, the projection's copies or None, its row bound)`` per
        projection."""
        built, kept, size = [], [], 0
        for what, copies, max_rows in asked:
            if copies:
                built.append(f"{what} at up to {max_rows} rows")
                size += sum(values.numel() + scale.numel() for values, scale in copies)
            elif max_rows:
                kept.append(what)
        if built:
            self._mxfp8_ops = ops
            logger.info(
                f"K3.1 DSpark drafter: MXFP8 copies of {', '.join(built)} ({size / 2**20:.0f} MiB beside the "
                f"BF16 weights; quantized and their kernels compiled at load in {seconds:.1f} s)"
            )
        if kept:
            logger.info(
                f"K3.1 DSpark drafter: no MXFP8 copy is built of {', '.join(kept)}, which keep the BF16 call"
            )

    def _load_head_mxfp8_copy(self) -> None:
        """Build the MXFP8 copy of the draft head (``mxfp8_max_rows.head``) once the target's LM head is shared, in
        place of an earlier load's: of a head that is one BF16 projection without bias or quantization writing
        BF16 logits, so that its weight is the whole call the worker makes for the block logits."""
        self._head_mxfp8 = None
        max_rows = self._mxfp8_max_rows.head
        if not max_rows:
            return
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import mxfp8_linear as ops

        start = time.perf_counter()
        head = self.lm_head
        weight = getattr(head, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and getattr(head, "bias", None) is None
            and not getattr(head, "has_any_quant", True)
            and getattr(head, "output_dtype", None) in (None, weight.dtype)
        ):
            self._head_mxfp8 = self._mxfp8_copy(ops, weight.data, max_rows)
        asked = (("the draft head", self._head_mxfp8 and (self._head_mxfp8,), max_rows),)
        self._report_mxfp8_copies(ops, asked, time.perf_counter() - start)

    def _load_gate_up_silu_kernel(self) -> None:
        """Set up the one-launch MLP gate / up projection and SiLU-and-multiply (``fused_gate_up_silu``) from the
        weights just loaded, in place of an earlier load's: the kernel's tactic for every row count it serves,
        every layer's ``[gate | up]`` rows in the order of those tactics' tiles, kept beside the weight, and the
        kernel compiled for every tactic (one launch over zeros each), so that no step compiles one. Nothing is set
        up for weights that are not BF16 on a GPU, a projection wider than a rank's shard
        (``_GATE_UP_SILU_MAX_FEATURES``) or a shape the kernel has no tactic for: every call then runs the
        projection and the activation."""
        self._gate_up_ops = self._gate_up_tactics = self._gate_up_tiled = None
        weights = [layer.mlp.gate_up_proj.weight.data for layer in self.model.layers]
        out_features, in_features = weights[0].shape
        ops, tactics = None, {}
        if (
            weights[0].device.type == "cuda"
            and weights[0].dtype == torch.bfloat16
            and out_features <= _GATE_UP_SILU_MAX_FEATURES
        ):
            # The kernel is a CuTe DSL kernel: imported only for weights it can read.
            from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import (
                splitk_chunked as ops,
            )

            for rows in range(1, _GATE_UP_SILU_MAX_ROWS + 1):
                tactic = ops.dspark_gate_up_swiglu_config(rows, out_features, in_features)
                if tactic is not None:
                    tactics[rows] = tuple(tactic)
        if not tactics:
            logger.info(
                f"K3.1 DSpark drafter: no one-launch kernel serves the MLP gate / up projection "
                f"[{out_features}, {in_features}] ({weights[0].dtype} on {weights[0].device}), which keeps the "
                f"projection and the activation"
            )
            return
        start = time.perf_counter()
        pdl = get_env_enable_pdl()
        tiled = {
            height: [ops.permute_gate_up_weight(weight, height).t() for weight in weights]
            for height in sorted({tactic[0] for tactic in tactics.values()})
        }
        # One launch per tactic, at the fewest rows it serves.
        fewest = {}
        for rows, tactic in tactics.items():
            fewest.setdefault(tactic, rows)
        for tactic, rows in fewest.items():
            x = torch.zeros((rows, in_features), dtype=torch.bfloat16, device=weights[0].device)
            out = x.new_empty((rows, out_features // 2))
            ops.run_chunked_splitk_swiglu(x, tiled[tactic[0]][0], out, pdl, tactic)
        self._gate_up_ops, self._gate_up_tactics = ops, tactics
        self._gate_up_tiled, self._gate_up_pdl = tiled, pdl
        size = sum(weight.numel() * weight.element_size() for weight in weights) * len(tiled)
        logger.info(
            f"K3.1 DSpark drafter: the MLP gate / up projection and its SiLU-and-multiply run in one kernel launch "
            f"at {_row_spans(tactics)} rows ({len(fewest)} tactics compiled at load in "
            f"{time.perf_counter() - start:.1f} s; the reordered weights hold {size / 2**20:.0f} MiB beside the "
            f"layers' own)"
        )

    def _load_tp_fusions(self) -> None:
        """Set up the fused row-parallel projections (``tp_fusions``) when the weights load: find the MNNVL group
        the MLP down projection reduces over, keep this rank's columns of ``fc`` for it, compile every kernel the
        fused calls launch, so that no step compiles one, and keep the row counts those kernels serve: ``o_proj``
        and the down projection at the rows every layer's is served, ``fc`` at its own. A step is fused where its
        row count is among them and nothing else is asked of it, so the ranks, which decode the same rows, take
        the same branch. Without such a group nothing is set up and every call runs the three launches."""
        layers = self.model.layers
        all_reduce = layers[0].mlp.down_proj.all_reduce
        group = mnnvl_group(all_reduce)
        if group is None or group[0].tp_size <= 1:
            logger.info(
                "K3.1 DSpark drafter: the row-parallel projections' all-reduce is not an MNNVL group's, so they "
                "keep the projection, the all-reduce and the norm as three launches"
            )
            return
        # The two-launch forms are CuTe DSL kernels: imported only for a group they can serve.
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import (
            dspark_push_add_rmsnorm as ops,
        )

        world, rank = group[0].tp_size, group[0].tp_rank
        start = time.perf_counter()
        o_proj_rows = down_rows = None
        for index, layer in enumerate(layers):
            o_proj, down_proj = layer.self_attn.o_proj, layer.mlp.down_proj
            # Each projection with the norm that reads its sum, as the block decode pairs them.
            last = index + 1 == len(layers)
            after = self.model.norm if last else layers[index + 1].input_layernorm
            served = ops.k31_dspark_push_compile(
                o_proj.weight,
                o_proj.all_reduce,
                layer.post_attention_layernorm.weight,
                has_residual=True,
            )
            o_proj_rows = served if o_proj_rows is None else o_proj_rows & served
            served = ops.k31_dspark_push_compile(
                down_proj.weight, down_proj.all_reduce, after.weight, has_residual=True
            )
            down_rows = served if down_rows is None else down_rows & served
        # fc is split only where the push GEMM has a tactic for a rank's columns, and every rank's slice of the
        # features starts at a 32-byte address (columns of 16 BF16 elements); the whole weight stays for the calls
        # the fused form does not serve.
        features = self.fc.weight.shape[1]
        width = features // world
        fc_rows, fc_columns = _NO_ROWS, "whole"
        if features == width * world and width % 16 == 0:
            columns = slice(rank * width, (rank + 1) * width)
            shard = self.fc.weight.data[:, columns].contiguous()
            fc_rows = ops.k31_dspark_push_compile(
                shard,
                all_reduce,
                self.hidden_norm.weight,
                has_residual=False,
                tokens_row_stride=features,
            )
            if fc_rows:
                self._fc_shard, self._fc_columns = shard, columns
                fc_columns = f"columns {columns.start} to {columns.stop} of {features}"
        if not (o_proj_rows or down_rows or fc_rows):
            logger.info(
                f"K3.1 DSpark drafter: no fused kernel serves rank {rank}'s row-parallel projections over "
                f"{world} ranks, which keep the projection, the all-reduce and the norm as three launches"
            )
            return
        self._tp_fusion_ops = ops
        self._o_proj_rows, self._down_rows, self._fc_rows = o_proj_rows, down_rows, fc_rows
        logger.info(
            f"K3.1 DSpark drafter: rank {rank} of {world} runs its row-parallel projections, their all-reduce and "
            f"the norm after it in two kernel launches (kernels compiled at load in "
            f"{time.perf_counter() - start:.1f} s): o_proj at {_row_spans(o_proj_rows)} rows, the MLP down "
            f"projection at {_row_spans(down_rows)} rows, fc ({fc_columns}) at {_row_spans(fc_rows)} rows"
        )

    def _prewarm_helix_plan_kernel(self, device: torch.device) -> None:
        """Compile the one-launch window plan of the Helix block decode at load, for the page size of the Helix
        mapping's ``cp_config`` and the dtypes of a step's page table (int32), table rows and lengths (int64), so
        that the first decode step does not compile it. Without a page size there the kernel compiles at the first
        decode step, with a warning here."""
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dspark_helix_window_plan import (
            prewarm_dspark_helix_window_plan,
        )

        helix = self._helix_mapping
        mapping = helix if self._helix_exchange_mapping is None else self._helix_exchange_mapping
        page_size = (getattr(mapping, "cp_config", None) or {}).get("tokens_per_block")
        if not page_size:
            logger.warning(
                f"DSpark block decode: rank {helix.cp_rank}'s one-launch window plan is not compiled at load (no "
                f"cp_config.tokens_per_block to size it by): it compiles at the first decode step"
            )
            return
        dtypes = (torch.int32, torch.int64, torch.int64)
        start = time.perf_counter()
        if prewarm_dspark_helix_window_plan(
            device,
            self.block_size,
            self._window,
            int(page_size),
            helix.cp_size,
            helix.cp_rank,
            *dtypes,
        ):
            self._helix_plan_kernel_warm = (self.block_size, self._window, int(page_size), *dtypes)
            logger.info(
                f"DSpark block decode: one-launch window plan compiled at load in "
                f"{time.perf_counter() - start:.1f} s (rank {helix.cp_rank}: block {self.block_size}, window "
                f"{self._window}, pages of {int(page_size)})"
            )

    def _report_helix_plan_kernel(
        self,
        tables: torch.Tensor,
        rows: torch.Tensor,
        lengths: torch.Tensor,
        block: int,
        page_size: int,
    ) -> bool:
        """Say once, at the first block decode, whether this rank's window plan runs in one kernel launch, and
        whether the load compiled the kernel for this step's sizes and dtypes; a table, rows or lengths the kernel
        does not take keep the PyTorch plan. Returns whether it runs."""
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dspark_helix_window_plan import (
            dspark_helix_window_plan_runs,
        )

        self._helix_plan_kernel_reported = True
        helix = self._helix_mapping
        if dspark_helix_window_plan_runs(
            tables, rows, lengths, block, self._window, page_size, helix.cp_size
        ):
            step = (block, self._window, page_size, tables.dtype, rows.dtype, lengths.dtype)
            compiled = "at load" if step == self._helix_plan_kernel_warm else "at this step"
            logger.info(
                f"DSpark block decode: rank {helix.cp_rank}'s window plan runs in one kernel launch (block "
                f"{block}, window {self._window}, pages of {page_size}, compiled {compiled})"
            )
            return True
        self._helix_plan_kernel = False
        logger.warning(
            f"DSpark block decode: the one-launch window plan does not take a {tables.dtype} page table with "
            f"{rows.dtype} rows and {lengths.dtype} lengths on {lengths.device} for a block of {block} and a "
            f"window of {self._window}; rank {helix.cp_rank} keeps the PyTorch plan"
        )
        return False

    def _fused_norm_rope_takes_heads(self, num_heads: int) -> bool:
        """Whether the one-launch norm and RoPE takes this rank's ``num_heads`` query heads: its kernel reads whole
        groups of query heads per KV head, which an attention TP split of the query heads may not leave. The
        drafter then keeps the PyTorch norm and RoPE, and says so."""
        if num_heads % self.num_kv_heads == 0:
            return True
        logger.warning(
            f"DSpark block decode: the one-launch norm and RoPE reads whole groups of query heads per KV head, "
            f"not this rank's {num_heads} query heads over {self.num_kv_heads} KV heads; the drafter keeps the "
            f"PyTorch norm and RoPE"
        )
        return False

    def _build_fused_qkv_weights(self) -> None:
        """Stack each layer's ``[q_proj | k_proj | v_proj]`` rows: one projection gives the row the one-launch norm
        and RoPE reads. ``q_proj`` then reads its rows of the stack. ``k_proj`` and ``v_proj`` keep their own (the
        context rows read them stacked over the layers, ``_build_fused_kv_buffers``), so the stacks hold K and V a
        second time: ``2 * num_kv_heads * head_dim * hidden_size`` weights per layer. Built when the weights load,
        with the kernel; the first block decode builds it for a drafter whose weights were set another way."""
        if self._fused_qkv_weight is not None:
            return
        stacks = []
        for layer in self.model.layers:
            attn = layer.self_attn
            stack = torch.cat((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight), 0)
            attn.q_proj.weight.data = stack[: attn.q_proj.weight.shape[0]]
            stacks.append(stack)
        self._fused_qkv_weight = stacks

    def _refresh_fused_qkv_weights(self) -> None:
        """The K and V rows of the stacks an earlier load built, from the weights just loaded (``q_proj`` loaded
        into its rows of them). In place: a captured graph reads the stacks."""
        for layer, stack in zip(self.model.layers, self._fused_qkv_weight or ()):
            attn = layer.self_attn
            q_rows, kv_rows = attn.q_proj.weight.shape[0], attn.k_proj.weight.shape[0]
            stack[q_rows : q_rows + kv_rows].copy_(attn.k_proj.weight)
            stack[q_rows + kv_rows :].copy_(attn.v_proj.weight)

    def _block_row_slots(self, num_tokens: int, device: torch.device):
        """``(arange(num_tokens), num_tokens zeros)`` int32 on ``device``: the block rows' page and offset."""
        if self._block_row_slots_by_count is None:
            self._block_row_slots_by_count = {}
        slots = self._block_row_slots_by_count.get(num_tokens)
        if slots is None:
            slots = (
                torch.arange(num_tokens, dtype=torch.int32, device=device),
                torch.zeros(num_tokens, dtype=torch.int32, device=device),
            )
            # Slots built inside a graph capture are that graph's: nothing else may read them.
            if device.type != "cuda" or not torch.cuda.is_current_stream_capturing():
                self._block_row_slots_by_count[num_tokens] = slots
        return slots

    def _fused_norm_rope_runs(self, hidden_states: torch.Tensor) -> bool:
        """Whether the one-launch norm and RoPE takes the block's hidden states: BF16 on a GPU, where its kernel
        (not its PyTorch reference) runs."""
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import k31_dspark_gqa_ops

        return (
            k31_dspark_gqa_ops._TRITON_AVAILABLE
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
        )

    def _prewarm_fused_norm_rope(self, device: torch.device) -> None:
        """Compile the one-launch norm and RoPE of the Helix block decode at load: one launch over one block of
        zeros, which has a step's dtypes and strides (Triton compiles by those, not by the token count)."""
        attn = self.model.layers[0].self_attn
        head_dim, heads, kv_heads = self.head_dim, attn.num_heads_tp, self.num_kv_heads
        qkv = torch.zeros(
            (self.block_size, (heads + 2 * kv_heads) * head_dim),
            dtype=attn.q_proj.weight.dtype,
            device=device,
        )
        if not self._fused_norm_rope_runs(qkv):
            return
        self._build_fused_qkv_weights()
        start = time.perf_counter()
        fused_block_norm_rope(
            qkv,
            attn.q_norm.weight,
            attn.q_norm.variance_epsilon,
            attn.k_norm.weight,
            attn.k_norm.variance_epsilon,
            torch.zeros((self.block_size, head_dim), dtype=torch.float32, device=device),
            *self._block_row_slots(self.block_size, device),
            heads,
            kv_heads,
            head_dim,
        )
        logger.info(
            f"DSpark block decode: one-launch query / key norm and RoPE compiled at load in "
            f"{time.perf_counter() - start:.1f} s ({heads} query heads, {kv_heads} KV heads of {head_dim})"
        )

    def _report_helix_fused_norm_rope(self, hidden_states: torch.Tensor) -> bool:
        """Say once, at the first block decode, whether this rank's query / key norm and RoPE run in one kernel
        launch per layer; hidden states the kernel does not take keep :func:`rms_norm_rope`. Returns whether they
        do."""
        self._helix_fused_norm_rope_reported = True
        rank = self._helix_mapping.cp_rank
        if self._fused_norm_rope_runs(hidden_states):
            logger.info(
                f"DSpark block decode: rank {rank}'s query / key norm and RoPE run in one kernel launch per "
                f"layer, on one [q | k | v] projection"
            )
            return True
        self._helix_fused_norm_rope = False
        logger.warning(
            f"DSpark block decode: the one-launch norm and RoPE does not take {hidden_states.dtype} hidden "
            f"states on {hidden_states.device}; rank {rank} keeps the PyTorch norm and RoPE"
        )
        return False

    def _prewarm_helix_window_kernel(self, device: torch.device) -> None:
        """Compile the one-launch window partial of the Helix block decode at load, so that the first decode step
        does not. The kernel is compiled for the plan's past rows, which follow the page size: the exchange
        mapping's ``cp_config`` carries it (``tokens_per_block``, the KV cache's). Without one the kernel compiles
        at the first decode step."""
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dspark_helix_window_partial import (
            dspark_helix_window_heads_per_program,
            prewarm_dspark_helix_window_partial,
        )

        helix = self._helix_mapping
        page_size = self._helix_exchange_mapping.cp_config.get("tokens_per_block")
        if not page_size:
            logger.info(
                "DSpark block decode: the one-launch window partial compiles at the first decode step (no "
                "cp_config.tokens_per_block to size it by at load)"
            )
            return
        past = helix_gqa_window_past_rows(self._window, int(page_size), helix.cp_size)
        start = time.perf_counter()
        if not prewarm_dspark_helix_window_partial(
            device, self._num_heads, self.num_kv_heads, self.head_dim, self.block_size, past
        ):
            return
        self._helix_one_launch_warm = (self.block_size, past)
        heads = dspark_helix_window_heads_per_program(
            self._num_heads, self.num_kv_heads, self.block_size
        )
        logger.info(
            f"DSpark block decode: one-launch window partial compiled at load in "
            f"{time.perf_counter() - start:.1f} s (rank {helix.cp_rank}: block {self.block_size}, {past} past "
            f"rows, {heads} query heads per program)"
        )

    def _report_helix_one_launch(self, query, pool, plan, block_rows) -> None:
        """Say once, at the first block decode, whether this rank's window partial runs in one kernel launch. A
        query or pool the kernel does not take (not BF16 on a GPU) keeps the PyTorch partial."""
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dspark_helix_window_partial import (
            dspark_helix_window_partial_runs,
        )

        self._helix_one_launch_reported = True
        rank = self._helix_mapping.cp_rank
        shape = (plan[3].shape[1], plan[0].shape[1])
        if dspark_helix_window_partial_runs(
            query, pool, plan, block_rows, self.num_kv_heads, self.head_dim
        ):
            compiled = "at load" if shape == self._helix_one_launch_warm else "at this step"
            logger.info(
                f"DSpark block decode: rank {rank}'s window partial runs in one kernel launch (block "
                f"{shape[0]}, {shape[1]} past rows, compiled {compiled})"
            )
        else:
            self._helix_one_launch = False
            logger.warning(
                f"DSpark block decode: the one-launch window partial does not take {query.dtype} queries over "
                f"{pool.dtype} rows; rank {rank} keeps the PyTorch partial"
            )

    def _load_markov_head(self, weights: Dict, device: torch.device) -> set:
        """The vanilla Markov head's ``[vocab, rank]`` tensors; returns the checkpoint names it took."""
        found = {
            key: next((name for name in names if name in weights), None)
            for key, names in _MARKOV_WEIGHT_NAMES.items()
        }
        if self._markov_rank <= 0:
            if any(found.values()):
                raise ValueError(
                    "The DSpark drafter ships a Markov head but its config resolves markov_rank 0: loading it "
                    "would drop the head silently."
                )
            return set()
        vocab = self.config.vocab_size
        for key, name in found.items():
            if name is None:
                raise ValueError(
                    f"The DSpark drafter declares markov_rank {self._markov_rank} but its checkpoint has no "
                    f"{_MARKOV_WEIGHT_NAMES[key][0]}."
                )
            if tuple(weights[name].shape) != (vocab, self._markov_rank):
                raise ValueError(
                    f"The DSpark drafter's {name} has shape {tuple(weights[name].shape)}, expected "
                    f"[vocab, markov_rank] = ({vocab}, {self._markov_rank})."
                )
        self.markov_w1 = weights[found["markov_w1"]].to(device).contiguous()
        self.markov_w2 = weights[found["markov_w2"]].to(device).contiguous()
        return set(found.values())

    def _load_mask_row(self, weights: Dict, device: torch.device) -> None:
        """Keep the checkpoint's own embedding row of the mask token (``mask_token_embedding``), which the target's
        embedding has not trained; the block's masked slots read it instead of the shared lookup."""
        weight = weights.get("embed_tokens.weight")
        if weight is None:
            return
        if weight.dim() != 2 or weight.shape[1] != self.config.hidden_size:
            raise ValueError(
                f"The DSpark drafter's embed_tokens.weight has shape {list(weight.shape)}, expected "
                f"[rows, {self.config.hidden_size}]."
            )
        if not 0 <= self.mask_token_id < weight.shape[0]:
            raise ValueError(
                f"The DSpark drafter's mask token {self.mask_token_id} is not a row of its embed_tokens.weight "
                f"({weight.shape[0]} rows)."
            )
        self.mask_token_embedding = weight[self.mask_token_id].to(
            device=device, dtype=self.config.torch_dtype
        )

    def _load_backbone_weights(self, weights: Dict, device: torch.device) -> set:
        """This rank's shards of the backbone tensors (``K31Linear.load_shard``, the engine ``Linear``'s even split;
        ``gate_up_proj`` is this rank's ``[gate | up]`` rows), copied into the holders through ``device``. Returns
        the checkpoint names it took."""
        sources = {}
        for name, module in self.model.named_modules():
            if isinstance(module, K31RMSNorm):
                sources[name] = (module, (f"{name}.weight",))
            elif isinstance(module, K31Linear):
                if name.endswith(".mlp.gate_up_proj"):
                    mlp = name[: -len("gate_up_proj")]
                    sources[name] = (module, (f"{mlp}gate_proj.weight", f"{mlp}up_proj.weight"))
                else:
                    sources[name] = (module, (f"{name}.weight",))
        missing = sorted(k for _, keys in sources.values() for k in keys if k not in weights)
        if missing:
            raise ValueError(
                f"The DSpark drafter checkpoint provides no {missing[:8]}{' ...' if len(missing) > 8 else ''}."
            )
        for module, keys in sources.values():
            if isinstance(module, K31RMSNorm):
                module.weight.data.copy_(weights[keys[0]])
            else:
                module.weight.data.copy_(
                    torch.cat([module.load_shard(weights[k], device) for k in keys])
                )
        return {k for _, keys in sources.values() for k in keys}

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share the target's embedding and LM head; a context-only drafter reads neither. The draft head's MXFP8
        copy (``mxfp8_max_rows``) is built here, of the LM head as the target loaded it."""
        if self.context_kv_only:
            return
        self.model.embed_tokens = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head
        self._load_head_mxfp8_copy()

    # -- heads -------------------------------------------------------------

    def apply_markov_chain_logits(
        self, base_logits: torch.Tensor, first_prev_tokens: torch.Tensor, tp_exchange=None
    ) -> torch.Tensor:
        """The block logits with the vanilla Markov head's greedy-chained bias: step ``i`` adds
        ``markov_w2 @ markov_w1[prev_i]``, ``prev_0`` the anchor token and ``prev_i`` the argmax of step ``i - 1``'s
        biased logits. ``base_logits`` is ``[B, K, vocab]`` float32, or this rank's vocab shard with the TP group's
        ``tp_exchange``. Unchanged without a Markov head."""
        if not self.has_markov_head:
            return base_logits
        return markov_chain_logits(
            base_logits, first_prev_tokens, self.markov_w1, self.markov_w2, tp_exchange
        )

    def mxfp8_head_logits(self, lm_head, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        """This rank's block logits ``hidden_states @ lm_head.weight^T`` on the draft head's MXFP8 copy
        (``mxfp8_max_rows``): the rows of the LM head this rank holds, in the head's BF16. None where the copy does
        not serve the call (no copy, an ``lm_head`` that is not the drafter's, more rows than the bound): the
        worker then asks the head itself. Only a worker that calls this reads the copy: the drafter's own head
        calls (``logits_processor`` over ``lm_head``) are the BF16 head's."""
        if self._head_mxfp8 is None or lm_head is not self.lm_head:
            return None
        return self._mxfp8_projection(self._head_mxfp8, self._mxfp8_max_rows.head, hidden_states)

    # -- MXFP8 copies ------------------------------------------------------

    def _mxfp8_projection(self, copy, max_rows: int, x: torch.Tensor) -> Optional[torch.Tensor]:
        """``x @ weight^T`` on a projection's MXFP8 ``copy`` for ``[rows, K]`` ``x`` of 1 to ``max_rows`` rows
        (``mxfp8_max_rows``); None for any other call (no copy, another shape, more rows), which the caller then
        runs on the BF16 weight. Only the shape of ``x`` is asked, so every rank takes the same branch."""
        if copy is None or x.dim() != 2 or not 0 < x.shape[0] <= max_rows:
            return None
        return self._mxfp8_ops.mxfp8_project(x, *copy)

    def _gate_up_silu(self, layer_idx: int, x: torch.Tensor) -> Optional[torch.Tensor]:
        """``silu(gate) * up`` of layer ``layer_idx``'s ``[gate | up]`` projection of ``x`` in one kernel launch
        (``fused_gate_up_silu``), at a row count the load compiled the kernel for. None at any other row count and
        for rows the kernel does not read where they are (not contiguous BF16 at a 32-byte address): the caller
        then runs the projection and the activation."""
        if self._gate_up_ops is None:
            return None
        tactic = self._gate_up_tactics.get(x.shape[0])
        if (
            tactic is None
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 32
        ):
            return None
        weight_t = self._gate_up_tiled[tactic[0]][layer_idx]
        out = x.new_empty((x.shape[0], weight_t.shape[1] // 2))
        return self._gate_up_ops.run_chunked_splitk_swiglu(
            x, weight_t, out, self._gate_up_pdl, tactic
        )

    # -- target features ---------------------------------------------------

    def project_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_norm(fc(hidden_states))``: the captured target features in the drafter's hidden space. Where
        ``fc`` is split (``tp_fusions``), at a row count the load compiled the fused form for, each rank projects
        its columns of the features and the group's all-reduce applies the norm; every rank holds the same
        features. Where ``fc`` has an MXFP8 copy (``mxfp8_max_rows``), calls of up to its row bound project on
        it."""
        hidden_states = hidden_states.to(self.fc.weight.dtype)
        if hidden_states.dim() == 2 and hidden_states.shape[0] in self._fc_rows:
            shard, norm = self._fc_shard, self.hidden_norm
            # The push GEMM reads this rank's columns where they are, out of contiguous rows at a 32-byte address.
            # Rows that are not are copied: the call is the group's collective, which no rank may leave.
            if not hidden_states.is_contiguous():
                hidden_states = hidden_states.contiguous()
            if hidden_states.data_ptr() % 32:
                hidden_states = hidden_states.clone()
            columns = hidden_states[:, self._fc_columns]
            if not self._fc_shard_reported:
                self._fc_shard_reported = True
                logger.info(
                    f"K3.1 DSpark drafter: fc projects this rank's {shard.shape[1]} of "
                    f"{hidden_states.shape[-1]} feature columns and the all-reduce applies hidden_norm, in two "
                    f"kernel launches (first at {columns.shape[0]} rows)"
                )
            return self._tp_fusion_ops.k31_dspark_push_rmsnorm(
                columns,
                shard,
                self.model.layers[0].mlp.down_proj.all_reduce,
                norm.weight,
                norm.eps,
            )
        projected = self._mxfp8_projection(self._fc_mxfp8, self._mxfp8_max_rows.fc, hidden_states)
        if projected is None:
            projected = self.fc(hidden_states)
        return self.hidden_norm(projected)

    def _fused_projection(self, linear, x: torch.Tensor, residual: torch.Tensor, norm, rows):
        """``norm(residual + all_reduce(x @ linear.weight^T))`` in two kernel launches (``tp_fusions``) at a row
        count the load compiled the projection's fused form for (``rows``): ``(normed, residual)``, the residual
        updated in place as the fused add and norm updates it. None at any other row count: the caller then runs
        the projection, its all-reduce and the fused add and norm one after the other. The row count is all that
        is asked, so every rank of the group takes the same branch; rows that are not contiguous are copied."""
        if x.shape[0] not in rows:
            return None
        return self._tp_fusion_ops.k31_dspark_push_add_rmsnorm(
            x.contiguous(),
            linear.weight,
            linear.all_reduce,
            residual.contiguous(),
            norm.weight,
            norm.variance_epsilon,
        )

    # -- shape / buffers ---------------------------------------------------

    def _mla_rope_kwargs(self) -> dict:
        """``build_mla_yarn_freqs_cis`` arguments of the drafter's RoPE table, sized from the worker's ceiling. A
        scaling factor of 1 makes that table plain RoPE: entry ``[p, i]`` is ``exp(i p theta^(-2i / head_dim))``.
        The name is the one the draft-pages carrier reads (``ops/spec/dflash2_draft_pages.dflash2_rope_rows``)."""
        positions = self._rope_positions
        if self._runtime_position_ceiling is not None:
            positions = int(self._runtime_position_ceiling)
        return dict(
            dim=self.head_dim,
            base=self._rope_theta,
            scaling_factor=1.0,
            original_max_position_embeddings=positions,
            max_position_embeddings=positions,
        )

    def _rope_table(self, device) -> torch.Tensor:
        """``[positions, head_dim // 2]`` complex64 RoPE table on ``device``. A context-only drafter never builds
        it: its stores rotate only their positions (``dflash2_rope_rows``)."""
        kwargs = self._mla_rope_kwargs()
        if self._rope_freqs is None or self._rope_freqs_cap != kwargs["max_position_embeddings"]:
            self._rope_freqs = build_mla_yarn_freqs_cis(device=device, **kwargs)
            self._rope_freqs_cap = kwargs["max_position_embeddings"]
        return self._rope_freqs

    def _build_fused_kv_buffers(self) -> None:
        """Stack every layer's ``[k_proj | v_proj]`` rows and K norm weights. The per-layer projections then read
        their rows of the stack, so the weights are held once (and once more in the one-launch norm and RoPE's
        stacks, where the drafter has them: ``_build_fused_qkv_weights``)."""
        if self._fused_kv_weight is not None:
            return
        attns = [layer.self_attn for layer in self.model.layers]
        self._fused_kv_weight = torch.cat(
            [torch.cat((a.k_proj.weight, a.v_proj.weight), 0) for a in attns], 0
        ).contiguous()
        kv_size = attns[0].k_proj.weight.shape[0]
        for i, a in enumerate(attns):
            a.k_proj.weight.data = self._fused_kv_weight[2 * i * kv_size : (2 * i + 1) * kv_size]
            a.v_proj.weight.data = self._fused_kv_weight[
                (2 * i + 1) * kv_size : (2 * i + 2) * kv_size
            ]
        self._k_norm_stacked = torch.stack([a.k_norm.weight.data for a in attns])
        self._k_norm_eps = attns[0].k_norm.variance_epsilon

    def precompute_context_kv(self, projected_hidden, positions, freqs=None):
        """Context rows of every layer: ``([N, L, 1, 2 * num_kv_heads * head_dim], None)``.

        ``projected_hidden`` is ``hidden_norm(fc(captures))``; no input norm. Each row is ``[K | V]`` of every KV
        head, K normalized per head and rotated to its position. ``freqs`` replaces the RoPE table that
        ``positions`` index (``dflash2_rope_rows``). Where the ``[K | V]`` stack has an MXFP8 copy
        (``mxfp8_max_rows``), a slab of up to its row bound is projected on it.
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        layers, heads, head_dim = self._num_attn_layers, self.num_kv_heads, self.head_dim
        weight = self._fused_kv_weight
        table = freqs if freqs is not None else self._rope_table(projected_hidden.device)
        positions = positions.reshape(-1).long()
        norm_weight = self._k_norm_stacked.view(1, layers, 1, head_dim)
        rows = torch.empty(
            (n, layers, 1, 2 * heads * head_dim), dtype=weight.dtype, device=weight.device
        )
        for start in range(0, n, _CONTEXT_SLAB):
            stop = min(n, start + _CONTEXT_SLAB)
            slab = projected_hidden[start:stop].to(weight.dtype)
            kv = self._mxfp8_projection(
                self._context_kv_mxfp8, self._mxfp8_max_rows.context_kv, slab
            )
            if kv is None:
                kv = F.linear(slab, weight)
            kv = kv.view(stop - start, layers, 2, heads, head_dim)
            rotation = table.index_select(0, positions[start:stop])[:, None, None]
            keys = rms_norm_rope(kv[:, :, 0], norm_weight, self._k_norm_eps, rotation)
            rows[start:stop, :, 0, : heads * head_dim] = keys.reshape(stop - start, layers, -1)
            rows[start:stop, :, 0, heads * head_dim :] = kv[:, :, 1].reshape(
                stop - start, layers, -1
            )
        return rows, None

    def dflash_forward(
        self,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        """Block decode of ``[B, block, hidden]`` noise embeddings; returns ``[B * block, hidden]``.

        ``ctx_kv_cache`` is the paged row pool (``[pages, 1, 1, page_size, 2 * num_kv_heads * head_dim]`` per
        layer), ``ctx_page_table`` its page table, whose rows ``ctx_cache_batch_idx`` names. The block's rows are
        stored at ``ctx_len + j`` (the slots the next step's accepted rows overwrite) before each layer's decode.
        With a context ring (``_ctx_ring_rows``) position ``p`` is table row ``p mod _ctx_ring_rows``. Under Helix
        (``_helix_mapping``) the pool holds this rank's CP-owned pages of the history and the block's rows stay in
        a transient buffer: each rank attends over what it owns and the CP partials are combined.
        """
        del block_placement
        if ctx_kv_cache is None or ctx_page_table is None:
            raise NotImplementedError("The K3.1 DSpark drafter reads a paged context pool only.")
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        batch, block_size, hidden = noise_embedding.shape
        num_tokens = batch * block_size
        device = noise_embedding.device
        head_dim = self.head_dim
        num_kv_heads = self.num_kv_heads

        ctx_len = num_ctx_per_req[:batch].long()
        page_size = ctx_kv_cache[0].shape[-2]
        helix = self._helix_mapping
        exchange = self._helix_exchange_mapping
        one_launch_plan = helix is not None and self._helix_plan_kernel
        if one_launch_plan and not self._helix_plan_kernel_reported:
            one_launch_plan = self._report_helix_plan_kernel(
                ctx_page_table, ctx_cache_batch_idx, ctx_len, block_size, page_size
            )
        if not one_launch_plan:
            page_tables = ctx_page_table.index_select(0, ctx_cache_batch_idx.long()).long()
        if helix is None:
            block_pos = ctx_len.view(-1, 1) + torch.arange(block_size, device=device)
            block_pos = dflash2_ring_positions(block_pos, self._ctx_ring_rows)
            store_pages = page_tables.gather(1, block_pos // page_size).view(-1)
            store_offsets = (block_pos % page_size).view(-1)
            rows, visible = dspark_window_rows(
                ctx_len, page_tables, block_size, page_size, self._window, self._ctx_ring_rows
            )
        elif one_launch_plan:
            # The kernel reads the page table by the requests' rows: no gather of them first.
            helix_plan = helix_gqa_window_plan(
                ctx_page_table,
                ctx_len,
                block_size,
                self._window,
                page_size,
                helix.cp_size,
                helix.cp_rank,
                one_launch=True,
                rows=ctx_cache_batch_idx,
            )
        else:
            helix_plan = helix_gqa_window_plan(
                page_tables,
                ctx_len,
                block_size,
                self._window,
                page_size,
                helix.cp_size,
                helix.cp_rank,
            )
        rotation = self._rope_table(device).index_select(0, query_positions.reshape(-1).long())
        fused_norm_rope = helix is not None and self._helix_fused_norm_rope
        if fused_norm_rope and not self._helix_fused_norm_rope_reported:
            fused_norm_rope = self._report_helix_fused_norm_rope(noise_embedding)
        if fused_norm_rope:
            if self._fused_qkv_weight is None:
                self._build_fused_qkv_weights()
            # Each token's [cos | sin] and the block rows' slots, which the one-launch norm and RoPE reads.
            cos_sin = torch.cat((rotation.real, rotation.imag), dim=-1)
            row_index, row_zero = self._block_row_slots(num_tokens, device)
        rotation = rotation[:, None]

        hidden_states = noise_embedding.reshape(num_tokens, hidden)
        residual = None
        # ``h`` is the layer's normalized input once a fused MLP down projection of the layer before has applied
        # this layer's input norm (``tp_fusions``); None while ``hidden_states`` still waits for the add and norm.
        h = None
        layers = self.model.layers
        fused_launches = 0
        # The opt-in MXFP8 copies of the stacked [q | k | v] and MLP down projections (``mxfp8_max_rows``), one per
        # layer, and the projections of this decode that ran on one; the MLP gate / up projections that ran with
        # their SiLU-and-multiply in one kernel launch (``fused_gate_up_silu``).
        mxfp8_rows = self._mxfp8_max_rows
        qkv_copies = self._qkv_mxfp8 or (None,) * len(layers)
        down_copies = self._down_mxfp8 or (None,) * len(layers)
        mxfp8_launches = gate_up_launches = 0
        for layer_idx, layer in enumerate(layers):
            attn = layer.self_attn
            norm = layer.input_layernorm
            if residual is None:
                # A copy: the fused add + norm below updates the residual in place.
                residual = hidden_states.clone()
                h = flashinfer_rmsnorm(hidden_states, norm.weight, norm.variance_epsilon)
            elif h is None:
                h, residual = flashinfer_fused_add_rmsnorm(
                    hidden_states, residual, norm.weight, norm.variance_epsilon
                )

            if fused_norm_rope:
                qkv = self._mxfp8_projection(qkv_copies[layer_idx], mxfp8_rows.qkv, h)
                mxfp8_launches += qkv is not None
                if qkv is None:
                    qkv = bf16_linear(
                        h, self._fused_qkv_weight[layer_idx], attn.q_proj.use_custom_cublas_mm
                    )
                query, block_rows = fused_block_norm_rope(
                    qkv,
                    attn.q_norm.weight,
                    attn.q_norm.variance_epsilon,
                    attn.k_norm.weight,
                    attn.k_norm.variance_epsilon,
                    cos_sin,
                    row_index,
                    row_zero,
                    attn.num_heads_tp,
                    num_kv_heads,
                    head_dim,
                )
            else:
                query = rms_norm_rope(
                    attn.q_proj(h).view(num_tokens, attn.num_heads_tp, head_dim),
                    attn.q_norm.weight,
                    attn.q_norm.variance_epsilon,
                    rotation,
                )
                keys = rms_norm_rope(
                    attn.k_proj(h).view(num_tokens, num_kv_heads, head_dim),
                    attn.k_norm.weight,
                    attn.k_norm.variance_epsilon,
                    rotation,
                )
                block_rows = torch.cat((keys.reshape(num_tokens, -1), attn.v_proj(h)), dim=-1)
            pool = ctx_kv_cache[layer_idx][
                :, 0, 0
            ]  # [pages, page_size, 2 * num_kv_heads * head_dim]
            if helix is None:
                pool[store_pages, store_offsets] = block_rows.to(pool.dtype)
                attn_out = gqa_window_attention(
                    query.view(batch, block_size, attn.num_heads_tp, head_dim),
                    pool.reshape(-1, pool.shape[-1]),
                    rows,
                    visible,
                    num_kv_heads,
                    head_dim,
                    attn.kv_head_start,
                    attn.num_kv_heads_tp,
                )
                attn_out = attn_out.reshape(num_tokens, attn.num_heads_tp * head_dim)
            elif exchange is None:
                # Only the proposed block is replicated; committed history remains in CP-owned pages.
                attn_out = helix_gqa_window_attention(
                    query,
                    pool,
                    helix_plan,
                    block_rows,
                    num_kv_heads,
                    head_dim,
                    helix,
                    attn.kv_head_start,
                    attn.num_kv_heads_tp,
                )
                # o_proj is row-parallel over the TP x CP group: this rank's heads of its TP rank's.
                heads = attn.num_heads_tp_cp
                attn_out = attn_out[:, helix.cp_rank * heads : (helix.cp_rank + 1) * heads]
                attn_out = attn_out.reshape(num_tokens, -1)
            else:
                # The same decode with the ranks' partials exchanged by head shard: this rank's heads come back.
                if self._helix_one_launch and not self._helix_one_launch_reported:
                    self._report_helix_one_launch(query, pool, helix_plan, block_rows)
                attn_out = helix_gqa_window_shard_attention(
                    query,
                    pool,
                    helix_plan,
                    block_rows,
                    num_kv_heads,
                    head_dim,
                    exchange,
                    self._helix_one_launch,
                )
                attn_out = attn_out.reshape(num_tokens, -1)

            # o_proj with the post-attention norm, then the MLP down projection with the norm that reads its sum:
            # the next layer's input norm, or the final norm.
            norm = layer.post_attention_layernorm
            fused = self._fused_projection(attn.o_proj, attn_out, residual, norm, self._o_proj_rows)
            fused_launches += fused is not None
            if fused is None:
                fused = flashinfer_fused_add_rmsnorm(
                    attn.o_proj(attn_out), residual, norm.weight, norm.variance_epsilon
                )
            h2, residual = fused
            gated = self._gate_up_silu(layer_idx, h2)
            gate_up_launches += gated is not None
            if gated is None:
                gated = silu_and_mul(layer.mlp.gate_up_proj(h2))
            last = layer_idx + 1 == len(layers)
            norm = self.model.norm if last else layers[layer_idx + 1].input_layernorm
            fused = self._fused_projection(
                layer.mlp.down_proj, gated, residual, norm, self._down_rows
            )
            fused_launches += fused is not None
            if fused is None:
                down_proj = layer.mlp.down_proj
                partial = self._mxfp8_projection(down_copies[layer_idx], mxfp8_rows.down, gated)
                mxfp8_launches += partial is not None
                if partial is None:
                    hidden_states = down_proj(gated)
                elif down_proj.all_reduce is None:
                    hidden_states = partial
                else:
                    # This rank's partial on the copy, then the all-reduce the projection runs after its own.
                    hidden_states = allreduce_module(
                        partial, down_proj.all_reduce, FUSION_NONE, None, None
                    )
                h = None
            else:
                h, residual = fused

        if mxfp8_launches and not self._mxfp8_reported:
            self._mxfp8_reported = True
            logger.info(
                f"DSpark block decode: {mxfp8_launches} of {2 * len(layers)} [q | k | v] and MLP down projections "
                f"run on MXFP8 copies (first at {num_tokens} rows)"
            )
        if gate_up_launches and not self._gate_up_silu_reported:
            self._gate_up_silu_reported = True
            logger.info(
                f"DSpark block decode: {gate_up_launches} of {len(layers)} MLP gate / up projections run with "
                f"their SiLU-and-multiply in one kernel launch (first at {num_tokens} rows)"
            )
        if fused_launches and not self._tp_fusions_reported:
            self._tp_fusions_reported = True
            logger.info(
                f"DSpark block decode: {fused_launches} of {2 * len(layers)} row-parallel projections run with "
                f"their all-reduce and the norm after it in two kernel launches (first at {num_tokens} rows)"
            )
        if h is None:
            norm = self.model.norm
            h, _ = flashinfer_fused_add_rmsnorm(
                hidden_states, residual, norm.weight, norm.variance_epsilon
            )
        return h


__all__ = [
    "DSparkAttention",
    "DSparkBackbone",
    "DSparkDecoderLayer",
    "DSparkMLP",
    "DSparkMxfp8Rows",
    "K31DSparkDraftModel",
    "dspark_gate_up_silu_kernel_enabled",
    "dspark_head_config",
    "dspark_norm_rope_kernel_enabled",
    "dspark_tp_fusions_enabled",
    "fused_block_norm_rope",
    "rms_norm_rope",
    "split_fused_qkv",
]

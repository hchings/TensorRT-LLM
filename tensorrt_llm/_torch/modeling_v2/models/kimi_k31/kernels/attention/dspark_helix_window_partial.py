# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Helix CP rank's partial of the GQA DSpark drafter's block decode in one launch (Triton).

The decode of ``ops/attention/dspark_window.helix_gqa_window_partial``: a request's ``block`` queries attend the
past rows this rank owns (a run of ``[K | V]`` rows in its pages of the pool, named by the step's plan) and the
block's own rows, under the plan's visibility mask, and the rank returns its attention output and the base-2
log-sum-exp of its scores, which the Helix combine merges over the ranks.

One program per ``(request, group of query heads of one KV head)``: it packs ``heads_per_program * block`` query
rows into the rows of the MMA, walks the past rows in tiles of ``tile`` keys with an online softmax, then the
block's rows. Scores are BF16 products accumulated in FP32 (exact products: both sides are BF16). The
probabilities stay FP32 and meet the values in a three-pass TF32 product, which carries the FP32 mantissa. The
output is rounded to BF16 once. PyTorch's FP32 matmul is a single TF32 pass by default on this hardware, so of
the two the PyTorch partial is the less exact.

The kernel is compiled for a drafter's shape (heads, head width, block) and tactic, and Triton also compiles by
the class of each integer argument (1, a multiple of 16), which follows the plan's row count. Neither changes
with the batch: one compile serves every step of a deployment (:func:`prewarm_dspark_helix_window_partial`).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_LOG2E = 1.4426950408889634

#: Query rows (heads of one KV head x block) and block rows of one program's MMA.
DSPARK_HELIX_WINDOW_ROWS = 16
#: Past keys per tile.
DSPARK_HELIX_WINDOW_TILE = 256

Plan = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def dspark_helix_window_kernel_enabled() -> bool:
    """Whether a target that asks for the one-launch partial gets it (``TRTLLM_K31_DSPARK_HELIX_WINDOW_KERNEL=0``
    keeps the PyTorch partial)."""
    return os.environ.get("TRTLLM_K31_DSPARK_HELIX_WINDOW_KERNEL", "1") != "0"


def dspark_helix_window_heads_per_program(num_heads: int, num_kv_heads: int, block: int) -> int:
    """The most query heads of one KV head whose block queries fit :data:`DSPARK_HELIX_WINDOW_ROWS` rows."""
    group = num_heads // num_kv_heads
    return max(
        heads
        for heads in range(1, group + 1)
        if group % heads == 0 and (heads == 1 or heads * block <= DSPARK_HELIX_WINDOW_ROWS)
    )


def dspark_helix_window_partial_runs(
    query: torch.Tensor,
    pool: torch.Tensor,
    plan: Plan,
    block_rows: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Whether :func:`dspark_helix_window_partial` takes these inputs: contiguous BF16 queries and rows on a
    GPU, a head width the MMA tiles (a power of two from 16) and a block of at most
    :data:`DSPARK_HELIX_WINDOW_ROWS` queries."""
    pages, offsets, stored, visible = plan
    return bool(
        _TRITON_AVAILABLE
        and query.is_cuda
        and query.dtype == pool.dtype == block_rows.dtype == torch.bfloat16
        and head_dim >= 16
        and head_dim & (head_dim - 1) == 0
        and query.dim() == 3
        and query.shape[1] % num_kv_heads == 0
        and 1 <= visible.shape[1] <= DSPARK_HELIX_WINDOW_ROWS
        and pool.dim() == 3
        and pool.stride(2) == 1
        and query.is_contiguous()
        and block_rows.is_contiguous()
        and pages.dtype == offsets.dtype == torch.int64
        and stored.dtype == visible.dtype == torch.bool
        and pages.is_contiguous()
        and offsets.is_contiguous()
        and stored.is_contiguous()
        and visible.is_contiguous()
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _attend_tile(query, key, value, seen, m_i, l_i, acc, qk_scale_log2):
        """One online-softmax step of the query rows over a tile of keys: the running maximum (base-2 units),
        sum of probabilities and unnormalized output."""
        score = tl.dot(query, tl.trans(key), out_dtype=tl.float32)
        score = tl.where(seen, score * qk_scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(score, axis=1))
        # A row with no key so far keeps a finite reference, so its exponentials are zeros, not NaNs.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_ref)
        prob = tl.exp2(score - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(prob, axis=1)
        acc = acc * alpha[:, None] + tl.dot(prob, value.to(tl.float32), input_precision="tf32x3")
        return m_new, l_i, acc

    @triton.jit
    def _dspark_helix_window_partial_kernel(
        q_ptr,
        q_stride,
        pool_ptr,
        pool_page_stride,
        pool_slot_stride,
        pages_ptr,
        offsets_ptr,
        stored_ptr,
        plan_stride,
        visible_ptr,
        visible_req_stride,
        visible_query_stride,
        block_ptr,
        block_stride,
        out_ptr,
        out_stride,
        lse_ptr,
        lse_stride,
        past,
        num_tiles,
        qk_scale_log2,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        D: tl.constexpr,
        N: tl.constexpr,
        HPC: tl.constexpr,
        M: tl.constexpr,
        TILE: tl.constexpr,
    ):
        head_group = tl.program_id(0)
        req = tl.program_id(1)
        G: tl.constexpr = HQ // HKV
        head0 = head_group * HPC
        kv_head = head0 // G
        key_col = kv_head * D
        value_col = (HKV + kv_head) * D

        offs_d = tl.arange(0, D)
        offs_m = tl.arange(0, M)
        row_head = head0 + offs_m // N
        row_query = offs_m % N
        row_ok = offs_m < HPC * N
        token = (req * N + row_query).to(tl.int64)

        q_row = token * q_stride + row_head * D
        query = tl.load(q_ptr + q_row[:, None] + offs_d[None, :], mask=row_ok[:, None], other=0.0)
        plan_row = req.to(tl.int64) * plan_stride
        visible_row = req.to(tl.int64) * visible_req_stride + row_query * visible_query_stride

        m_i = tl.full([M], float("-inf"), tl.float32)
        l_i = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)

        # The past rows this rank owns: a slot past its run is neither loaded nor seen.
        for tile in range(num_tiles):
            offs_n = tile * TILE + tl.arange(0, TILE)
            held = offs_n < past
            held = held & (tl.load(stored_ptr + plan_row + offs_n, mask=held, other=0) != 0)
            page = tl.load(pages_ptr + plan_row + offs_n, mask=held, other=0)
            slot = tl.load(offsets_ptr + plan_row + offs_n, mask=held, other=0)
            row = page * pool_page_stride + slot * pool_slot_stride
            key = tl.load(
                pool_ptr + row[:, None] + key_col + offs_d[None, :], mask=held[:, None], other=0.0
            )
            value = tl.load(
                pool_ptr + row[:, None] + value_col + offs_d[None, :],
                mask=held[:, None],
                other=0.0,
            )
            seen = tl.load(
                visible_ptr + visible_row[:, None] + offs_n[None, :],
                mask=row_ok[:, None] & held[None, :],
                other=0,
            )
            m_i, l_i, acc = _attend_tile(query, key, value, seen != 0, m_i, l_i, acc, qk_scale_log2)

        # The block's own rows.
        offs_j = tl.arange(0, M)
        in_block = offs_j < N
        block_row = (req * N + offs_j).to(tl.int64) * block_stride
        key = tl.load(
            block_ptr + block_row[:, None] + key_col + offs_d[None, :],
            mask=in_block[:, None],
            other=0.0,
        )
        value = tl.load(
            block_ptr + block_row[:, None] + value_col + offs_d[None, :],
            mask=in_block[:, None],
            other=0.0,
        )
        seen = tl.load(
            visible_ptr + visible_row[:, None] + past + offs_j[None, :],
            mask=row_ok[:, None] & in_block[None, :],
            other=0,
        )
        m_i, l_i, acc = _attend_tile(query, key, value, seen != 0, m_i, l_i, acc, qk_scale_log2)

        # A query with no visible row on this rank: a zero partial and an LSE of -inf, the combine's no-op.
        any_key = l_i > 0.0
        out = tl.where(any_key[:, None], acc / l_i[:, None], 0.0)
        lse = tl.where(any_key, m_i + tl.log2(l_i), float("-inf"))
        out_row = token * out_stride + row_head * D
        tl.store(
            out_ptr + out_row[:, None] + offs_d[None, :], out.to(tl.bfloat16), mask=row_ok[:, None]
        )
        tl.store(lse_ptr + token * lse_stride + row_head, lse, mask=row_ok)


def dspark_helix_window_partial(
    query: torch.Tensor,
    pool: torch.Tensor,
    plan: Plan,
    block_rows: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    *,
    heads_per_program: Optional[int] = None,
    tile: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One Helix CP rank's partial of the block decode over the rows it owns, in one kernel launch.

    Args:
        query: ``[B * block, H, head_dim]`` BF16 normalized, rotated queries of every query head.
        pool: ``[pages, page_size, 2 * num_kv_heads * head_dim]`` BF16, this rank's pages of rows ``[K | V]``.
        plan: the step's rows on this rank (``ops/attention/dspark_window.helix_gqa_window_plan``).
        block_rows: ``[B * block, 2 * num_kv_heads * head_dim]`` BF16, the block's rows.
        num_kv_heads, head_dim: the layout of a row.
        heads_per_program: query heads of one KV head a program packs
            (:func:`dspark_helix_window_heads_per_program` by default); their block queries fit
            :data:`DSPARK_HELIX_WINDOW_ROWS` rows.
        tile: past keys per tile, a power of two from 16 (:data:`DSPARK_HELIX_WINDOW_TILE` by default).

    Returns:
        ``(partial, lse)``: ``[B * block, H, head_dim]`` BF16 (zeros for a query with no visible row here) and
        ``[B * block, H]`` float32 base-2 log-sum-exp of its scores (``-inf`` there).
    """
    if not dspark_helix_window_partial_runs(query, pool, plan, block_rows, num_kv_heads, head_dim):
        raise ValueError(
            "The one-launch DSpark Helix window partial reads contiguous BF16 queries and rows on a GPU."
        )
    pages, offsets, stored, visible = plan
    batch, block = visible.shape[:2]
    rows, num_heads = query.shape[:2]
    past = pages.shape[1]
    row_width = 2 * num_kv_heads * head_dim
    if (
        rows != batch * block
        or pool.shape[2] != row_width
        or block_rows.shape != (rows, row_width)
        or visible.shape[2] != past + block
        or stored.shape != pages.shape
        or offsets.shape != pages.shape
        or pages.shape[0] != batch
    ):
        raise ValueError(
            f"The DSpark Helix window partial got {tuple(query.shape)} queries, {tuple(pool.shape)} rows, "
            f"{tuple(block_rows.shape)} block rows and a plan of {tuple(pages.shape)} past rows and "
            f"{tuple(visible.shape)} visible flags."
        )
    if heads_per_program is None:
        heads_per_program = dspark_helix_window_heads_per_program(num_heads, num_kv_heads, block)
    if (num_heads // num_kv_heads) % heads_per_program or (
        heads_per_program * block > DSPARK_HELIX_WINDOW_ROWS
    ):
        raise ValueError(
            f"{heads_per_program} heads of a group of {num_heads // num_kv_heads} do not pack a block of "
            f"{block} into {DSPARK_HELIX_WINDOW_ROWS} rows"
        )
    tile = DSPARK_HELIX_WINDOW_TILE if tile is None else int(tile)
    if tile < 16 or tile & (tile - 1):
        raise ValueError(f"a tile holds a power of two of keys from 16, got {tile}")

    partial = query.new_empty((rows, num_heads, head_dim))
    lse = torch.empty((rows, num_heads), dtype=torch.float32, device=query.device)
    if rows == 0:
        return partial, lse
    _dspark_helix_window_partial_kernel[(num_heads // heads_per_program, batch)](
        query,
        query.stride(0),
        pool,
        pool.stride(0),
        pool.stride(1),
        pages,
        offsets,
        stored.view(torch.uint8),
        pages.stride(0),
        visible.view(torch.uint8),
        visible.stride(0),
        visible.stride(1),
        block_rows,
        block_rows.stride(0),
        partial,
        partial.stride(0),
        lse,
        lse.stride(0),
        past,
        -(-past // tile),
        head_dim**-0.5 * _LOG2E,
        HQ=num_heads,
        HKV=num_kv_heads,
        D=head_dim,
        N=block,
        HPC=heads_per_program,
        M=DSPARK_HELIX_WINDOW_ROWS,
        TILE=tile,
        num_warps=4,
    )
    return partial, lse


def prewarm_dspark_helix_window_partial(
    device: torch.device,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block: int,
    past: int,
) -> bool:
    """Compile the kernel of a deployment ahead of its first decode step: one launch over one request whose
    plan has the deployment's ``past`` rows (``helix_gqa_window_plan``'s bound), so the launch has a step's
    strides and row counts, which Triton compiles by.

    Returns whether the kernel runs for that shape (BF16 rows on ``device``)."""
    row_width = 2 * num_kv_heads * head_dim
    query = torch.zeros((block, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    pool = torch.zeros((1, 1, row_width), dtype=torch.bfloat16, device=device)
    block_rows = torch.zeros((block, row_width), dtype=torch.bfloat16, device=device)
    first_row = torch.zeros((1, past), dtype=torch.int64, device=device)
    plan = (
        first_row,
        first_row.clone(),
        torch.ones((1, past), dtype=torch.bool, device=device),
        torch.ones((1, block, past + block), dtype=torch.bool, device=device),
    )
    if not dspark_helix_window_partial_runs(query, pool, plan, block_rows, num_kv_heads, head_dim):
        return False
    dspark_helix_window_partial(query, pool, plan, block_rows, num_kv_heads, head_dim)
    return True


__all__ = [
    "DSPARK_HELIX_WINDOW_ROWS",
    "DSPARK_HELIX_WINDOW_TILE",
    "dspark_helix_window_heads_per_program",
    "dspark_helix_window_kernel_enabled",
    "dspark_helix_window_partial",
    "dspark_helix_window_partial_runs",
    "prewarm_dspark_helix_window_partial",
]

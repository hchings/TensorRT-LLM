# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows one Helix CP rank reads for a step's GQA DSpark block decode, in one launch (Triton).

The plan of ``ops/attention/dspark_window.helix_gqa_window_plan``: for each request, the pool page and in-page
offset of every past window row this rank owns, which of the plan's slots hold such a row, and which rows (past
and the block's own) each of the block's queries attends on this rank. Integer arithmetic on the request's
committed context length and one gather from its page table row; the PyTorch function is a chain of small kernels
over ``[B]`` to ``[B, block, past + block]`` tensors, once per step.

One program per request writes the request's row of each output. The kernel reads the page table by the
request's table row, so the caller does not gather the requests' rows first. The outputs are the PyTorch
function's, bit for bit: int64 pages and offsets, bool flags.

Triton compiles by the constants of a deployment (window, page size, CP size, block) and by the dtypes of the
table, the row indices and the lengths; none changes with the batch
(:func:`prewarm_dspark_helix_window_plan`).
"""

from __future__ import annotations

import os
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

#: The most past rows of a plan and queries of a block one program's tile holds.
DSPARK_HELIX_PLAN_MAX_PAST = 4096
DSPARK_HELIX_PLAN_MAX_BLOCK = 32

Plan = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

_INDEX_DTYPES = (torch.int32, torch.int64)


def dspark_helix_plan_kernel_enabled() -> bool:
    """Whether a target that asks for the one-launch window plan gets it (``TRTLLM_K31_DSPARK_HELIX_PLAN_KERNEL=0``
    keeps the PyTorch plan)."""
    return os.environ.get("TRTLLM_K31_DSPARK_HELIX_PLAN_KERNEL", "1") != "0"


def helix_window_past_rows(window: int, page_size: int, cp_size: int) -> int:
    """``ops/attention/dspark_window.helix_gqa_window_past_rows``: the plan's past rows per request."""
    return -(-(window - 1) // (page_size * cp_size)) * page_size


def dspark_helix_window_plan_runs(
    tables: torch.Tensor,
    rows: torch.Tensor,
    lengths: torch.Tensor,
    block: int,
    window: int,
    page_size: int,
    cp_size: int,
) -> bool:
    """Whether :func:`dspark_helix_window_plan` takes these inputs: an integer page table, table rows and lengths
    on a GPU, a row and a length per request, and a plan one program's tile holds (1 to
    :data:`DSPARK_HELIX_PLAN_MAX_PAST` past rows, a block of 1 to :data:`DSPARK_HELIX_PLAN_MAX_BLOCK`)."""
    return bool(
        _TRITON_AVAILABLE
        and tables.is_cuda
        and rows.is_cuda
        and lengths.is_cuda
        and tables.dim() == 2
        and tables.shape[1] >= 1
        and tables.stride(1) == 1
        and tables.dtype in _INDEX_DTYPES
        and rows.dtype in _INDEX_DTYPES
        and lengths.dtype in _INDEX_DTYPES
        and rows.dim() == lengths.dim() == 1
        and rows.shape[0] >= lengths.shape[0]
        and rows.is_contiguous()
        and lengths.is_contiguous()
        and page_size >= 1
        and cp_size >= 1
        and 1 <= block <= DSPARK_HELIX_PLAN_MAX_BLOCK
        and 1 <= helix_window_past_rows(window, page_size, cp_size) <= DSPARK_HELIX_PLAN_MAX_PAST
    )


if _TRITON_AVAILABLE:
    # The table's shape and this rank follow the deployment, not the step; without these a table of one page, a
    # stride of a multiple of 16 or rank 1 would each compile a variant of their own. The inputs are views of
    # the worker's buffers, at any alignment.
    @triton.jit(
        do_not_specialize=["table_stride", "max_pages", "cp_rank"],
        do_not_specialize_on_alignment=["table_ptr", "rows_ptr", "lengths_ptr"],
    )
    def _dspark_helix_window_plan_kernel(
        table_ptr,
        table_stride,
        max_pages,
        rows_ptr,
        lengths_ptr,
        pages_ptr,
        offsets_ptr,
        stored_ptr,
        visible_ptr,
        cp_rank,
        WINDOW: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        CP_SIZE: tl.constexpr,
        BLOCK: tl.constexpr,
        PAST: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """One request's row of the plan (``helix_gqa_window_plan``, statement for statement)."""
        request = tl.program_id(0).to(tl.int64)
        length = tl.load(lengths_ptr + request).to(tl.int64)
        table_row = tl.load(rows_ptr + request).to(tl.int64)
        span = PAGE_SIZE * CP_SIZE
        own = cp_rank * PAGE_SIZE

        # HelixDraftShard.local_lengths of the window's lower edge and of the length: the run of this rank's
        # local slots that holds the past rows it owns.
        low = tl.maximum(length - (WINDOW - 1), 0)
        first = (low // span) * PAGE_SIZE + tl.minimum(tl.maximum(low % span - own, 0), PAGE_SIZE)
        last = (length // span) * PAGE_SIZE + tl.minimum(
            tl.maximum(length % span - own, 0), PAGE_SIZE
        )
        count = last - first

        index = tl.arange(0, BLOCK_R)
        in_past = index < PAST
        stored = index < count
        slot = tl.where(stored, first + index, 0)
        local_page = slot // PAGE_SIZE
        offset = slot % PAGE_SIZE
        # A stored slot is below the request's allocation; the clamp only keeps a load of a row this plan
        # should not have been asked for inside the table.
        page = tl.load(
            table_ptr + table_row * table_stride + tl.minimum(local_page, max_pages - 1),
            mask=in_past,
            other=0,
        ).to(tl.int64)
        out = request * PAST + index
        tl.store(pages_ptr + out, page, mask=in_past)
        tl.store(offsets_ptr + out, offset, mask=in_past)
        tl.store(stored_ptr + out, stored.to(tl.uint8), mask=in_past)

        # Local page l of this rank is global page l * CP_SIZE + cp_rank.
        past = (local_page * CP_SIZE + cp_rank) * PAGE_SIZE + offset
        query = tl.arange(0, BLOCK_Q)
        in_block = query < BLOCK
        future = length + query
        lower = future - WINDOW
        visible_row = request * (BLOCK * (PAST + BLOCK)) + query * (PAST + BLOCK)
        # Every past row is below the block, so only the window's lower edge cuts it.
        visible_past = stored[None, :] & (past[None, :] > lower[:, None])
        tl.store(
            visible_ptr + visible_row[:, None] + index[None, :],
            visible_past.to(tl.uint8),
            mask=in_block[:, None] & in_past[None, :],
        )
        # The block's rows are on every rank; each is counted by the rank that owns its position.
        owned = (future // PAGE_SIZE) % CP_SIZE == cp_rank
        visible_block = (
            owned[None, :]
            & (future[None, :] <= future[:, None])
            & (future[None, :] > lower[:, None])
        )
        tl.store(
            visible_ptr + visible_row[:, None] + PAST + query[None, :],
            visible_block.to(tl.uint8),
            mask=in_block[:, None] & in_block[None, :],
        )


def dspark_helix_window_plan(
    tables: torch.Tensor,
    rows: torch.Tensor,
    lengths: torch.Tensor,
    block: int,
    window: int,
    page_size: int,
    cp_size: int,
    cp_rank: int,
) -> Plan:
    """The rows one Helix CP rank reads for a step's block decode, in one kernel launch.

    Args:
        tables: ``[table rows, max_pages]`` int32 or int64, this rank's pages of every table row, by rank-local
            position page.
        rows: ``[>= B]`` int32 or int64, the table row of each request.
        lengths: ``[B]`` int32 or int64 committed context lengths (the block starts there), not negative.
        block, window, page_size, cp_size, cp_rank: as ``helix_gqa_window_plan``.

    Returns:
        ``(pages, offsets, stored, visible)`` of
        ``helix_gqa_window_plan(tables.index_select(0, rows[:B]), lengths, ...)``, bit for bit: int64
        ``[B, R]``, int64 ``[B, R]``, bool ``[B, R]`` and bool ``[B, block, R + block]``.
    """
    if not dspark_helix_window_plan_runs(tables, rows, lengths, block, window, page_size, cp_size):
        raise ValueError(
            "The one-launch DSpark Helix window plan reads an integer page table, table rows and lengths on a "
            f"GPU; got {tuple(tables.shape)} {tables.dtype} tables, {tuple(rows.shape)} {rows.dtype} rows and "
            f"{tuple(lengths.shape)} {lengths.dtype} lengths for a block of {block} and a window of {window}."
        )
    batch = lengths.shape[0]
    past = helix_window_past_rows(window, page_size, cp_size)
    device = lengths.device
    pages = torch.empty((batch, past), dtype=torch.int64, device=device)
    offsets = torch.empty((batch, past), dtype=torch.int64, device=device)
    stored = torch.empty((batch, past), dtype=torch.uint8, device=device)
    visible = torch.empty((batch, block, past + block), dtype=torch.uint8, device=device)
    if batch:
        _dspark_helix_window_plan_kernel[(batch,)](
            tables,
            tables.stride(0),
            tables.shape[1],
            rows,
            lengths,
            pages,
            offsets,
            stored,
            visible,
            cp_rank,
            WINDOW=window,
            PAGE_SIZE=page_size,
            CP_SIZE=cp_size,
            BLOCK=block,
            PAST=past,
            BLOCK_Q=triton.next_power_of_2(block),
            BLOCK_R=triton.next_power_of_2(past),
            num_warps=4,
        )
    # The kernel wrote 0 and 1 only.
    return pages, offsets, stored.view(torch.bool), visible.view(torch.bool)


def prewarm_dspark_helix_window_plan(
    device: torch.device,
    block: int,
    window: int,
    page_size: int,
    cp_size: int,
    cp_rank: int,
    table_dtype: torch.dtype = torch.int64,
    rows_dtype: torch.dtype = torch.int64,
    lengths_dtype: torch.dtype = torch.int64,
) -> bool:
    """Compile the kernel of a deployment ahead of its first decode step: one launch over one request, with the
    dtypes of a step's table, rows and lengths, which Triton compiles by.

    Returns whether the kernel runs for that deployment on ``device``."""
    tables = torch.zeros((1, 1), dtype=table_dtype, device=device)
    rows = torch.zeros((1,), dtype=rows_dtype, device=device)
    lengths = torch.zeros((1,), dtype=lengths_dtype, device=device)
    if not dspark_helix_window_plan_runs(tables, rows, lengths, block, window, page_size, cp_size):
        return False
    dspark_helix_window_plan(tables, rows, lengths, block, window, page_size, cp_size, cp_rank)
    return True


__all__ = [
    "DSPARK_HELIX_PLAN_MAX_BLOCK",
    "DSPARK_HELIX_PLAN_MAX_PAST",
    "dspark_helix_plan_kernel_enabled",
    "dspark_helix_window_plan",
    "dspark_helix_window_plan_runs",
    "helix_window_past_rows",
    "prewarm_dspark_helix_window_plan",
]

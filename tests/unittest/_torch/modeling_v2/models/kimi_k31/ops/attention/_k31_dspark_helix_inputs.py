# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs of the GQA DSpark drafter's Helix block decode tests: one block decode's dense keys, values and queries,
and every CP rank's pool and plan of it, all in one process."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    helix_gqa_window_plan,
)


def helix_block_decode(cell: dict, seed: int, device: str):
    """One block decode's dense inputs and every CP rank's pool and plan.

    Global page ``g`` of a request lives on CP rank ``g % cp`` as local page ``g // cp``; a rank's pool is NaN
    wherever it holds no committed row, so a padding slot that reached the result would show. Keys, values and
    queries are BF16, so the dense reference reads what the pools hold.

    Args:
        cell: ``cp``, ``kv_heads``, ``group`` (query heads per KV head), ``head_dim``, ``page``, ``window``,
            ``block`` and ``ctx`` (the requests' committed context lengths).
        seed: the generator's seed.
        device: where the ranks' pools, plans, queries and block rows go.

    Returns:
        ``(ctx_len, keys, values, query)`` on the CPU, then ``(flat_query, block_rows, ranks)`` on ``device``:
        ``[B * block, H, head_dim]`` queries, ``[B * block, row]`` block rows and ``(pool, plan)`` per CP rank.
    """
    g = torch.Generator().manual_seed(seed)
    cp, kv_heads, head_dim = cell["cp"], cell["kv_heads"], cell["head_dim"]
    page, block = cell["page"], cell["block"]
    ctx_len = torch.tensor(cell["ctx"])
    batch = len(cell["ctx"])
    positions = int(ctx_len.max()) + block
    shape = (batch, positions, kv_heads, head_dim)
    keys = torch.randn(shape, generator=g).bfloat16()
    values = torch.randn(shape, generator=g).bfloat16()
    query = torch.randn((batch, block, kv_heads * cell["group"], head_dim), generator=g).bfloat16()
    rows = torch.cat((keys.flatten(2), values.flatten(2)), dim=-1)
    block_rows = torch.stack(
        [rows[b, int(ctx_len[b]) + j] for b in range(batch) for j in range(block)]
    )
    global_pages = -(-positions // page)
    local_pages = -(-global_pages // cp)
    table = torch.arange(batch * local_pages).view(batch, local_pages)
    ranks = []
    for cp_rank in range(cp):
        pool = torch.full(
            (batch * local_pages, page, rows.shape[-1]), torch.nan, dtype=torch.bfloat16
        )
        for b in range(batch):
            for p in range(cp_rank, global_pages, cp):
                held = rows[b, p * page : min((p + 1) * page, int(ctx_len[b]))]
                pool[table[b, p // cp], : held.shape[0]] = held
        plan = helix_gqa_window_plan(
            table.to(device), ctx_len.to(device), block, cell["window"], page, cp, cp_rank
        )
        ranks.append((pool.to(device), plan))
    flat_query = query.reshape(batch * block, -1, head_dim).to(device)
    return (ctx_len, keys, values, query), (flat_query, block_rows.to(device), ranks)

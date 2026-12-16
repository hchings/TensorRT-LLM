# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict acceptance of a uniform-width speculative draft, in one Triton launch; with a forced acceptance
count, the forced counts in that launch."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.speculative.fused_accept import MAX_DRAFT_LEN
from tensorrt_llm._torch.speculative.fused_accept import fused_strict_accept as _fused_strict_accept
from tensorrt_llm._torch.speculative.spec_tail_kernels import strict_accept as _strict_accept


class StrictAccept(OpWrapper):
    """Return `(accepted_tokens [B, K + 1], num_accepted_tokens [B])`, both new int32 tensors.

    `target_tokens` holds the sampled target tokens of the step: one per context request, then K + 1
    per generation request (`num_contexts + num_gens * (K + 1)` entries, any integer dtype);
    `draft_tokens` is the [num_gens, K] draft verified this step (any strides); `batch_size =
    num_contexts + num_gens`. A context row accepts its one token (count 1, column 0 defined only);
    a generation row copies its K + 1 target tokens and counts 1 + the number of leading draft
    tokens equal to them.

    `force` (None: the acceptance above) is the forced acceptance count of a benchmark run, as
    `SpecWorkerBase._fused_force_params` returns it: `(base_total, max_total, frac, pool, counter,
    counter_stride, slot_stride, pool_size)`. The tokens are the same; every generation row counts
    `base_total`, plus 1 where `frac > 0`, `base_total < max_total` and the row's draw from the
    float32 `pool`, at `((counter + 1) * counter_stride + row * slot_stride) & (pool_size - 1)`, is
    below `frac`; the int64 `counter` is advanced by one in place for such a call. K is at most
    `MAX_DRAFT_LEN` then.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"K3.1 DFlash2 w{draft_len + 1} verify, {num_gens} generation rows",
                spec=dict(num_contexts=0, num_gens=num_gens, draft_len=draft_len),
            )
            for draft_len in (4, 7)
            for num_gens in (1, 8, 64, 200)
        ),
        *(
            Cell(
                why=f"K3.1 mixed step: {num_contexts} context + {num_gens} generation rows, w{draft_len + 1}",
                spec=dict(num_contexts=num_contexts, num_gens=num_gens, draft_len=draft_len),
            )
            for num_contexts, num_gens, draft_len in ((1, 0, 4), (3, 5, 4), (2, 130, 7))
        ),
        Cell(
            why="drafts handed in as a column slice of a wider draft buffer (strided rows)",
            spec=dict(num_contexts=1, num_gens=9, draft_len=4, draft_buffer_width=7),
        ),
        Cell(
            why="sm_107 DEP16 generation: 12 generation rows a rank, w8",
            spec=dict(num_contexts=0, num_gens=12, draft_len=7),
        ),
        Cell(
            why="sm_107 Helix CP 8 generation: 16 generation rows, w6",
            spec=dict(num_contexts=0, num_gens=16, draft_len=5),
        ),
    )
    note = """
    The Kimi K3.1 target's DFlash worker calls it for every step that is not a
    DFlash2 sampling step (greedy and rejection-off verification; the worker's
    `_sample_and_accept_draft_tokens_base`, after `_sample_tokens_for_batch`), with
    K = max_draft_len (4 for DFlash2 w5, 7 for w8) and the target tokens the
    engine sampled for the step; ragged verification takes the engine's ragged
    helpers instead. The worker then applies its forced-acceptance override to
    the counts; a target may hand the override's decision in as `force` instead,
    which takes the engine's launch that writes the forced counts itself
    (`fused_strict_accept`): the counts and the draws of the override.

    Pure function of its inputs: no metadata, workspace or state; the outputs
    are allocated per call. One launch with a fixed 128-row block, so one
    compiled variant per draft length serves every batch composition; it
    compiles on first use (warm it outside CUDA-graph capture). Integer
    compares only: exact and deterministic. Rows past `batch_size` are not
    written.

    ARCHS lists only what was driven: sm_103 (GB300) and sm_107 (VR200).
    """

    def __call__(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if force is None:
            return _strict_accept(target_tokens, draft_tokens, num_contexts, batch_size)
        return _fused_strict_accept(target_tokens, draft_tokens, num_contexts, batch_size, force)

    def reference(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plain torch: context rows take their token, generation rows the cumulative-match length, or
        the forced count.

        Context rows' columns past 0 are left 0 (the op leaves them undefined; compare column 0).
        A forced count's draws read `counter + 1` without writing `counter`.
        """
        num_gens = batch_size - num_contexts
        draft_len = draft_tokens.shape[-1]
        device = target_tokens.device
        accepted = torch.zeros((batch_size, draft_len + 1), dtype=torch.int32, device=device)
        num_accepted = torch.ones((batch_size,), dtype=torch.int32, device=device)
        accepted[:num_contexts, 0] = target_tokens[:num_contexts].to(torch.int32)
        if num_gens:
            gen = target_tokens[num_contexts : num_contexts + num_gens * (draft_len + 1)]
            gen = gen.reshape(num_gens, draft_len + 1).to(torch.int32)
            accepted[num_contexts:] = gen
            matches = (draft_tokens.to(torch.int32) == gen[:, :draft_len]).to(torch.int32)
            num_accepted[num_contexts:] += torch.cumprod(matches, dim=1).sum(dim=1).to(torch.int32)
        if force is not None and num_gens:
            base_total, max_total, frac, pool, counter, counter_stride, slot_stride, pool_size = (
                force
            )
            num_accepted[num_contexts:] = base_total
            if frac > 0.0 and base_total < max_total:
                rows = torch.arange(num_gens, device=device, dtype=torch.int64)
                draws = ((counter + 1) * counter_stride + rows * slot_stride) & (pool_size - 1)
                extra = (pool[draws] < frac).to(torch.int32)
                num_accepted[num_contexts:] = (base_total + extra).clamp_(max=max_total)
        return accepted, num_accepted

    def is_valid(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> None:
        # The kernel indexes both inputs from the request counts with masks built from those
        # counts alone: a short input is read past its end instead of raising.
        num_gens = batch_size - num_contexts
        width = draft_tokens.shape[-1] + 1
        assert target_tokens.dim() == 1 and target_tokens.is_contiguous(), (
            "target_tokens must be one contiguous [num_contexts + num_gens * (K + 1)] vector"
        )
        assert target_tokens.numel() >= num_contexts + num_gens * width, (
            f"target_tokens holds {target_tokens.numel()} entries, the step needs "
            f"{num_contexts + num_gens * width}; the kernel reads the rest out of bounds"
        )
        assert draft_tokens.dim() == 2 and draft_tokens.shape[0] >= num_gens, (
            f"draft_tokens must be [>= num_gens ({num_gens}), K]; got {tuple(draft_tokens.shape)}"
        )
        if force is not None:
            assert width - 1 <= MAX_DRAFT_LEN, (
                f"a forced count takes at most {MAX_DRAFT_LEN} draft tokens; got {width - 1}"
            )
            base_total, max_total, frac, pool, counter, _, _, pool_size = force
            assert 1 <= base_total <= max_total == width, (base_total, max_total, width)
            if frac > 0.0 and base_total < max_total:
                # The draw masks the pool index with pool_size - 1, and the launch stores the counter.
                assert pool_size & (pool_size - 1) == 0 and pool.numel() >= pool_size, (
                    "the force pool must hold a power-of-two number of draws"
                )
                assert pool.dtype == torch.float32 and counter.dtype == torch.int64


strict_accept = StrictAccept()

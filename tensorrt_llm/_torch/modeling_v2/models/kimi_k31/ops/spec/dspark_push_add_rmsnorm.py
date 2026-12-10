# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DSpark drafter: a row-parallel BF16 projection, its TP all-reduce and the RMSNorm after it as two kernel
launches.

The push GEMM (``kernels/comm/bf16_ar_push_gemm``) stores this rank's BF16 partial rows into the Lamport slots of
the TP group's MNNVL workspace; the finish kernel (``kernels/spec/dspark_lamport_add_rmsnorm``) sums the ranks'
partials, adds the residual where the call has one and applies the RMSNorm. Two entries:
``k31_dspark_push_add_rmsnorm``, the residual form (``o_proj`` and the MLP down projection, each with the norm that
follows it), and ``k31_dspark_push_rmsnorm``, the form without a residual (``hidden_norm(fc(features))`` where
``fc`` is split over the group).

Callers. The MXFP4 attention-TP target (``kimi_k31_pro_mxfp4__sm_103__tep``) asks ``*_serves`` at each call and
runs the residual form through ``ops/spec/k31_dspark_gqa_ops.k31_dspark_linear_ar_add_rmsnorm``. The family drafter
(``ops/spec/dspark_drafter``, which the Helix target ``kimi_k31_pro_mxfp4__sm_103__helix8`` builds) asks once, when
its weights load: ``k31_dspark_push_compile`` compiles the kernels and returns the row counts they serve. The NVFP4
attention-TP target (``kimi_k31_pro_nvfp4__sm_103__tep``) does not call this module: it has its own copy of these
functions and its own reader of ``TRTLLM_K31_DSPARK_AR_ONESHOT``.

A call is served where the group runs MNNVL with 2 to 64 ranks, the push GEMM has a tactic for the rows and the
weight shape, the output is 7,168 wide and the call has at most 192 rows. The entries have no other path, and they
are collectives: every rank of the group makes the call or none does, since a rank that pushed alone would wait in
the finish kernel for the others' partials. A caller therefore decides from what the ranks have in common.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import mnnvl_group

from ...kernels.comm import bf16_ar_push_gemm as _push_gemm
from ...kernels.spec.dspark_lamport_add_rmsnorm import HIDDEN_SIZE as DSPARK_LAMPORT_NORM_HIDDEN
from ...kernels.spec.dspark_lamport_add_rmsnorm import MAX_ROWS as DSPARK_LAMPORT_NORM_MAX_ROWS
from ...kernels.spec.dspark_lamport_add_rmsnorm import (
    compile_dspark_lamport_add_rmsnorm,
    dspark_lamport_add_rmsnorm,
)
from ..comm.oproj_allreduce_push import DEFAULT_ONE_SHOT_MAX_BYTES, lamport_workspace, push_serves
from .k31_dspark_gqa_ops import DSPARK_PUSH_MAX_M, reference_dspark_linear_ar_add_rmsnorm

_K31_DSPARK_AR_ONESHOT_ENV = "TRTLLM_K31_DSPARK_AR_ONESHOT"
_K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES = 4 * 1024 * 1024
#: The most rows of a served call: the push GEMM's and the finish kernel's.
_MAX_ROWS = min(DSPARK_PUSH_MAX_M, DSPARK_LAMPORT_NORM_MAX_ROWS)


def k31_dspark_ar_use_one_shot(rows: int, hidden: int, world: int) -> bool:
    """Select one-shot vs two-shot Lamport transport for DSpark drafter row-parallel projections.

    Defaults to two-shot for ``world >= 16`` (real 4-tray 16xGB300 MNNVL avoids the 1.835 MB
    one-shot broadcast penalty) and one-shot for ``world <= 8`` at ``rows <= 15`` or within
    ``DEFAULT_ONE_SHOT_MAX_BYTES``. ``TRTLLM_K31_DSPARK_AR_ONESHOT`` overrides the default
    (bounded to ``_K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES`` when forced on).
    """
    raw = os.environ.get(_K31_DSPARK_AR_ONESHOT_ENV)
    if raw is not None and raw.strip() != "":
        forced = raw.strip().lower() not in ("0", "false", "no", "off")
        if not forced:
            return False
        return rows * hidden * world * 2 <= _K31_DSPARK_AR_ONESHOT_FORCE_MAX_BYTES
    if world >= 16:
        return False
    return rows <= 15 or _lam.one_shot_for(rows, hidden, world, DEFAULT_ONE_SHOT_MAX_BYTES)


def _transport(rows: int, hidden: int, world: int) -> tuple[bool, bool]:
    """``(one_shot, two_shot_bits)`` of a call: its Lamport transport, and whether a one-shot call reduces in the
    two-shot kernel's order (a call the engine would run two-shot)."""
    one_shot = k31_dspark_ar_use_one_shot(rows, hidden, world)
    two_shot_bits = one_shot and not _lam.one_shot_for(
        rows, hidden, world, DEFAULT_ONE_SHOT_MAX_BYTES
    )
    return one_shot, two_shot_bits


def _read_in_place(tensor: torch.Tensor) -> bool:
    """Whether the kernels read ``tensor`` where it is: contiguous BF16 on a GPU."""
    return tensor.is_cuda and tensor.is_contiguous() and tensor.dtype == torch.bfloat16


def _served_world(weight: torch.Tensor, all_reduce, norm_weight: torch.Tensor) -> int:
    """The ranks of the MNNVL group over which a projection ``weight [7168, K]`` with the norm ``norm_weight``
    after it is served, at the row counts the push GEMM has a tactic for; 0 where it is not: no MNNVL group of 2 to
    64 ranks, another output width, or a norm weight the finish kernel does not read in place."""
    group = mnnvl_group(all_reduce)
    if (
        group is None
        or not 2 <= group[0].tp_size <= 64
        or weight.dim() != 2
        or weight.shape[0] != DSPARK_LAMPORT_NORM_HIDDEN
        or not _read_in_place(norm_weight)
    ):
        return 0
    return group[0].tp_size


def k31_dspark_push_add_rmsnorm_serves(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
) -> bool:
    """Whether :data:`k31_dspark_push_add_rmsnorm` serves this call, from this rank's tensors: for a caller that
    asks at each call, and whose ranks hold tensors of one layout."""
    return (
        _served_world(weight, all_reduce, norm_weight) > 0
        and push_serves(x, weight, all_reduce)
        and x.shape[0] <= _MAX_ROWS
        and _read_in_place(residual)
    )


def k31_dspark_push_rmsnorm_serves(
    x: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    norm_weight: torch.Tensor,
) -> bool:
    """Whether :data:`k31_dspark_push_rmsnorm` serves this call, as :func:`k31_dspark_push_add_rmsnorm_serves`."""
    return (
        _served_world(weight, all_reduce, norm_weight) > 0
        and push_serves(x, weight, all_reduce)
        and x.shape[0] <= _MAX_ROWS
    )


def _push_and_finish(
    input: torch.Tensor,
    weight: torch.Tensor,
    all_reduce,
    residual: Optional[torch.Tensor],
    norm_weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    **finish,
) -> None:
    """The two launches of a served call into ``out``: the push GEMM, then the finish kernel on the group's
    workspace with the call's transport (``finish``: the residual form's ``res_out`` and ``write_residual``)."""
    rows, hidden = input.shape[0], weight.shape[0]
    world = mnnvl_group(all_reduce)[0].tp_size
    one_shot, two_shot_bits = _transport(rows, hidden, world)
    ws = lamport_workspace(all_reduce, rows, hidden, one_shot)
    use_pdl = get_env_enable_pdl()
    _push_gemm.run_bf16_gemm_ar_push(input, weight, ws, one_shot, out, use_pdl=use_pdl)
    dspark_lamport_add_rmsnorm(
        ws,
        rows,
        residual,
        norm_weight,
        float(eps),
        out,
        one_shot=one_shot,
        use_pdl=use_pdl,
        two_shot_bits=two_shot_bits,
        **finish,
    )


def _cell(rows: int, k: int, why: str) -> Cell:
    return Cell(why=why, spec=dict(world=4, rows=rows, k=k))


class K31DSparkPushAddRmsnorm(OpWrapper):
    """``(out, residual)``: ``h = all_reduce(input @ weight^T) + residual``, then ``residual = bf16(h)`` (in place,
    or into ``res_out``; not written with ``write_residual=False``) and ``out = bf16(rmsnorm(h) * norm_weight)`` (a
    new tensor): a row-parallel projection of the drafter, its TP all-reduce and the fused add and norm after it.

    ``input [M, K]`` / ``weight [7168, K]``: this rank's shard of the projection (BF16; ``input`` contiguous);
    ``all_reduce``: the engine ``AllReduce`` module of the drafter's TP group, MNNVL; ``residual [M, 7168]`` and
    ``norm_weight [7168]`` contiguous BF16. Two kernels run: the push GEMM stores its BF16 partial rows into the
    Lamport slots of the group's MNNVL workspace, and the finish kernel sums the ranks' partials, adds the
    residual and applies the RMSNorm.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        _cell(5, 768, "o_proj shard, one request's block: one-shot"),
        _cell(10, 768, "o_proj shard, two blocks: one-shot in the two-shot kernel's order"),
        _cell(16, 768, "o_proj shard: two-shot"),
        _cell(192, 768, "o_proj shard, the last rows the kernels take"),
        _cell(5, 1792, "MLP down shard, one request's block: one-shot"),
        _cell(20, 1792, "MLP down shard: two-shot"),
        _cell(80, 1792, "MLP down shard, the last rows the push GEMM has a tactic for"),
    )
    note = """
    Not bit for bit the projection, the engine all-reduce and the fused add and norm run one after the other: the
    finish kernel rounds the group's sum to BF16 as the engine all-reduce does, in that all-reduce's order, before
    the add and the norm, so the two differ only where the push GEMM (the `oproj_allreduce_push` GEMM, not the
    library GEMM) rounds a partial the other way: the cells hold 99.9% of the elements equal. Workspace and
    ordering rules as `oproj_allreduce_push`: the group's engine MNNVL workspace (grown before CUDA-graph capture),
    every rank the same calls; the finish kernel must be the next kernel on the workspace after the push GEMM. No
    other path: a call that is not served (`k31_dspark_push_add_rmsnorm_serves`) raises in the push GEMM or reads
    its tensors wrongly, which `is_valid` says. The cells are the shards of a group of eight ranks, run on four
    ranks of one tray with MNNVL forced and the one-shot threshold that gives four ranks the transports of eight:
    one-shot up to 9 rows, one-shot in the two-shot kernel's order up to 15, two-shot above.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        all_reduce: AllReduce,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        res_out: Optional[torch.Tensor] = None,
        write_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty_like(residual)
        updated = residual if res_out is None else res_out
        _push_and_finish(
            input,
            weight,
            all_reduce,
            residual,
            norm_weight,
            eps,
            out,
            res_out=updated,
            write_residual=write_residual,
        )
        return out, updated

    def reference(
        self,
        inputs_in_rank_order: Sequence[torch.Tensor],
        weights_in_rank_order: Sequence[torch.Tensor],
        all_reduce: AllReduce,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        res_out: Optional[torch.Tensor] = None,
        write_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collective: every rank's ``input`` and ``weight`` in rank order. The FP32 sum of the partial products,
        the residual added and the norm applied in FP32, each rounded once: ``(out, updated residual)``, on a copy
        of ``residual``. ``all_reduce``, ``res_out`` and ``write_residual`` are ignored."""
        del all_reduce, res_out, write_residual
        with true_fp32_matmul():
            return reference_dspark_linear_ar_add_rmsnorm(
                inputs_in_rank_order, weights_in_rank_order, residual, norm_weight, eps
            )

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        all_reduce: AllReduce,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        res_out: Optional[torch.Tensor] = None,
        write_residual: bool = True,
    ) -> None:
        assert input.dim() == 2 and weight.dim() == 2 and input.shape[1] == weight.shape[1], (
            f"input [M, K] and weight [N, K]; got {tuple(input.shape)} / {tuple(weight.shape)}"
        )
        assert residual.shape == (input.shape[0], weight.shape[0]), tuple(residual.shape)
        assert norm_weight.shape == (weight.shape[0],), tuple(norm_weight.shape)
        assert k31_dspark_push_add_rmsnorm_serves(
            input, weight, all_reduce, residual, norm_weight
        ), "not a served call, and the op has no other path"
        assert res_out is None or (res_out.shape == residual.shape and _read_in_place(res_out)), (
            "res_out is read in place as the residual is"
        )


class K31DSparkPushRmsnorm(OpWrapper):
    """``bf16(rmsnorm(all_reduce(input @ weight^T)) * norm_weight)``, a new tensor: a projection split over the TP
    group by its columns, the group's all-reduce and the RMSNorm after it (the drafter's ``hidden_norm(fc(x))``).

    ``input [M, K]``: this rank's columns of the rows, contiguous or a column slice of wider contiguous rows that
    starts and steps at a 32-byte address; ``weight [7168, K]``: this rank's columns of the weight (BF16,
    contiguous); ``all_reduce`` and ``norm_weight`` as :class:`K31DSparkPushAddRmsnorm`, whose two kernels run,
    the finish without a residual.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        _cell(1, 4480, "fc columns, one row: one-shot, the slice read as contiguous"),
        _cell(6, 4480, "fc columns, one request's features: one-shot"),
        _cell(12, 4480, "fc columns: one-shot in the two-shot kernel's order"),
        _cell(80, 4480, "fc columns, the last rows the push GEMM has a tactic for: two-shot"),
    )
    note = """
    Another rounding of the same sum than the whole projection and its norm: each rank's partial is rounded to
    BF16 before the group's sum, where the whole projection rounds once (about 61% of the elements equal). The
    push GEMM, the workspace and ordering rules, the absence of another path and the cells' ranks and transports as
    `K31DSparkPushAddRmsnorm`.
    """

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        all_reduce: AllReduce,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        out = torch.empty(
            (input.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=input.device
        )
        _push_and_finish(input, weight, all_reduce, None, norm_weight, eps, out)
        return out

    def reference(
        self,
        inputs_in_rank_order: Sequence[torch.Tensor],
        weights_in_rank_order: Sequence[torch.Tensor],
        all_reduce: AllReduce,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """Collective: every rank's ``input`` and ``weight`` in rank order (``all_reduce`` is ignored). The FP32
        sum of the partial products with the norm applied in FP32, rounded once."""
        del all_reduce
        acc = None
        with true_fp32_matmul():
            for x, w in zip(inputs_in_rank_order, weights_in_rank_order):
                part = x.float() @ w.float().t()
                acc = part if acc is None else acc + part
        scale = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (acc * scale * norm_weight.float()).to(torch.bfloat16)

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        all_reduce: AllReduce,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert input.dim() == 2 and weight.dim() == 2 and input.shape[1] == weight.shape[1], (
            f"input [M, K] and weight [N, K]; got {tuple(input.shape)} / {tuple(weight.shape)}"
        )
        assert norm_weight.shape == (weight.shape[0],), tuple(norm_weight.shape)
        assert k31_dspark_push_rmsnorm_serves(input, weight, all_reduce, norm_weight), (
            "not a served call, and the op has no other path"
        )


k31_dspark_push_add_rmsnorm = K31DSparkPushAddRmsnorm()
k31_dspark_push_rmsnorm = K31DSparkPushRmsnorm()


def k31_dspark_push_compile(
    weight: torch.Tensor,
    all_reduce,
    norm_weight: torch.Tensor,
    *,
    has_residual: bool,
    tokens_row_stride: Optional[int] = None,
) -> frozenset:
    """Compile, without a launch, every kernel that the served calls of one projection launch, and return the row
    counts they serve: the residual form (:data:`k31_dspark_push_add_rmsnorm`) or the form without one
    (:data:`k31_dspark_push_rmsnorm`) of ``weight [7168, K]`` with the norm ``norm_weight`` over ``all_reduce``'s
    group. ``tokens_row_stride`` is the row stride of an input that is a column slice of wider rows (``K`` for a
    contiguous input, the default).

    A drafter calls it when its weights load, so that no step compiles a kernel and a step is served by its row
    count alone: the set follows from the group, the weight's shape and placement and the norm weight, which the
    ranks of a group have in common, so every rank is served the same steps. Empty where the group or the
    projection is not served.
    """
    world = _served_world(weight, all_reduce, norm_weight)
    if (
        not world
        or not _read_in_place(weight)
        or torch.cuda.get_device_capability(weight.device) not in ((10, 0), (10, 3))
    ):
        return frozenset()
    hidden, k = weight.shape
    # The push GEMM reads a slice's rows where they are: K-major rows that step at a 32-byte address.
    if tokens_row_stride is not None and (tokens_row_stride < k or tokens_row_stride % 16):
        return frozenset()
    use_pdl = get_env_enable_pdl()
    served = set()
    for rows in range(1, _MAX_ROWS + 1):
        one_shot, two_shot_bits = _transport(rows, hidden, world)
        gemm = _push_gemm.compile_bf16_gemm_ar_push(
            rows,
            hidden,
            k,
            world,
            weight.device,
            one_shot=one_shot,
            use_pdl=use_pdl,
            # One row of a column slice is contiguous: the push GEMM reads it as a row of K.
            tokens_row_stride=None if rows == 1 else tokens_row_stride,
        )
        if gemm is None:
            continue
        compile_dspark_lamport_add_rmsnorm(
            world,
            rows,
            one_shot=one_shot,
            has_residual=has_residual,
            use_pdl=use_pdl,
            two_shot_bits=two_shot_bits,
        )
        served.add(rows)
    return frozenset(served)


__all__ = [
    "K31DSparkPushAddRmsnorm",
    "K31DSparkPushRmsnorm",
    "k31_dspark_ar_use_one_shot",
    "k31_dspark_push_add_rmsnorm",
    "k31_dspark_push_add_rmsnorm_serves",
    "k31_dspark_push_compile",
    "k31_dspark_push_rmsnorm",
    "k31_dspark_push_rmsnorm_serves",
]

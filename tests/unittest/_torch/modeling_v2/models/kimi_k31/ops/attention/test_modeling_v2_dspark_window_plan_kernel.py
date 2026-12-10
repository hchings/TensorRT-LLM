# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rows one Helix CP rank reads for a step's GQA DSpark block decode in one kernel launch
(``kernels/attention/dspark_helix_window_plan``, the ``one_launch`` path of
``ops/attention/dspark_window.helix_gqa_window_plan``) against the PyTorch plan it replaces.

Integers and flags only, so the comparison is bit for bit: the kernel's pages, offsets, stored flags and visible
flags equal the PyTorch plan's, with its dtypes (int64, int64, bool, bool) and shapes.

GPU (one GPU): every CP rank of several layouts (the helix8 deployment's 64-token pages, window of 2,048 and block
of 5 among them), requests in another order than the page table's rows, and context lengths at both edges of a
page, of the CP span and of the window; in a replayed CUDA graph; the one-launch window partial takes the
kernel's plan; and the drafter's compile at load is the one every decode step launches. CPU: inputs the kernel
does not take keep the PyTorch plan, the switch, the bound on the past rows, and the drafter's handling of the
option.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    dspark_helix_window_partial as partial_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    dspark_helix_window_plan as kernel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    helix_gqa_window_past_rows,
    helix_gqa_window_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
    K31DSparkDraftModel,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

gpu = on_sm(103, reason="the one-launch window plan is the sm_103 Helix target's")
cpu_only = pytest.mark.cpu_only

_CELLS = {
    "cp1": dict(cp=1, page=16, window=40, block=3),
    "cp2-page4": dict(cp=2, page=4, window=16, block=5),
    # A CP size and a window that are no powers of two.
    "cp3-page8": dict(cp=3, page=8, window=25, block=2),
    "cp4-page8": dict(cp=4, page=8, window=48, block=4),
    # A window that is no multiple of the CP span, and a block wider than the helix8 deployment's.
    "cp8-block7": dict(cp=8, page=32, window=1000, block=7),
    # The helix8 deployment: 64-token pages and a window of 2,048, so 256 past rows per rank, a block of 5.
    "cp8-drafter": dict(cp=8, page=64, window=2048, block=5),
}
_NAMES = ("pages", "offsets", "stored", "visible")


def _inputs(cp, page, window, block, device, table_dtype, index_dtype, seed=0):
    """A page table, the requests' rows of it in another order, and their context lengths."""
    gen = torch.Generator().manual_seed(seed)
    span = page * cp
    edges = {0, 1, page - 1, page, page + 1, span - 1, span, span + 1}
    edges |= {window - 2, window - 1, window, window + 1, window + span - 1, 3 * window + 7}
    drawn = torch.randint(0, 4 * window + 3 * span, (24,), generator=gen).tolist()
    lengths = torch.tensor(sorted(e for e in edges if e >= 0) + drawn, dtype=index_dtype)
    batch = lengths.shape[0]
    max_pages = (int(lengths.max()) + block) // span + 2
    tables = torch.randint(0, 1 << 20, (batch + 3, max_pages), generator=gen, dtype=table_dtype)
    rows = torch.randperm(batch + 3, generator=gen).to(index_dtype)
    return tables.to(device), rows.to(device), lengths.to(device)


def _assert_same_plan(got, want):
    for name, out, ref in zip(_NAMES, got, want):
        assert out.dtype == ref.dtype and out.shape == ref.shape, name
        assert out.is_contiguous(), name
        assert torch.equal(out, ref), name


@gpu
@pytest.mark.parametrize("cell", list(_CELLS), ids=list(_CELLS))
def test_kernel_plan_is_the_pytorch_plan(cell):
    spec = _CELLS[cell]
    cp, page, window, block = spec["cp"], spec["page"], spec["window"], spec["block"]
    tables, rows, lengths = _inputs(
        cp, page, window, block, torch.device("cuda"), torch.int32, torch.int64
    )
    batch = lengths.shape[0]
    assert kernel.dspark_helix_window_plan_runs(tables, rows, lengths, block, window, page, cp)
    gathered = tables.index_select(0, rows[:batch])
    for rank in range(cp):
        want = helix_gqa_window_plan(gathered, lengths, block, window, page, cp, rank)
        got = helix_gqa_window_plan(
            tables, lengths, block, window, page, cp, rank, one_launch=True, rows=rows
        )
        _assert_same_plan(got, want)
        # Rows the caller gathered itself, and the PyTorch chain over the whole table.
        _assert_same_plan(
            helix_gqa_window_plan(
                gathered, lengths, block, window, page, cp, rank, one_launch=True
            ),
            want,
        )
        _assert_same_plan(
            helix_gqa_window_plan(tables, lengths, block, window, page, cp, rank, rows=rows), want
        )
    assert want[0].shape == (batch, helix_gqa_window_past_rows(window, page, cp))
    # Every rank's rows together are each query's window: min(position + 1, window) visible rows.
    visible = sum(
        helix_gqa_window_plan(
            tables, lengths, block, window, page, cp, rank, one_launch=True, rows=rows
        )[3].sum(-1)
        for rank in range(cp)
    )
    position = lengths.long()[:, None] + torch.arange(block, device=lengths.device)
    assert torch.equal(visible, (position + 1).clamp_max(window))


@gpu
def test_kernel_plan_reads_other_integer_dtypes():
    cp, page, window, block = 2, 4, 16, 5
    tables, rows, lengths = _inputs(
        cp, page, window, block, torch.device("cuda"), torch.int64, torch.int32, seed=1
    )
    assert kernel.dspark_helix_window_plan_runs(tables, rows, lengths, block, window, page, cp)
    for rank in range(cp):
        want = helix_gqa_window_plan(
            tables.index_select(0, rows[: lengths.shape[0]].long()),
            lengths,
            block,
            window,
            page,
            cp,
            rank,
        )
        got = helix_gqa_window_plan(
            tables, lengths, block, window, page, cp, rank, one_launch=True, rows=rows
        )
        _assert_same_plan(got, want)


@gpu
def test_kernel_plan_replays_in_a_cuda_graph():
    spec = _CELLS["cp8-drafter"]
    cp, page, window, block = spec["cp"], spec["page"], spec["window"], spec["block"]
    device = torch.device("cuda")
    first = _inputs(cp, page, window, block, device, torch.int32, torch.int64, seed=2)
    second = _inputs(cp, page, window, block, device, torch.int32, torch.int64, seed=3)
    assert all(a.shape == b.shape for a, b in zip(first, second))
    rank = 5
    # Compile, then capture over buffers and replay on other values in them.
    helix_gqa_window_plan(
        first[0], first[2], block, window, page, cp, rank, one_launch=True, rows=first[1]
    )
    tables, rows, lengths = (t.clone() for t in first)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = helix_gqa_window_plan(
            tables, lengths, block, window, page, cp, rank, one_launch=True, rows=rows
        )
    for buffer, value in zip((tables, rows, lengths), second):
        buffer.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    want = helix_gqa_window_plan(
        second[0].index_select(0, second[1][: lengths.shape[0]]),
        second[2],
        block,
        window,
        page,
        cp,
        rank,
    )
    _assert_same_plan(got, want)


@gpu
def test_one_launch_partial_takes_the_kernel_plan():
    spec = _CELLS["cp8-drafter"]
    cp, page, window, block = spec["cp"], spec["page"], spec["window"], spec["block"]
    device = torch.device("cuda")
    tables, rows, lengths = _inputs(cp, page, window, block, device, torch.int32, torch.int64)
    plan = helix_gqa_window_plan(
        tables, lengths, block, window, page, cp, 0, one_launch=True, rows=rows
    )
    kv_heads, heads, head_dim = 2, 4, 16
    tokens = lengths.shape[0] * block
    query = torch.zeros((tokens, heads, head_dim), dtype=torch.bfloat16, device=device)
    pool = torch.zeros((1, page, 2 * kv_heads * head_dim), dtype=torch.bfloat16, device=device)
    block_rows = torch.zeros((tokens, 2 * kv_heads * head_dim), dtype=torch.bfloat16, device=device)
    assert partial_kernel.dspark_helix_window_partial_runs(
        query, pool, plan, block_rows, kv_heads, head_dim
    )


@cpu_only
def test_plan_keeps_the_pytorch_chain_on_a_cpu():
    cp, page, window, block = 4, 8, 48, 4
    tables, rows, lengths = _inputs(
        cp, page, window, block, torch.device("cpu"), torch.int32, torch.int64
    )
    assert not kernel.dspark_helix_window_plan_runs(tables, rows, lengths, block, window, page, cp)
    gathered = tables.index_select(0, rows[: lengths.shape[0]])
    for rank in range(cp):
        want = helix_gqa_window_plan(gathered, lengths, block, window, page, cp, rank)
        _assert_same_plan(
            helix_gqa_window_plan(
                tables, lengths, block, window, page, cp, rank, one_launch=True, rows=rows
            ),
            want,
        )
        _assert_same_plan(
            helix_gqa_window_plan(
                gathered, lengths, block, window, page, cp, rank, one_launch=True
            ),
            want,
        )
    with pytest.raises(ValueError, match="one-launch DSpark Helix window plan"):
        kernel.dspark_helix_window_plan(tables, rows, lengths, block, window, page, cp, 0)


@cpu_only
def test_past_rows_bound_is_the_plans():
    for window in (1, 2, 16, 25, 48, 1000, 2048, 4097):
        for page in (1, 4, 32, 64):
            for cp in (1, 2, 3, 8):
                assert kernel.helix_window_past_rows(window, page, cp) == (
                    helix_gqa_window_past_rows(window, page, cp)
                )


def _compiled_variants(forget: bool = False) -> int:
    """The variants of the kernel that Triton holds compiled in this process (its per-device kernel caches),
    after dropping them when ``forget``."""
    caches = kernel._dspark_helix_window_plan_kernel.device_caches
    if forget:
        caches.clear()
    return sum(len(cache[0]) for cache in caches.values())


@gpu
def test_the_drafter_compiles_the_kernel_at_load_for_every_decode_step():
    """The compile at load is the one a decode step launches: Triton compiles by the deployment's constants and
    by the dtypes of a step's page table (int32), table rows and lengths (int64), which the load gives it. The
    batch, the table's size, the rank and where the worker's buffers start are not part of that compile."""
    spec = _CELLS["cp8-drafter"]
    cp, page, window, block = spec["cp"], spec["page"], spec["window"], spec["block"]
    device = torch.device("cuda")
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter._helix_mapping = SimpleNamespace(
        cp_rank=3, cp_size=cp, cp_config={"tokens_per_block": page}
    )
    drafter._helix_exchange_mapping = None
    drafter._window, drafter.block_size = window, block
    # Whatever the tests before this one compiled is dropped, so the load's compile is the only one held.
    assert _compiled_variants(forget=True) == 0
    drafter._prewarm_helix_plan_kernel(device)
    assert _compiled_variants() == 1
    assert drafter._helix_plan_kernel_warm == (
        block,
        window,
        page,
        torch.int32,
        torch.int64,
        torch.int64,
    )

    tables, rows, lengths = _inputs(
        cp, page, window, block, device, torch.int32, torch.int64, seed=5
    )
    # The same table, rows and lengths starting 4 and 8 bytes into a longer buffer.
    shifted = torch.empty(tables.numel() + 1, dtype=tables.dtype, device=device)[1:].view_as(tables)
    shifted.copy_(tables)
    for batch in (1, 2, 8, lengths.shape[0] - 1):
        for rank in (0, 1, 3):
            step_rows, step_lengths = rows[1 : 1 + batch], lengths[1 : 1 + batch]
            want = helix_gqa_window_plan(
                tables.index_select(0, step_rows), step_lengths, block, window, page, cp, rank
            )
            for table in (tables, shifted):
                # The kernel itself, which raises for inputs it does not take.
                got = kernel.dspark_helix_window_plan(
                    table, step_rows, step_lengths, block, window, page, cp, rank
                )
                _assert_same_plan(got, want)
    # The deployment's full batch: 64 requests.
    full_rows, full_lengths = rows.repeat(2)[:64], lengths.repeat(2)[:64]
    assert full_lengths.shape[0] == 64
    _assert_same_plan(
        kernel.dspark_helix_window_plan(
            tables, full_rows, full_lengths, block, window, page, cp, 3
        ),
        helix_gqa_window_plan(
            tables.index_select(0, full_rows), full_lengths, block, window, page, cp, 3
        ),
    )
    # A table of one page per request (a stride of 1), which holds the first positions of rank 0's first page.
    narrow = tables[:, :1].contiguous()
    short = torch.arange(4, dtype=torch.int64, device=device)
    _assert_same_plan(
        kernel.dspark_helix_window_plan(narrow, short, short, block, window, page, cp, 0),
        helix_gqa_window_plan(narrow[:4], short, block, window, page, cp, 0),
    )
    assert _compiled_variants() == 1, "a decode step compiled the kernel again"


@cpu_only
@pytest.mark.parametrize("value, enabled", [(None, True), ("1", True), ("0", False)])
def test_switch(monkeypatch, value, enabled):
    name = "TRTLLM_K31_DSPARK_HELIX_PLAN_KERNEL"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert kernel.dspark_helix_plan_kernel_enabled() is enabled


@cpu_only
def test_the_drafter_keeps_the_pytorch_plan_for_inputs_the_kernel_does_not_take():
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter._helix_plan_kernel = True
    drafter._helix_mapping = SimpleNamespace(cp_rank=5, cp_size=8)
    drafter._window = 2048
    tables = torch.zeros((2, 4), dtype=torch.int32)
    rows = torch.arange(2)
    lengths = torch.zeros(2, dtype=torch.int64)
    assert not drafter._report_helix_plan_kernel(tables, rows, lengths, 5, 64)
    assert drafter._helix_plan_kernel_reported and not drafter._helix_plan_kernel


def _reporting_drafter(monkeypatch, said):
    """A drafter whose first block decode takes the kernel (as on a GPU), with what it logs kept in ``said``."""
    monkeypatch.setattr(kernel, "dspark_helix_window_plan_runs", lambda *args: True)
    monkeypatch.setattr(dspark_drafter.logger, "info", said.append)
    monkeypatch.setattr(dspark_drafter.logger, "warning", said.append)
    drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter._helix_plan_kernel = True
    drafter._helix_mapping = SimpleNamespace(cp_rank=5, cp_size=8, cp_config={})
    drafter._helix_exchange_mapping = None
    drafter._window, drafter.block_size = 2048, 5
    return drafter


@cpu_only
def test_the_drafter_says_whether_the_load_compiled_the_kernel(monkeypatch):
    said = []
    drafter = _reporting_drafter(monkeypatch, said)
    tables = torch.zeros((2, 4), dtype=torch.int32)
    rows = torch.arange(2)
    lengths = torch.zeros(2, dtype=torch.int64)
    drafter._helix_plan_kernel_warm = (5, 2048, 64, torch.int32, torch.int64, torch.int64)
    assert drafter._report_helix_plan_kernel(tables, rows, lengths, 5, 64)
    assert "pages of 64, compiled at load)" in said[-1]
    # Another page size, or another dtype, than the load compiled for.
    assert drafter._report_helix_plan_kernel(tables, rows, lengths, 5, 32)
    assert "pages of 32, compiled at this step)" in said[-1]
    assert drafter._report_helix_plan_kernel(tables.long(), rows, lengths, 5, 64)
    assert "compiled at this step)" in said[-1]
    assert drafter._helix_plan_kernel


@cpu_only
def test_a_load_without_a_page_size_warns_that_the_first_decode_step_compiles(monkeypatch):
    said = []
    drafter = _reporting_drafter(monkeypatch, said)
    drafter._prewarm_helix_plan_kernel(torch.device("cpu"))
    assert drafter._helix_plan_kernel_warm is None
    assert len(said) == 1 and "is not compiled at load" in said[0]
    assert "compiles at the first decode step" in said[0]

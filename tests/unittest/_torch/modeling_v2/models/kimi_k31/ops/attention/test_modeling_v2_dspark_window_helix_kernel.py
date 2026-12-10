# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Helix CP rank's partial of the GQA DSpark drafter's block decode in one kernel launch
(``kernels/attention/dspark_helix_window_partial``, the ``one_launch`` path of
``ops/attention/dspark_window.helix_gqa_window_partial``).

GPU (one GPU): every CP rank's pool and plan are simulated in one process. Each rank's kernel partial is compared
with the PyTorch partial it replaces, computed under IEEE FP32 matmul. The two form the same exact BF16 x BF16
score products and add them in FP32 in a different order, and the kernel's value product keeps the FP32 mantissa
(three TF32 passes), so their FP32 results differ by rounding only and their BF16 outputs are the same values but
where that difference straddles a BF16 rounding boundary:

* partial: at least 99.9% of the elements are equal, and none is further than one BF16 rounding step (``2^-7`` of
  the larger value) plus ``1e-6``, the FP32 summation error that is left where a value cancels to near zero;
* log-sum-exp: FP32 on both sides, within ``1e-5`` (a few FP32 rounding steps at these magnitudes), with the same
  ``-inf`` entries: the queries with no visible row on the rank, whose partials are zeros on both sides.

PyTorch's default FP32 matmul on this hardware is one TF32 pass (about ``1e-3`` relative), so the default PyTorch
partial is itself several BF16 rounding steps from the IEEE one: the kernel is held to the IEEE one. The ranks'
kernel partials, merged, are also compared with dense per-query attention. The kernel under the Helix exchange of
a multi-rank forward runs in the helix8 end-to-end runs.

CPU: inputs the kernel does not take keep the PyTorch partial, and the drafter's handling of the option.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    dspark_helix_window_partial as kernel,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    gqa_window_attention_reference,
    helix_gqa_window_partial,
    helix_gqa_window_past_rows,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
    combine_helix_partials,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_dspark_helix_inputs import (
    helix_block_decode,  # noqa: E402 — needs the path declared above
)
from _k31_utils import on_sm  # noqa: E402
from _precision import true_fp32_matmul  # noqa: E402

gpu = on_sm(103, reason="the one-launch window partial is the sm_103 Helix target's")

_CELLS = {
    # 16-wide heads, the narrowest the kernel tiles: contexts shorter than the window, inside it and well past it.
    "cp2-d16": dict(
        cp=2, kv_heads=4, group=3, head_dim=16, page=4, window=16, block=5, ctx=(0, 2, 15, 40)
    ),
    "cp4-d32": dict(
        cp=4, kv_heads=2, group=6, head_dim=32, page=8, window=48, block=4, ctx=(0, 5, 70, 300)
    ),
    # The drafter's heads on the helix8 target: 96 query heads over 16 KV heads, 64 wide.
    "cp8-drafter-heads": dict(
        cp=8, kv_heads=16, group=6, head_dim=64, page=8, window=48, block=4, ctx=(0, 5, 70, 300)
    ),
    # The helix8 deployment's block decode: 64-token pages and a window of 2,048, so 256 past rows per rank (one
    # tile), a block of 5; contexts at both edges of a page and of the window.
    "cp8-drafter": dict(
        cp=8,
        kv_heads=16,
        group=6,
        head_dim=64,
        page=64,
        window=2048,
        block=5,
        ctx=(0, 63, 700, 2047, 2048, 5000),
    ),
    # 112 past rows per rank: several tiles of 16, and a last tile of 64 that the rows do not fill.
    "cp2-tiles": dict(
        cp=2, kv_heads=2, group=6, head_dim=32, page=16, window=200, block=5, ctx=(0, 31, 150, 700)
    ),
}
# The CPU tests' cell: 8-wide heads, which the kernel does not tile.
_NARROW = dict(
    cp=2, kv_heads=4, group=3, head_dim=8, page=4, window=16, block=5, ctx=(0, 2, 15, 40)
)


def _assert_matches(got, want) -> int:
    """The kernel's ``(partial, lse)`` against the PyTorch partial's (see the module docstring); returns the
    number of partial elements that are not equal."""
    partial, lse = got
    want_partial, want_lse = want
    assert partial.dtype == want_partial.dtype == torch.bfloat16
    assert partial.shape == want_partial.shape
    assert lse.dtype == want_lse.dtype == torch.float32 and lse.shape == want_lse.shape
    assert torch.isfinite(partial).all() and not torch.isnan(lse).any()
    no_row = torch.isneginf(want_lse)
    assert torch.equal(torch.isneginf(lse), no_row)
    assert not partial[no_row].any() and not want_partial[no_row].any()
    torch.testing.assert_close(lse[~no_row], want_lse[~no_row], rtol=0, atol=1e-5)
    a, b = partial.float(), want_partial.float()
    step = torch.maximum(a.abs(), b.abs()) * 2.0**-7
    far = int(((a - b).abs() > step + 1e-6).sum())
    assert far == 0, f"{far} of {a.numel()} elements are further than one BF16 rounding step apart"
    return int((a != b).sum())


def _rank_partials(cell: dict, seed: int = 7, **tactic):
    """Every CP rank's kernel partial of a cell's block decode, each checked against the PyTorch partial.

    Returns the dense inputs, the ranks' ``(partial, lse)`` and the fraction of partial elements that are equal.
    """
    kv_heads, head_dim = cell["kv_heads"], cell["head_dim"]
    dense, (flat_query, block_rows, ranks) = helix_block_decode(cell, seed, "cuda")
    got, differ, total = [], 0, 0
    for pool, plan in ranks:
        inputs = (flat_query, pool, plan, block_rows, kv_heads, head_dim)
        assert kernel.dspark_helix_window_partial_runs(*inputs)
        with true_fp32_matmul():
            want = helix_gqa_window_partial(*inputs)
        if tactic:
            got.append(kernel.dspark_helix_window_partial(*inputs, **tactic))
        else:
            got.append(helix_gqa_window_partial(*inputs, one_launch=True))
        differ += _assert_matches(got[-1], want)
        total += want[0].numel()
    return dense, got, 1.0 - differ / total


@gpu
@pytest.mark.parametrize("name", list(_CELLS))
def test_each_rank_matches_the_pytorch_partial_and_the_merge_dense_attention(name):
    cell = _CELLS[name]
    (ctx_len, keys, values, query), got, equal = _rank_partials(cell)
    assert equal >= 0.999, f"only {equal:.4%} of the partial elements are equal"
    partials, lses = zip(*got)
    # Some rank holds no row of some query: the combine's no-op, which the kernel writes itself.
    assert any(bool(torch.isneginf(lse).any()) for lse in lses)
    rows, num_heads = lses[0].shape
    merged = combine_helix_partials(torch.stack(partials), torch.stack(lses))
    dense = gqa_window_attention_reference(query, keys, values, ctx_len, cell["window"])
    dense = dense.reshape(rows, num_heads, cell["head_dim"]).to("cuda")
    # BF16 partials merged in FP32 and rounded to BF16 again, against FP32 attention rounded once.
    torch.testing.assert_close(merged.float(), dense.float(), rtol=2e-2, atol=2e-2)


@gpu
@pytest.mark.parametrize("heads_per_program, tile", [(1, 16), (2, 64), (3, 16), (3, 64), (3, 256)])
def test_every_head_packing_and_tile_gives_the_partial(heads_per_program, tile):
    cell = _CELLS["cp2-tiles"]
    past = helix_gqa_window_past_rows(cell["window"], cell["page"], cell["cp"])
    assert past == 112 and past % 64
    _, _, equal = _rank_partials(cell, heads_per_program=heads_per_program, tile=tile)
    assert equal >= 0.999, f"only {equal:.4%} of the partial elements are equal"


@gpu
def test_replays_in_a_cuda_graph():
    """A captured launch reads its inputs at replay: another step's queries, rows and plan, written in place."""
    cell = _CELLS["cp8-drafter-heads"]
    kv_heads, head_dim = cell["kv_heads"], cell["head_dim"]
    _, (flat_query, block_rows, ranks) = helix_block_decode(cell, 7, "cuda")
    _, (next_query, next_rows, next_ranks) = helix_block_decode(
        {**cell, "ctx": (300, 70, 0, 5)}, 11, "cuda"
    )
    pool, plan = ranks[2]
    next_pool, next_plan = next_ranks[2]
    inputs = (flat_query, pool, plan, block_rows, kv_heads, head_dim)
    # The first launch compiles, outside the capture.
    first = helix_gqa_window_partial(*inputs, one_launch=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        partial, lse = helix_gqa_window_partial(*inputs, one_launch=True)
    graph.replay()
    assert torch.equal(partial, first[0]) and torch.equal(lse, first[1])
    flat_query.copy_(next_query)
    block_rows.copy_(next_rows)
    pool.copy_(next_pool)
    for held, new in zip(plan, next_plan):
        held.copy_(new)
    graph.replay()
    want, want_lse = kernel.dspark_helix_window_partial(
        next_query, next_pool, next_plan, next_rows, kv_heads, head_dim
    )
    assert not torch.equal(partial, first[0])
    assert torch.equal(partial, want) and torch.equal(lse, want_lse)


class _Logs:
    """Stands in for the drafter module's logger."""

    def __init__(self):
        self.infos, self.warnings = [], []

    def info(self, message):
        self.infos.append(message)

    def warning(self, message):
        self.warnings.append(message)


def _drafter(cell: dict, cp_rank: int, **cp_config) -> SimpleNamespace:
    """The attributes of a ``K31DSparkDraftModel`` that its one-launch methods read, for a cell."""
    return SimpleNamespace(
        _helix_mapping=SimpleNamespace(cp_size=cell["cp"], cp_rank=cp_rank),
        _helix_exchange_mapping=SimpleNamespace(cp_config=cp_config),
        _window=cell["window"],
        _num_heads=cell["kv_heads"] * cell["group"],
        num_kv_heads=cell["kv_heads"],
        head_dim=cell["head_dim"],
        block_size=cell["block"],
        _helix_one_launch=True,
        _helix_one_launch_warm=None,
        _helix_one_launch_reported=False,
    )


def _compiled_variants(forget: bool = False) -> int:
    """The variants of the kernel that Triton holds compiled in this process (its per-device kernel caches),
    after dropping them when ``forget``."""
    caches = kernel._dspark_helix_window_partial_kernel.device_caches
    if forget:
        caches.clear()
    return sum(len(cache[0]) for cache in caches.values())


@gpu
def test_the_drafter_compiles_the_kernel_at_load_for_every_decode_step(monkeypatch):
    """The compile at load is the one a decode step launches: Triton compiles by the launch's strides and row
    counts, which the plan's past rows set and the batch does not."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter

    logs = _Logs()
    monkeypatch.setattr(dspark_drafter, "logger", logs)
    cell = _CELLS["cp8-drafter"]
    kv_heads, head_dim = cell["kv_heads"], cell["head_dim"]
    drafter = _drafter(cell, cp_rank=3, tokens_per_block=cell["page"])
    # Whatever the tests before this one compiled is dropped, so the load's compile is the only one held.
    assert _compiled_variants(forget=True) == 0
    dspark_drafter.K31DSparkDraftModel._prewarm_helix_window_kernel(drafter, torch.device("cuda"))
    assert drafter._helix_one_launch_warm == (cell["block"], 256)
    assert len(logs.infos) == 1 and "compiled at load" in logs.infos[0]
    assert _compiled_variants() == 1
    for ctx in ((5000,), (0, 63, 5000), (2048,) * 8):
        _, (flat_query, block_rows, ranks) = helix_block_decode({**cell, "ctx": ctx}, 3, "cuda")
        pool, plan = ranks[3]
        if not drafter._helix_one_launch_reported:
            dspark_drafter.K31DSparkDraftModel._report_helix_one_launch(
                drafter, flat_query, pool, plan, block_rows
            )
        helix_gqa_window_partial(
            flat_query, pool, plan, block_rows, kv_heads, head_dim, one_launch=True
        )
    assert _compiled_variants() == 1, "a decode step compiled the kernel again"
    assert drafter._helix_one_launch and drafter._helix_one_launch_reported
    assert not logs.warnings and len(logs.infos) == 2
    assert "rank 3's window partial runs in one kernel launch" in logs.infos[1]
    assert "compiled at load" in logs.infos[1]


@pytest.mark.cpu_only
def test_inputs_the_kernel_does_not_take_keep_the_pytorch_partial():
    kv_heads, head_dim = _NARROW["kv_heads"], _NARROW["head_dim"]
    _, (flat_query, block_rows, ranks) = helix_block_decode(_NARROW, 7, "cpu")
    for pool, plan in ranks:
        inputs = (flat_query, pool, plan, block_rows, kv_heads, head_dim)
        assert not kernel.dspark_helix_window_partial_runs(*inputs)
        want, want_lse = helix_gqa_window_partial(*inputs)
        partial, lse = helix_gqa_window_partial(*inputs, one_launch=True)
        assert torch.equal(partial, want) and torch.equal(lse, want_lse)
        with pytest.raises(ValueError, match="contiguous BF16"):
            kernel.dspark_helix_window_partial(*inputs)


@pytest.mark.cpu_only
def test_past_rows_head_packing_and_the_switch(monkeypatch):
    # The helix8 deployment: 256 past rows per rank at every page size the family serves.
    for page in (32, 64, 128):
        assert helix_gqa_window_past_rows(2048, page, 8) == 256
    for cell in (_NARROW, *_CELLS.values()):
        _, (_, _, ranks) = helix_block_decode({**cell, "ctx": cell["ctx"][:2]}, 1, "cpu")
        past = helix_gqa_window_past_rows(cell["window"], cell["page"], cell["cp"])
        assert all(plan[0].shape[1] == past for _, plan in ranks)
    # The most query heads of a KV head whose block fits the 16 rows of a program.
    packing = kernel.dspark_helix_window_heads_per_program
    assert packing(96, 16, 5) == 3
    assert packing(96, 16, 4) == 3
    assert packing(96, 16, 8) == 2
    assert packing(96, 16, 16) == 1
    assert packing(32, 16, 5) == 2
    assert packing(16, 16, 5) == 1
    monkeypatch.delenv("TRTLLM_K31_DSPARK_HELIX_WINDOW_KERNEL", raising=False)
    assert kernel.dspark_helix_window_kernel_enabled()
    monkeypatch.setenv("TRTLLM_K31_DSPARK_HELIX_WINDOW_KERNEL", "0")
    assert not kernel.dspark_helix_window_kernel_enabled()


@pytest.mark.cpu_only
def test_the_drafter_takes_the_option_with_its_helix_exchange_only():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
        K31DSparkDraftModel,
    )

    config = SimpleNamespace(pretrained_config=SimpleNamespace(num_key_value_heads=16))
    with pytest.raises(ValueError, match="Helix exchange"):
        K31DSparkDraftModel(config, max_draft_len=5, window=2048, helix_one_launch_partial=True)


@pytest.mark.cpu_only
def test_the_drafter_says_when_the_kernel_is_not_compiled_at_load_or_does_not_run(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dspark_drafter

    logs = _Logs()
    monkeypatch.setattr(dspark_drafter, "logger", logs)
    # No page size in the exchange mapping's cp_config: nothing to size the compile by at load.
    drafter = _drafter(_NARROW, cp_rank=1)
    dspark_drafter.K31DSparkDraftModel._prewarm_helix_window_kernel(drafter, torch.device("cpu"))
    assert drafter._helix_one_launch_warm is None and drafter._helix_one_launch
    assert len(logs.infos) == 1 and "compiles at the first decode step" in logs.infos[0]
    # A decode the kernel does not take (here on the CPU): said once, and the PyTorch partial from then on.
    _, (flat_query, block_rows, ranks) = helix_block_decode(_NARROW, 7, "cpu")
    pool, plan = ranks[1]
    dspark_drafter.K31DSparkDraftModel._report_helix_one_launch(
        drafter, flat_query, pool, plan, block_rows
    )
    assert drafter._helix_one_launch_reported and not drafter._helix_one_launch
    assert len(logs.warnings) == 1 and "rank 1 keeps the PyTorch partial" in logs.warnings[0]

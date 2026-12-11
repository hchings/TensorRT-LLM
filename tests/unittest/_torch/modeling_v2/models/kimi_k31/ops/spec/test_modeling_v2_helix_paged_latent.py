# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the DFlash worker's Helix paged-latent entries (``ops/spec/helix_paged_latent.py``).

Under Helix context parallelism global page ``g`` is local page ``g // cp_size`` of rank ``g % cp_size``. Each CP rank
prepares a generation step over its own pages (``helix_paged_latent_prepare``): the context latents of the step go to
rank-local columns, the store flag is -1 on other ranks' positions, ``num_ctx`` is capped at
``capacity * cp_size - block_size``, and ``ctx_len`` / ``seq_lens_cuda`` advance in place.
``helix_store_context_latents`` then stores the flagged latents and leaves the -1 slots untouched.

The cells of both entries run against the entry's reference, byte for byte, in-place updates included.

With the unified draft cache's position offsets the preparation also moves them, in its one launch: a live slot's
offset takes what the ``max_ctx`` cap drops from its advanced length. The worker used to do that with device ops
ahead of the preparation; the tests hold the launch to those ops, byte for byte, and the worker to its two paths
(the Helix preparation gets the offsets, the engine's preparation still follows the device ops).
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import unified_draft_cache_worker
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_paged_latent import (
    helix_paged_latent_prepare,
    helix_store_context_latents,
)

__extra_import_path__ = ["../..", "../../../.."]
from _k31_utils import on_sm, sample_cells
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

pytestmark = on_sm(103, 107)

_MAX_BLOCKS = 4


def _generator(why: str) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(zlib.crc32(why.encode()) % 2**31)


def _prepare_inputs(
    gen, gens, cp_size, page_size, block_size, width, first_row=1, offsets=False
) -> dict:
    """One generation step of ``gens`` requests behind ``first_row`` context rows, as the worker hands it over: the
    first request's context crosses a page, the second request (if any) is a padding row on the dummy slot, the
    third (if any) runs past the context its rank's pages cover and past ``max_ctx``. ``offsets``: with the
    unified draft cache's position offsets of the slots (drawn last: the other inputs are the same without)."""
    rows = first_row + gens
    slots_total = gens + 3
    dummy = slots_total - 1

    def ints(lo, hi, shape, dtype):
        return torch.randint(lo, hi, shape, generator=gen, device="cuda", dtype=dtype)

    slots = torch.randperm(slots_total - 1, generator=gen, device="cuda")[:gens].to(torch.int32)
    cap_tokens = _MAX_BLOCKS * page_size * cp_size
    ctx_len = ints(0, cap_tokens + 2 * page_size, (slots_total,), torch.int64)
    ctx_len[slots[0]] = page_size - 2
    if gens > 1:
        slots[1] = dummy
    if gens > 2:
        ctx_len[slots[2]] = cap_tokens + page_size
    inputs = dict(
        num_accepted_tokens=ints(1, width + 1, (rows,), torch.int32),
        accepted_tokens=ints(0, 163840, (rows, width), torch.int32),
        slots=slots,
        ctx_len=ctx_len,
        base_pages=ints(0, 3, (slots_total,), torch.int64),
        block_counts=ints(1, _MAX_BLOCKS + 1, (rows,), torch.int64),
        block_tables=ints(0, 4096, (rows, _MAX_BLOCKS), torch.int32),
        seq_lens_cuda=ints(1, 100000, (rows,), torch.int32),
        first_row=first_row,
        dummy_slot=dummy,
        max_ctx=cap_tokens + page_size // 2,
        page_size=page_size,
        block_size=block_size,
        width=width,
        cp_size=cp_size,
    )
    if offsets:
        inputs["position_offset"] = ints(0, 100000, (slots_total,), torch.int64)
    return inputs


def _clone(inputs: dict) -> dict:
    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _assert_prepare_matches(inputs: dict, cp_rank: int) -> None:
    """The entry and its reference on copies of ``inputs``: every output and the in-place updates, byte for byte."""
    ours, ref = _clone(inputs), _clone(inputs)
    out = helix_paged_latent_prepare(**ours, cp_rank=cp_rank)
    want = helix_paged_latent_prepare.reference(**ref, cp_rank=cp_rank)
    for field in out._fields:
        a, b = getattr(out, field), getattr(want, field)
        assert a.dtype == b.dtype and a.shape == b.shape, (
            field,
            a.dtype,
            b.dtype,
            a.shape,
            b.shape,
        )
        assert torch.equal(_bytes(a), _bytes(b)), field
    assert torch.equal(ours["ctx_len"], ref["ctx_len"]), "ctx_len"
    assert torch.equal(ours["seq_lens_cuda"], ref["seq_lens_cuda"]), "seq_lens_cuda"
    if "position_offset" in inputs:
        assert torch.equal(ours["position_offset"], ref["position_offset"]), "position_offset"


def _store_inputs(gen, cp_size, tokens, layers, head_dim, dtype, page_size=64, pages=64):
    """Latents and pools for ``tokens`` distinct destinations, flags 1 / 0 on this rank and -1 on the others."""
    latent = torch.randn((tokens, layers, head_dim), generator=gen, device="cuda").to(dtype)
    pools = [
        torch.randn((pages, 1, 1, page_size, head_dim), generator=gen, device="cuda").to(dtype)
        for _ in range(layers)
    ]
    dest = torch.randperm(pages * page_size, generator=gen, device="cuda")[:tokens]
    flag = torch.randint(0, 2, (tokens,), generator=gen, device="cuda", dtype=torch.int8)
    elsewhere = torch.randint(0, cp_size, (tokens,), generator=gen, device="cuda") != 0
    mask = torch.where(elsewhere, torch.full_like(flag, -1), flag)
    return latent, pools, dest // page_size, dest % page_size, mask


def _store(fn, latent, pools, pages, offsets, mask) -> list:
    pools = [p.clone() for p in pools]
    ptrs = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device="cuda")
    fn(latent, pools, ptrs, pages, offsets, mask)
    return pools


PREPARE_CELLS = sample_cells(helix_paged_latent_prepare.CELLS)[:2]


@pytest.mark.parametrize(
    "cell",
    PREPARE_CELLS,
    ids=[c.why[:48] for c in PREPARE_CELLS],
)
def test_prepare_cells(cell, certifying):  # noqa: F811 — pytest resolves the fixture by this name
    certifying(helix_paged_latent_prepare)
    spec = dict(cell.spec)
    cp_rank = spec.pop("cp_rank")
    inputs = _prepare_inputs(_generator(cell.why), **spec)
    _assert_prepare_matches(inputs, cp_rank)


@pytest.mark.parametrize(
    "cell",
    PREPARE_CELLS,
    ids=[c.why[:48] for c in PREPARE_CELLS],
)
def test_prepare_cells_with_position_offsets(cell, certifying):  # noqa: F811 — the fixture by this name
    certifying(helix_paged_latent_prepare)
    spec = dict(cell.spec)
    cp_rank = spec.pop("cp_rank")
    inputs = _prepare_inputs(_generator(cell.why), **spec, offsets=True)
    _assert_prepare_matches(inputs, cp_rank)


def _capped_inputs(cp_size: int) -> tuple:
    """A step of four requests around the ``max_ctx`` cap, with position offsets: the first one accepted token short
    of the cap, the second a padding row on the dummy slot (whose length is at the cap), the third at the cap, the
    fourth far below it. Returns the inputs and what each request's slot offset must move by."""
    inputs = _prepare_inputs(
        _generator(f"capped CP{cp_size}"),
        gens=4,
        cp_size=cp_size,
        page_size=64,
        block_size=5,
        width=5,
        offsets=True,
    )
    slots, ctx_len, max_ctx = inputs["slots"].long(), inputs["ctx_len"], inputs["max_ctx"]
    first_row = inputs["first_row"]
    accepted = torch.tensor([3, 4, 2, 5], dtype=torch.int32, device="cuda")
    inputs["num_accepted_tokens"][first_row : first_row + 4] = accepted
    ctx_len[slots[0]] = max_ctx - 1
    ctx_len[inputs["dummy_slot"]] = max_ctx
    ctx_len[slots[2]] = max_ctx
    ctx_len[slots[3]] = max_ctx - 500
    return inputs, [3 - 1, 0, 2, 0]


@pytest.mark.parametrize("cp_size", [2, 8])
def test_the_launch_moves_the_position_offsets_as_the_device_ops_ahead_of_it_did(cp_size):
    inputs, moves = _capped_inputs(cp_size)
    cp_rank = cp_size - 1
    first_row, gens = inputs["first_row"], inputs["slots"].shape[0]

    # Before: the worker's device ops on the slots' offsets, then the preparation without the offsets.
    before = _clone(inputs)
    want_offsets = before.pop("position_offset")
    rows = slice(first_row, first_row + gens)
    slots = before["slots"].long()
    dropped = before["ctx_len"][slots] + before["num_accepted_tokens"][rows] - before["max_ctx"]
    dropped = torch.where(slots == before["dummy_slot"], 0, dropped.clamp_min(0))
    want_offsets.index_add_(0, slots, dropped)
    want = helix_paged_latent_prepare(**before, cp_rank=cp_rank)

    ours = _clone(inputs)
    out = helix_paged_latent_prepare(**ours, cp_rank=cp_rank)

    for field in out._fields:
        a, b = getattr(out, field), getattr(want, field)
        assert a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b)), field
    assert torch.equal(ours["ctx_len"], before["ctx_len"]), "ctx_len"
    assert torch.equal(ours["seq_lens_cuda"], before["seq_lens_cuda"]), "seq_lens_cuda"
    assert ours["position_offset"].dtype == torch.int64
    assert torch.equal(ours["position_offset"], want_offsets)
    # The step really crosses the cap: the offsets moved by what the cap dropped, the dummy slot's and the
    # slots of no request stayed.
    moved = ours["position_offset"] - inputs["position_offset"]
    assert moved[slots].tolist() == moves
    assert int(moved.sum()) == sum(moves)


class _Stop(Exception):
    pass


class _EngineWorker:
    """In place of the engine's DFlash worker: its preparation records the offsets and lengths it finds."""

    def _prepare_paged_latent_gen_inputs(self, *args):
        self.engine_found = (args, self._ctx_position_offset.clone(), self._ctx_len.clone())
        return "engine"


class _Worker(unified_draft_cache_worker.UnifiedDraftCacheWorkerMixin, _EngineWorker):
    pass


def _worker(inputs: dict, *, unified: bool, helix: bool) -> tuple:
    """A worker over ``inputs`` and its call's arguments: one context row, then the generation rows."""
    worker = _Worker.__new__(_Worker)
    worker._ctx_kv_manager = SimpleNamespace(has_standalone_draft_cache=unified)
    worker._helix_mapping = SimpleNamespace(cp_size=inputs["cp_size"], cp_rank=1) if helix else None
    worker._ctx_page_size = inputs["page_size"]
    worker._draft_tokens_per_req = inputs["width"]
    worker._compute_block_size = inputs["block_size"]
    worker._dummy_slot = inputs["dummy_slot"]
    worker._max_ctx = inputs["max_ctx"]
    worker._ctx_len = inputs["ctx_len"]
    worker._ctx_base_pages = inputs["base_pages"]
    worker._ctx_block_counts = inputs["block_counts"]
    worker._ctx_block_tables = inputs["block_tables"]
    worker._ctx_position_offset = inputs["position_offset"]
    first_row, gens = inputs["first_row"], inputs["slots"].shape[0]
    batch_to_slot = torch.zeros(first_row + gens, dtype=torch.long, device="cuda")
    batch_to_slot[first_row:] = inputs["slots"]
    worker._batch_to_slot_buffer = SimpleNamespace(tensor=batch_to_slot)
    attn_metadata = SimpleNamespace(
        num_contexts=first_row, num_seqs=first_row + gens, _seq_lens_cuda=inputs["seq_lens_cuda"]
    )
    args = (inputs["accepted_tokens"], inputs["num_accepted_tokens"], attn_metadata)
    return worker, args + (None, None, 0, 0, None)


@pytest.mark.parametrize("unified", [True, False], ids=["unified", "private"])
def test_the_helix_preparation_gets_the_position_offsets(monkeypatch, unified):
    inputs, _ = _capped_inputs(2)
    worker, args = _worker(inputs, unified=unified, helix=True)
    offsets = inputs["position_offset"].clone()
    found = []

    def prepare(*call):
        found.append((call, worker._ctx_position_offset.clone()))
        raise _Stop

    monkeypatch.setattr(unified_draft_cache_worker, "helix_paged_latent_prepare", prepare)
    with pytest.raises(_Stop):
        worker._prepare_paged_latent_gen_inputs(*args)

    ((call, offsets_at_call),) = found
    # No device op moved the offsets ahead of the launch, which gets them only with a unified draft cache.
    assert torch.equal(offsets_at_call, offsets)
    assert call[3] is worker._ctx_len and call[14:16] == (2, 1)
    assert len(call) == 17
    assert (call[16] is worker._ctx_position_offset) if unified else (call[16] is None)


@pytest.mark.parametrize("unified", [True, False], ids=["unified", "private"])
def test_the_engine_preparation_still_follows_the_device_ops(unified):
    inputs, moves = _capped_inputs(2)
    worker, args = _worker(inputs, unified=unified, helix=False)
    offsets, lengths = inputs["position_offset"].clone(), inputs["ctx_len"].clone()

    assert worker._prepare_paged_latent_gen_inputs(*args) == "engine"

    found_args, found_offsets, found_lengths = worker.engine_found
    assert all(a is b for a, b in zip(found_args, args)) and len(found_args) == len(args)
    assert torch.equal(found_lengths, lengths)
    moved = found_offsets - offsets
    slots = inputs["slots"].long()
    assert moved[slots].tolist() == (moves if unified else [0, 0, 0, 0])
    assert int(moved.sum()) == (sum(moves) if unified else 0)


STORE_CELLS = sample_cells(helix_store_context_latents.CELLS)[:2]


@pytest.mark.parametrize(
    "cell",
    STORE_CELLS,
    ids=[c.why[:48] for c in STORE_CELLS],
)
def test_store_cells(cell, certifying):  # noqa: F811 — pytest resolves the fixture by this name
    certifying(helix_store_context_latents)
    args = _store_inputs(_generator(cell.why), **cell.spec)
    ours = _store(helix_store_context_latents, *args)
    want = _store(helix_store_context_latents.reference, *args)
    for layer, (a, b) in enumerate(zip(ours, want)):
        assert torch.equal(_bytes(a), _bytes(b)), f"layer {layer}"

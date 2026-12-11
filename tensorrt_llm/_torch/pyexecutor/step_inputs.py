# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack a decode step's small per-step input copies into one upload and one scatter launch.

Between two decode-graph replays, the next step's metadata reaches the device as a chain of tiny copies (positions,
KV lengths, cache slots, and the graph runner's static-input copies). Each is a separate operation on the stream the
next graph waits for, so the GPU idles for the whole chain.

While a pack is open (``begin`` ... ``flush``), ``copy_(dst, src)`` records a host-to-device copy by snapshotting the
host bytes into a pinned staging buffer, and a device-to-device copy as a (dst, src) descriptor. ``flush`` issues one
host-to-device copy of [descriptors | data] into a device staging buffer and one ``trtllm::step_inputs_scatter``
launch, which writes every staged host copy and then every device copy (in that order, so a device copy may read a
destination a host copy just filled). With no pack open, ``copy_`` is ``dst.copy_(src, non_blocking=True)``.

Each engine that armed ``RuntimeHooks.pack_step_inputs`` owns one ``StepInputPack`` (on its device) and makes it the
active pack for its forward (``active``); the module functions act on the active pack of the calling context, so
executors on other threads or devices never share one. The engine opens it only when the step will reach the flush (a
replay of an already captured graph). Route a copy through ``copy_`` only when no device work reads or writes its
destination between the copy site and the flush: the pack moves the copy to the flush point. A copy that cannot be
packed (non-contiguous, device-side dtype change) flushes the pack first and then runs as a plain copy, which keeps
the original order. A pack holds every tensor it staged until it is issued, so a temporary source outlives its copy.

With ``parallel_scatter`` (``RuntimeHooks.pack_parallel_scatter``) a pack of host copies only, whose destinations do
not overlap, is issued with one program per copy (``_parallel_scatter_kernel``) instead of the serial scatter: the same
bytes land in the same places, and with no overlap their order cannot matter. Any other pack takes the serial scatter.

With ``in_graph`` (``RuntimeHooks.pack_in_graph``, on top of ``parallel_scatter``) the issue itself moves into the
replayed graph: a graph captured with ``capture_prologue`` starts by copying a fixed pinned window (``ghost``) to the
device staging buffer, records ``ghost_free``, and runs the parallel scatter with the copy counts read from the staged
header (one program per descriptor slot; the slots past the counts write nothing). ``flush(in_graph=True)`` before
such a replay then only fills the window on the host, after ``ghost_free`` shows the previous replay has copied it: no
operation is left between the graphs. A pack that does not fit the window or is not order-free is issued eagerly as
before, with a zero-count window so the graph's prologue writes nothing.

With ``early_copy`` (``RuntimeHooks.pack_early_copy``, on top of ``in_graph``) the window reaches the device before the
replay: ``flush(in_graph=True)`` fills the pinned window and enqueues its upload on a side copy stream, into a device
buffer of the prologue's own (``gdev``), while the previous graph may still run. The prologue then waits for that upload
(``staged_ready``) and scatters device to device; it zeroes the window's header after the scatter and records
``prologue_done``, which the next upload waits for before it overwrites ``gdev``. The next fill of the pinned window
waits for ``ghost_free``, which the upload records once it has read the window.

With ``step_epoch`` (``RuntimeHooks.pack_step_epoch``, on top of ``in_graph``) the pack keeps one int64 device counter,
``StepInputPack.epoch`` (``step_epoch()`` for the active pack), which the prologue's first scatter launch increments
once per replay (program 0, before any other kernel of the graph runs). It is never reset: it starts at 0, advances once
when the prologue kernel is compiled and then once per replay of any graph with the prologue, with or without a new pack
to scatter, and not on an eager forward. A kernel later in the graph reads it after its programmatic-dependent-launch
wait, so per-step device flags can be tagged with it instead of being cleared between steps.

With ``prologue_op`` (``RuntimeHooks.pack_prologue_op``, on top of ``early_copy``) the prologue is the model's one
launch, ``prologue_op(gdev, epoch, MAX_DESC)``, in place of the two scatter launches and the header fill: it writes the
same bytes, zeroes the same header and increments the epoch the same once per replay (and once at warm-up).

A pack issued after input preparation (``issue_after_prepare``, a model's own pack) also takes the uploads routed
through ``copy_metadata_`` and ``index_copy_metadata_``. Device work of the input preparation that reads or writes
one of its staged destinations calls ``flush_metadata`` first, which issues what the pack holds and keeps it open.

Check mode (``TLLM_DEVICE_COPY_CHECK=1`` or ``TLLM_DEBUG_MODE=1``, the switch of ``device_copy``) covers part of that
contract on such a pack, at the cost of a device synchronization per issue. It does these three things and no more:

* Every staged host copy's destination is filled with a poison byte at the call. Device work that reads it ahead of
  the issue then computes on garbage. Nothing raises for that: it shows only where the outputs are compared.
* A destination that no longer holds the poison when the pack is issued was written by device work between the call
  and the issue, and that raises. A writer that stores the poison byte itself is not seen.
* A reader that names what it reads with ``expect_issued`` raises while a staged host copy into it is pending. Only
  the sites that call it are covered (the DSA indexer's expanded schedule).

Staged device-to-device copies are not poisoned, and the values that land are never compared with their sources:
the byte-for-byte tests of the converted sites do that. The stock pack and an engine with no pack are not checked.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Callable, Iterator, Optional, Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.pyexecutor.device_copy import CHECK_ENV, CHECK_MODE
from tensorrt_llm._utils import prefer_pinned

# Byte written into a staged host copy's destination in check mode (the byte ``device_copy`` writes).
_POISON = 0xA5


# One compiled variant for every descriptor offset: specializing ``first`` (== 1, divisible by 16) would compile a
# new kernel when a step's pack first holds a new number of copies, after the warm-up.
@triton.jit(do_not_specialize=["first"])
def _parallel_scatter_kernel(
    stage_u8, stage_i64, first, DEVICE_SRC: tl.constexpr, BLOCK: tl.constexpr
):
    """Program i writes copy ``first + i`` ([dst, src, bytes] descriptors after the 2-word header). ``src`` is an offset
    into the staged buffer for a host copy, a device address for a device copy (``DEVICE_SRC``)."""
    d = 2 + 3 * (first + tl.program_id(0))
    dst = tl.load(stage_i64 + d).to(tl.pointer_type(tl.uint8))
    src_word = tl.load(stage_i64 + d + 1)
    if DEVICE_SRC:
        src = src_word.to(tl.pointer_type(tl.uint8))
    else:
        src = stage_u8 + src_word
    nbytes = tl.load(stage_i64 + d + 2)
    for start in range(0, nbytes, BLOCK):
        o = start + tl.arange(0, BLOCK)
        tl.store(dst + o, tl.load(src + o, mask=o < nbytes), mask=o < nbytes)


@triton.jit
def _graph_scatter_kernel(
    stage_u8,
    stage_i64,
    epoch,
    DEVICE_SRC: tl.constexpr,
    BLOCK: tl.constexpr,
    BUMP_EPOCH: tl.constexpr,
):
    """Descriptor slot i of the host copies (``DEVICE_SRC`` False) or of the device copies, with the counts read from
    the staged header; a slot past its count writes nothing. ``BUMP_EPOCH``: program 0 also increments ``epoch[0]``."""
    i = tl.program_id(0)
    if BUMP_EPOCH:
        if i == 0:
            tl.store(epoch, tl.load(epoch) + 1)
    num_h2d = tl.load(stage_i64)
    if DEVICE_SRC:
        count = tl.load(stage_i64 + 1)
        d = 2 + 3 * (num_h2d + i)
    else:
        count = num_h2d
        d = 2 + 3 * i
    if i < count:
        dst = tl.load(stage_i64 + d).to(tl.pointer_type(tl.uint8))
        src_word = tl.load(stage_i64 + d + 1)
        if DEVICE_SRC:
            src = src_word.to(tl.pointer_type(tl.uint8))
        else:
            src = stage_u8 + src_word
        nbytes = tl.load(stage_i64 + d + 2)
        for start in range(0, nbytes, BLOCK):
            o = start + tl.arange(0, BLOCK)
            tl.store(dst + o, tl.load(src + o, mask=o < nbytes), mask=o < nbytes)


def _disjoint(ranges: list[tuple[int, int]]) -> bool:
    """Whether the [start, start + bytes) ranges are pairwise disjoint."""
    end = -1
    for start, nbytes in sorted(ranges):
        if start < end:
            return False
        end = start + nbytes
    return True


def _byte_range(t: torch.Tensor) -> tuple[int, int]:
    """[first, last + 1) device bytes ``t`` covers."""
    if t.numel() == 0:
        return (t.data_ptr(), t.data_ptr())
    if t.is_contiguous():
        return (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride())) + 1
    return (t.data_ptr(), t.data_ptr() + span * t.element_size())


def _parallel_ok(h2d: list[tuple[int, int, int]], d2d: list[tuple[int, int, int]]) -> bool:
    """Whether issuing the host copies in parallel and then the device copies in parallel writes what the serial
    scatter (every copy in order) writes: the host copies' destinations are disjoint, and the device copies'
    destinations are disjoint and none of them is a device copy's source (a host copy may still feed a device copy,
    as the launches run in order)."""
    if not _disjoint([(dst, n) for dst, _, n in h2d]):
        return False
    if not d2d:
        return True
    dsts = [(dst, n) for dst, _, n in d2d]
    if not _disjoint(dsts):
        return False
    return all(_disjoint(dsts + [(src, n)]) for _, src, n in d2d)


@torch.library.register_fake("trtllm::step_inputs_scatter")
def _step_inputs_scatter_fake(stage: torch.Tensor) -> None:
    # Writes the staged rows into their destinations; returns nothing.
    return None


class StepInputPack:
    """One engine's pack of deferred step-input copies (see the module docstring)."""

    CAPACITY = 1 << 16
    MAX_DESC = 256
    # Pinned staging buffers in rotation: a forced flush reopens the pack without waiting on the upload just issued.
    RING = 4
    HEADER_BYTES = 16
    DESC_BYTES = 24
    ALIGN = 16
    # The pinned window a graph's prologue copies (in_graph): the header, the descriptors and up to ~10 KB of data.
    GRAPH_WINDOW = 1 << 14
    # A model's own pack (RuntimeHooks.step_input_pack_factory) may set this on its class; the stock pack keeps it
    # off. The engine then issues the pack right after the step's input preparation, before it records the
    # input-copy event, instead of at the graph replay, and the uploads routed through ``copy_metadata_`` join it.
    issue_after_prepare = False

    def __init__(
        self,
        device: torch.device,
        parallel_scatter: bool = False,
        in_graph: bool = False,
        early_copy: bool = False,
        step_epoch: bool = False,
        prologue_op: Optional[Callable[[torch.Tensor, Optional[torch.Tensor], int], None]] = None,
        cpp_scatter: bool = False,
    ) -> None:
        self.parallel_scatter = parallel_scatter
        # No Triton launch: every eager flush takes the native serial scatter, and the in-graph prologue runs only as
        # the model's prologue_op (without one the pack is issued eagerly before the replay).
        self.cpp_scatter = cpp_scatter
        self.in_graph = in_graph and parallel_scatter
        self.early_copy = early_copy and self.in_graph
        # The model's one-launch prologue (see the module docstring); None: the scatter launches and the header fill.
        self.prologue_op = prologue_op if self.early_copy else None
        if cpp_scatter and self.prologue_op is None:
            self.in_graph = self.early_copy = False
        # The step epoch (see the module docstring); None without step_epoch.
        self.epoch: Optional[torch.Tensor] = (
            torch.zeros(1, dtype=torch.int64, device=device)
            if step_epoch and self.in_graph
            else None
        )
        if self.early_copy:
            # The prologue's own device window: an eager flush (self.dev) can never leave a header in it.
            self.gdev = torch.zeros(self.GRAPH_WINDOW, dtype=torch.uint8, device=device)
            self.copy_stream = torch.cuda.Stream(device=device)
            # Recorded by the side upload once it landed (the prologue waits on it) ...
            self.staged_ready = torch.cuda.Event(external=True)
            # ... and by every replayed prologue after its scatter (the next upload waits on it).
            self.prologue_done = torch.cuda.Event(external=True)
            # A CUDA event is created on its first record, and a wait on one never created is skipped: a capture
            # would then leave the prologue's wait out of the graph. Create both now.
            self.staged_ready.record(self.copy_stream)
            self.prologue_done.record(self.copy_stream)
        if self.in_graph:
            self.ghost = torch.zeros(
                self.GRAPH_WINDOW, dtype=torch.uint8, pin_memory=prefer_pinned()
            )
            # Recorded by every replayed prologue right after it copied the window (an event node).
            self.ghost_free = torch.cuda.Event(external=True)
        self.host = [
            torch.empty(self.CAPACITY, dtype=torch.uint8, pin_memory=prefer_pinned())
            for _ in range(self.RING)
        ]
        self.events: list[Optional[torch.cuda.Event]] = [None] * self.RING
        self.dev = torch.empty(self.CAPACITY, dtype=torch.uint8, device=device)
        self.data_start = self.HEADER_BYTES + self.DESC_BYTES * self.MAX_DESC
        self.parity = 0
        self.open = False
        self.h2d: list[tuple[int, int, int]] = []
        self.d2d: list[tuple[int, int, int]] = []
        # Every tensor a staged copy reads or writes, kept alive until the pack is issued.
        self.staged: list[torch.Tensor] = []
        self._graph_staged: list[torch.Tensor] = []
        self.used = self.data_start
        # Check mode (see the module docstring), only for a pack issued after input preparation; the destinations
        # poisoned since the last issue.
        self.check = CHECK_MODE and self.issue_after_prepare
        self.poisoned: list[torch.Tensor] = []
        if parallel_scatter:
            if not cpp_scatter:
                self._warm_up(device)
            if self.in_graph:
                self._warm_up_graph_kernel()

    def _warm_up(self, device: torch.device) -> None:
        """Compile the parallel scatter now, not on a serving step's flush."""
        dst = torch.zeros(8, dtype=torch.int32, device=device)
        self.begin()
        self.stage(dst[:4], torch.arange(4, dtype=torch.int32))
        self.stage(dst[4:], dst[:4])
        self.flush()
        torch.cuda.synchronize(device)

    def _warm_up_graph_kernel(self) -> None:
        """Compile the prologue's scatter now (a zero-count header: it writes nothing)."""
        self.dev[: self.HEADER_BYTES].zero_()
        if self.prologue_op is not None:
            # The window it is captured with; its header is zero until the first upload.
            self.prologue_op(self.gdev, self.epoch, self.MAX_DESC)
        else:
            self._launch_graph_scatter(self.dev)
        torch.cuda.synchronize(self.dev.device)

    def _launch_graph_scatter(self, window: torch.Tensor) -> None:
        stage_i64 = window.view(torch.int64)
        for device_src in (False, True):
            bump = self.epoch is not None and not device_src
            _graph_scatter_kernel[(self.MAX_DESC,)](
                window,
                stage_i64,
                self.epoch if bump else stage_i64,
                DEVICE_SRC=device_src,
                BLOCK=256,
                BUMP_EPOCH=bump,
                num_warps=1,
            )

    def capture_prologue(self) -> bool:
        """Inside a graph capture: the prologue that issues the window ``flush(in_graph=True)`` fills (see the module
        docstring). Returns whether the graph has it."""
        if not self.in_graph:
            return False
        if self.early_copy:
            torch.cuda.current_stream().wait_event(self.staged_ready)
            if self.prologue_op is not None:
                self.prologue_op(self.gdev, self.epoch, self.MAX_DESC)
            else:
                self._launch_graph_scatter(self.gdev)
                # Consumed: a replay with no new upload scatters nothing.
                self.gdev[: self.HEADER_BYTES].zero_()
            self.prologue_done.record()
            return True
        self.dev[: self.GRAPH_WINDOW].copy_(self.ghost, non_blocking=True)
        self.ghost_free.record()
        self._launch_graph_scatter(self.dev)
        return True

    def _upload_window(self, nbytes: int) -> None:
        """early_copy: upload the filled pinned window into gdev on the side stream, once the last replayed prologue
        has consumed gdev; the window is fully written on the host before this is enqueued."""
        stream = self.copy_stream
        stream.wait_event(self.prologue_done)
        with torch.cuda.stream(stream):
            self.gdev[:nbytes].copy_(self.ghost[:nbytes], non_blocking=True)
        self.ghost_free.record(stream)
        self.staged_ready.record(stream)

    def _ghost_writable(self) -> None:
        # The last replayed prologue has copied the window (a no-op before the first replay).
        self.ghost_free.synchronize()

    def quiesce_graph_window(self) -> None:
        """Before replaying a graph with the prologue without a flush: a zero-count window, so it writes nothing."""
        if self.in_graph and self.ghost[: self.HEADER_BYTES].any():
            self._ghost_writable()
            self.ghost[: self.HEADER_BYTES].zero_()
            if self.early_copy:
                # A window uploaded but never replayed would still sit in gdev: overwrite its header.
                self._upload_window(self.HEADER_BYTES)

    def begin(self) -> None:
        if self.open:
            self.flush()
        event = self.events[self.parity]
        if event is not None:
            # The upload that last read this pinned buffer has run.
            event.synchronize()
        self._clear()
        self.open = True

    def _clear(self) -> None:
        self.h2d.clear()
        self.d2d.clear()
        self.staged.clear()
        self.poisoned.clear()
        self.used = self.data_start

    def stage(self, dst: torch.Tensor, src: torch.Tensor) -> bool:
        if not dst.is_cuda or dst.numel() != src.numel():
            return False
        nbytes = dst.numel() * dst.element_size()
        if src.device.type == "cpu":
            # A contiguous destination is one descriptor; a 2-D slice with contiguous rows (a page table's leading
            # rows and columns) is one per row.
            if dst.is_contiguous():
                rows, row_bytes, row_stride = 1, nbytes, 0
            elif dst.dim() == 2 and dst.stride(1) == 1:
                rows = dst.shape[0]
                row_bytes = dst.shape[1] * dst.element_size()
                row_stride = dst.stride(0) * dst.element_size()
            else:
                return False
            offset = (self.used + self.ALIGN - 1) // self.ALIGN * self.ALIGN
            if (
                offset + nbytes > self.CAPACITY
                or len(self.h2d) + len(self.d2d) + rows > self.MAX_DESC
            ):
                return False
            # A dtype change converts on the host, as copy_ would on the device.
            src = src.to(dst.dtype).contiguous()
            self.host[self.parity][offset : offset + nbytes].copy_(src.view(-1).view(torch.uint8))
            base = dst.data_ptr()
            for row in range(rows):
                self.h2d.append((base + row * row_stride, offset + row * row_bytes, row_bytes))
            self.staged.append(dst)
            self.used = offset + nbytes
            if self.check:
                self._poison(dst)
            return True
        if len(self.h2d) + len(self.d2d) >= self.MAX_DESC:
            return False
        if src.is_cuda and src.dtype == dst.dtype and src.is_contiguous() and dst.is_contiguous():
            self.d2d.append((dst.data_ptr(), src.data_ptr(), nbytes))
            self.staged += (dst, src)
            return True
        return False

    def stage_index_copy(
        self, dst: torch.Tensor, slots: Sequence[int], values: torch.Tensor
    ) -> bool:
        """Stage ``dst.index_copy_(0, slots, values)`` for distinct ``slots`` of a contiguous 1-D device ``dst`` and
        host ``values`` (one per slot) as one host copy per slot; False (nothing staged) when it cannot take them."""
        count = len(slots)
        if (
            not dst.is_cuda
            or dst.dim() != 1
            or not dst.is_contiguous()
            or values.device.type != "cpu"
            or values.numel() != count
        ):
            return False
        size = dst.element_size()
        offset = (self.used + self.ALIGN - 1) // self.ALIGN * self.ALIGN
        if (
            offset + count * size > self.CAPACITY
            or len(self.h2d) + len(self.d2d) + count > self.MAX_DESC
        ):
            return False
        if count == 0:
            return True
        src = values.to(dst.dtype).contiguous()
        self.host[self.parity][offset : offset + count * size].copy_(src.view(-1).view(torch.uint8))
        base = dst.data_ptr()
        for i, slot in enumerate(slots):
            self.h2d.append((base + int(slot) * size, offset + i * size, size))
            if self.check:
                self._poison(dst[int(slot) : int(slot) + 1])
        self.staged.append(dst)
        self.used = offset + count * size
        return True

    def _poison(self, dst: torch.Tensor) -> None:
        dst.view(torch.uint8).fill_(_POISON)
        self.poisoned.append(dst)

    def pending(self, t: torch.Tensor) -> bool:
        """Check mode: whether a staged, not yet issued host copy writes any byte of ``t``."""
        lo, hi = _byte_range(t)
        return any(lo < end and start < hi for start, end in map(_byte_range, self.poisoned))

    def _verify(self) -> None:
        """Check mode: no device work wrote a staged host copy's destination between its call and this issue."""
        for dst in self.poisoned:
            if not bool(dst.view(torch.uint8).eq(_POISON).all()):
                raise RuntimeError(
                    f"{CHECK_ENV}: a destination of a packed step-input copy ({tuple(dst.shape)} {dst.dtype}) was "
                    "written between the copy and the pack's issue; that writer needs flush_metadata() before it, "
                    "or the copy must not join the pack"
                )

    def flush(self, in_graph: bool = False) -> None:
        """Issue the pack. ``in_graph``: the next replay is of a graph captured with ``capture_prologue``."""
        if not self.open:
            if in_graph:
                self.quiesce_graph_window()
            return
        self.open = False
        if in_graph and self.in_graph:
            if self._fill_graph_window():
                if self.early_copy:
                    self._upload_window(self.used)
                self._graph_staged.extend(self.staged)
                self._clear()
                return
            self.quiesce_graph_window()
        if not self.h2d and not self.d2d:
            return
        if self.check:
            self._verify()
        host = self.host[self.parity]
        desc = [len(self.h2d), len(self.d2d)] + [
            value for copy in self.h2d + self.d2d for value in copy
        ]
        host[: 8 * len(desc)].view(torch.int64).copy_(torch.tensor(desc, dtype=torch.int64))
        # Descriptors and data in one upload; the gap between them is unused padding.
        self.dev[: self.used].copy_(host[: self.used], non_blocking=True)
        if self.parallel_scatter and not self.cpp_scatter and _parallel_ok(self.h2d, self.d2d):
            stage_i64 = self.dev.view(torch.int64)
            if self.h2d:
                _parallel_scatter_kernel[(len(self.h2d),)](
                    self.dev, stage_i64, 0, DEVICE_SRC=False, BLOCK=256, num_warps=2
                )
            if self.d2d:
                _parallel_scatter_kernel[(len(self.d2d),)](
                    self.dev, stage_i64, len(self.h2d), DEVICE_SRC=True, BLOCK=256, num_warps=2
                )
        else:
            torch.ops.trtllm.step_inputs_scatter(self.dev)
        event = self.events[self.parity]
        if event is None:
            event = self.events[self.parity] = torch.cuda.Event()
        event.record()
        self.parity = (self.parity + 1) % self.RING
        self._release_after_submission(self.staged)
        self._clear()

    def _release_after_submission(self, tensors: list[torch.Tensor]) -> None:
        if tensors:
            stream = torch.cuda.current_stream(self.dev.device)
            for tensor in tensors:
                tensor.record_stream(stream)
            tensors.clear()

    def on_graph_replay(self) -> None:
        """Release window operands after the graph reading their addresses has been queued."""
        self._release_after_submission(self._graph_staged)

    def _fill_graph_window(self) -> bool:
        """Write the pack into the pinned window the replay's prologue issues; False when it does not fit or is not
        order-free (the caller issues it eagerly)."""
        if self.used > self.GRAPH_WINDOW or not _parallel_ok(self.h2d, self.d2d):
            return False
        desc = [len(self.h2d), len(self.d2d)] + [
            value for copy in self.h2d + self.d2d for value in copy
        ]
        self._ghost_writable()
        host = self.host[self.parity]
        self.ghost[: self.used].copy_(host[: self.used])
        self.ghost[: 8 * len(desc)].view(torch.int64).copy_(torch.tensor(desc, dtype=torch.int64))
        return True

    def discard(self) -> None:
        """Close the pack without issuing it (its step failed)."""
        # Check mode: the destination of a dropped host copy keeps the poison byte, since the copy never lands. A
        # drafter slot whose request left in the failed step then holds the poison until a request binds the slot,
        # which writes it; until then the slot belongs to no request. (The slots of the step's own requests are
        # written when those requests leave.)
        self.open = False
        self._clear()


_active: ContextVar[Optional[StepInputPack]] = ContextVar("trtllm_step_input_pack", default=None)


@contextlib.contextmanager
def active(pack: Optional[StepInputPack]) -> Iterator[None]:
    """Make ``pack`` the calling context's pack (None: no packing) for the duration."""
    token = _active.set(pack)
    try:
        yield
    finally:
        _active.reset(token)


def begin() -> None:
    """Open the active pack for the coming copies. Call only when the step will reach ``flush``."""
    pack = _active.get()
    if pack is not None:
        pack.begin()


def is_active(pack: StepInputPack) -> bool:
    """Whether ``pack`` is the calling context's pack."""
    return _active.get() is pack


def is_open() -> bool:
    pack = _active.get()
    return pack is not None and pack.open


def copy_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src, non_blocking=True)``, deferred into the active open pack when there is one."""
    pack = _active.get()
    if pack is not None and pack.open and not torch.cuda.is_current_stream_capturing():
        if pack.stage(dst, src):
            return dst
        # Keep the order: everything staged so far lands before this copy, and the copies after it pack again.
        pack.flush()
        out = dst.copy_(src, non_blocking=True)
        pack.begin()
        return out
    return dst.copy_(src, non_blocking=True)


def copy_metadata_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy metadata, allowing an open early pack to defer the copy to the end of input preparation.

    The same staging contract as ``copy_`` applies. Callers must allow the destination to be updated as
    late as the end of preparation. With a replay pack or no open pack, this is a direct nonblocking copy.
    """
    pack = _active.get()
    if pack is not None and pack.open and pack.issue_after_prepare:
        return copy_(dst, src)
    return dst.copy_(src, non_blocking=True)


def index_copy_metadata_(dst: torch.Tensor, slots: Sequence[int], values: torch.Tensor) -> bool:
    """``dst.index_copy_(0, slots, values)`` for distinct ``slots`` of a contiguous 1-D device ``dst`` and host
    ``values``, deferred into an open pack issued after input preparation as one copy per slot.

    The same staging contract as ``copy_metadata_`` applies. False with a replay pack, with no open pack, during a
    graph capture, or when the pack cannot take the slots: the caller then scatters on the device. In that last case
    the pack is issued first and reopened, as ``copy_`` does for a copy it cannot stage, so the caller's scatter
    lands after every copy staged before it (a slot's earlier staged write does not overwrite it).
    """
    pack = _active.get()
    if (
        pack is None
        or not pack.open
        or not pack.issue_after_prepare
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if pack.stage_index_copy(dst, slots, values):
        return True
    if pack.h2d or pack.d2d:
        # Keep the order: everything staged so far lands before the caller's scatter, and the copies after it pack
        # again.
        pack.flush()
        pack.begin()
    return False


def flush_metadata() -> None:
    """Issue what an open pack issued after input preparation holds, and keep it open.

    Call it before device work of the input preparation that reads or writes a destination of an earlier ``copy_``,
    ``copy_metadata_`` or ``index_copy_metadata_`` of the step. Nothing happens with a replay pack, with no open pack,
    or when the pack holds no copy.
    """
    pack = _active.get()
    if pack is not None and pack.open and pack.issue_after_prepare and (pack.h2d or pack.d2d):
        pack.flush()
        pack.begin()


def expect_issued(*tensors: torch.Tensor) -> None:
    """Check mode: assert that no packed copy into ``tensors`` is still staged, i.e. the device work that follows
    reads what the step uploaded.

    Call it only under ``if step_inputs.CHECK_MODE:``; it raises when check mode is off, so an unguarded call cannot
    add work to the hot path unnoticed. It passes with no pack, and with a pack that is not checked.
    """
    if not CHECK_MODE:
        raise RuntimeError(
            f"expect_issued is a {CHECK_ENV} assertion; call it under `if step_inputs.CHECK_MODE:`"
        )
    pack = _active.get()
    if pack is None or not pack.check or not pack.open:
        return
    for t in tensors:
        if pack.pending(t):
            raise RuntimeError(
                f"{CHECK_ENV}: device work reads a buffer ({tuple(t.shape)} {t.dtype}) that a packed step-input "
                "copy has not written yet; it needs flush_metadata() before it"
            )


def discard() -> None:
    """Close the active pack without issuing it (its step failed).

    The staged copies never land. An owner that keeps a host mirror of a staged destination has updated the mirror
    already, so no request of the step may run another step unless such mirrors are reset. The decoder runner's
    call states what that rests on: the executor fails the step's requests or parks their failure (a request whose
    KV blocks an unpinned transfer still touches), it keeps parked requests out of the schedule only without
    pipeline parallelism (``pp_size == 1``), and the one model with a pack issued after preparation asserts that.
    """
    pack = _active.get()
    if pack is not None:
        pack.discard()


def flush(in_graph: bool = False) -> None:
    """Issue the active open pack (one upload and one scatter launch on the current stream) and close it.

    ``in_graph``: the next replay is of a graph whose prologue issues the pack (``capture_prologue``)."""
    pack = _active.get()
    if pack is not None:
        pack.flush(in_graph=in_graph)


def step_epoch() -> Optional[torch.Tensor]:
    """The active pack's step epoch (an int64 [1] device tensor), or None when there is none (see the module
    docstring)."""
    pack = _active.get()
    return pack.epoch if pack is not None else None


def capture_prologue() -> Optional[StepInputPack]:
    """Inside a graph capture: add the active pack's in-graph prologue; the pack whose window the graph issues, or
    None when the graph has no prologue."""
    pack = _active.get()
    return pack if pack is not None and pack.capture_prologue() else None

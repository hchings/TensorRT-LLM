# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 strict_accept entry (integer ops: exact).

With a forced acceptance count (a benchmark setting) the entry takes the engine's launch that writes the forced
counts itself. The tests hold it to what a worker ran before: the natural acceptance, then the engine's override
of the counts (``SpecWorkerBase._apply_force_accepted_tokens``), with the same draws step after step.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import (
    strict_accept as strict_accept_module,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.strict_accept import strict_accept
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

__extra_import_path__ = ["../../../..", ".", "../.."]
from _k31_spec_inputs import on_sm103, seed_of  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

pytestmark = on_sm103

VOCAB = 163840


def _accept_inputs(spec: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Drafts that agree with the target for a random prefix of each row, then diverge."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    num_contexts, num_gens, draft_len = spec["num_contexts"], spec["num_gens"], spec["draft_len"]
    width = draft_len + 1
    ctx = torch.randint(0, VOCAB, (num_contexts,), generator=gen, device="cuda")
    target = torch.randint(0, VOCAB, (num_gens, width), generator=gen, device="cuda")
    buffer_width = spec.get("draft_buffer_width", draft_len)
    drafts = torch.randint(0, VOCAB, (num_gens, buffer_width), generator=gen, device="cuda")
    agree = torch.randint(0, width, (num_gens,), generator=gen, device="cuda")
    cols = torch.arange(draft_len, device="cuda")
    drafts[:, :draft_len] = torch.where(
        cols[None, :] < agree[:, None], target[:, :draft_len], drafts[:, :draft_len]
    )
    target_tokens = torch.cat((ctx, target.flatten())).to(torch.int32)
    # Cast the whole buffer, then slice: a strided view stays strided.
    return target_tokens, drafts.to(torch.int32)[:, :draft_len]


CELLS = sample_cells(strict_accept.CELLS, size_key="num_gens")[:2]


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells_strict_accept(cell, certifying) -> None:  # noqa: F811 — by name
    certifying(strict_accept)
    spec = cell.spec
    target_tokens, drafts = _accept_inputs(spec, seed_of(cell))
    num_contexts = spec["num_contexts"]
    batch_size = num_contexts + spec["num_gens"]
    accepted, num_accepted = strict_accept(target_tokens, drafts, num_contexts, batch_size)
    ref_accepted, ref_num = strict_accept.reference(target_tokens, drafts, num_contexts, batch_size)
    assert torch.equal(num_accepted, ref_num)
    # Context rows define column 0 only.
    assert torch.equal(accepted[:num_contexts, 0], ref_accepted[:num_contexts, 0])
    assert torch.equal(accepted[num_contexts:], ref_accepted[num_contexts:])


class _Worker(SpecWorkerBase):
    """The engine's forced-acceptance decisions and state."""

    @property
    def max_draft_len(self) -> int:
        return 7

    def _forward_impl(self, *args, **kwargs):
        raise NotImplementedError


def _forcing(value: float) -> _Worker:
    worker = _Worker()
    worker.force_num_accepted_tokens = value
    return worker


#: A step that is neither a ragged verify nor the eager warmup of a CUDA-graph step.
_STEP = SimpleNamespace(is_cuda_graph=False, is_ragged_verify=False)

#: (context rows, generation rows, draft length, forced value).
FORCED = [
    (0, 8, 4, 3.0),
    (3, 5, 4, 2.5),
    (0, 64, 7, 2.5),
    (0, 16, 7, 6.25),
    (2, 130, 7, 9.0),
    (1, 0, 4, 2.5),
]


def _forced_counts(draft_len: int, value: float) -> set:
    """The counts a generation row can take under the forced ``value``."""
    base = min(int(value) + 1, draft_len + 1)
    if value > int(value) and base < draft_len + 1:
        return {base, base + 1}
    return {base}


@pytest.mark.parametrize("num_contexts, num_gens, draft_len, value", FORCED)
def test_a_forced_count_is_the_engine_override_on_the_natural_acceptance(
    num_contexts,
    num_gens,
    draft_len,
    value,
    certifying,  # noqa: F811 — by name
) -> None:
    certifying(strict_accept)
    spec = dict(num_contexts=num_contexts, num_gens=num_gens, draft_len=draft_len)
    batch_size = num_contexts + num_gens
    ours, before = _forcing(value), _forcing(value)
    seen = set()
    for step in range(4):
        target_tokens, drafts = _accept_inputs(spec, seed=step)
        force = ours._fused_force_params(draft_len, _STEP, target_tokens.device)
        assert force is not None
        counter = force[4]
        draws = None if counter is None else counter.clone()
        # The reference reads the counter the launch then advances.
        ref_accepted, ref_num = strict_accept.reference(
            target_tokens, drafts, num_contexts, batch_size, force
        )
        accepted, num_accepted = strict_accept(
            target_tokens, drafts, num_contexts, batch_size, force
        )
        # Before: the natural acceptance, then the engine's override of the counts.
        want_accepted, natural = strict_accept(target_tokens, drafts, num_contexts, batch_size)
        want_num = before._apply_force_accepted_tokens(
            natural, num_contexts, draft_len, spec_metadata=_STEP
        )

        assert num_accepted.dtype == want_num.dtype == torch.int32
        assert accepted.dtype == want_accepted.dtype == torch.int32
        assert torch.equal(num_accepted, want_num), step
        assert torch.equal(num_accepted, ref_num), step
        # Context rows define column 0 only.
        assert torch.equal(accepted[:num_contexts, 0], want_accepted[:num_contexts, 0])
        assert torch.equal(accepted[num_contexts:], want_accepted[num_contexts:])
        assert torch.equal(accepted[num_contexts:], ref_accepted[num_contexts:])
        assert bool((num_accepted[:num_contexts] == 1).all())
        if counter is not None:
            # One draw position per step, on both sides.
            assert torch.equal(counter, draws + 1)
            assert torch.equal(counter, before._force_accept_rng_counter)
        seen |= set(num_accepted[num_contexts:].tolist())
    expected = _forced_counts(draft_len, value)
    assert seen <= expected
    if num_gens >= 5:
        assert seen == expected


def test_without_a_forced_count_the_acceptance_launch_is_the_one_it_was(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the forced launch ran without a forced count")

    monkeypatch.setattr(strict_accept_module, "_fused_strict_accept", refuse)
    spec = dict(num_contexts=2, num_gens=9, draft_len=4)
    target_tokens, drafts = _accept_inputs(spec, seed=7)
    for call in (
        lambda: strict_accept(target_tokens, drafts, 2, 11),
        lambda: strict_accept(target_tokens, drafts, 2, 11, None),
    ):
        accepted, num_accepted = call()
        ref_accepted, ref_num = strict_accept.reference(target_tokens, drafts, 2, 11)
        assert torch.equal(num_accepted, ref_num)
        assert torch.equal(accepted[2:], ref_accepted[2:])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's acceptance under a forced acceptance count, on one sm_103 GPU.

``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` is a benchmark setting: every generation request accepts a fixed
count, or draws one more token with the count's fractional part. The target's worker
(``_sample_and_accept_draft_tokens_base``) hands the engine's decision to the acceptance launch, which writes the
counts itself. The tests hold the worker to what it ran before, the natural acceptance followed by the engine's
override of the counts (``SpecWorkerBase._apply_force_accepted_tokens``): the same tokens, the same counts and the
same draw position, step after step. Without a forced count, and in the eager warmup of a CUDA-graph step, the worker
takes the launch it took.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import (  # noqa: E402
    strict_accept as strict_accept_module,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.strict_accept import (  # noqa: E402
    strict_accept,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

VOCAB = 163840
STEPS = 4

#: (context rows, generation rows, draft length).
BATCHES = [(0, 8, 4), (2, 5, 7), (0, 64, 7), (1, 0, 4)]


def _step_inputs(num_contexts: int, num_gens: int, draft_len: int, seed: int) -> tuple:
    """The sampled target tokens of a step and its drafts, which agree with the target for a random prefix."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    width = draft_len + 1
    ctx = torch.randint(0, VOCAB, (num_contexts,), generator=gen, device="cuda")
    target = torch.randint(0, VOCAB, (num_gens, width), generator=gen, device="cuda")
    drafts = torch.randint(0, VOCAB, (num_gens, draft_len), generator=gen, device="cuda")
    agree = torch.randint(0, width, (num_gens,), generator=gen, device="cuda")
    cols = torch.arange(draft_len, device="cuda")
    drafts = torch.where(cols[None, :] < agree[:, None], target[:, :draft_len], drafts)
    return torch.cat((ctx, target.flatten())).to(torch.int32), drafts.to(torch.int32)


def _worker(value: float):
    """The target's DSpark worker with the engine's forced-acceptance state, before its first forced step."""
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    worker.force_num_accepted_tokens = value
    worker._force_accept_rng_pool = None
    worker._force_accept_rng_counter = None
    return worker


def _accept(worker, target_tokens, drafts, num_contexts, batch_size, spec_metadata) -> tuple:
    """The worker's acceptance of a step whose sampled target tokens are ``target_tokens``."""
    worker._sample_tokens_for_batch = lambda *args: target_tokens
    logits = torch.empty((target_tokens.numel(), 1), device="cuda")
    return worker._sample_and_accept_draft_tokens_base(
        logits, drafts, num_contexts, batch_size, spec_metadata
    )


def _accept_before(worker, target_tokens, drafts, num_contexts, batch_size, spec_metadata) -> tuple:
    """What the worker ran before: the natural acceptance, then the engine's override of the counts."""
    accepted, num_accepted = strict_accept(target_tokens, drafts, num_contexts, batch_size)
    return accepted, worker._apply_force_accepted_tokens(
        num_accepted, num_contexts, drafts.shape[-1], spec_metadata=spec_metadata
    )


@pytest.fixture
def forced_launches(monkeypatch) -> list:
    """The calls of the launch that writes forced counts, which still run."""
    calls = []
    launch = strict_accept_module._fused_strict_accept

    def record(*args):
        calls.append(args)
        return launch(*args)

    monkeypatch.setattr(strict_accept_module, "_fused_strict_accept", record)
    return calls


def _step(is_cuda_graph: bool = False) -> SimpleNamespace:
    """The sampler's metadata of a uniform verify step; ``is_cuda_graph`` outside a capture: the eager warmup."""
    return SimpleNamespace(is_ragged_verify=False, is_cuda_graph=is_cuda_graph)


@pytest.mark.parametrize("value", [3.0, 2.5, 6.25, 9.0])
@pytest.mark.parametrize("num_contexts, num_gens, draft_len", BATCHES)
def test_a_forced_count_leaves_the_tokens_counts_and_draws_of_the_override(
    num_contexts, num_gens, draft_len, value, forced_launches
):
    batch_size = num_contexts + num_gens
    ours, before = _worker(value), _worker(value)
    seen = set()
    for step in range(STEPS):
        target_tokens, drafts = _step_inputs(num_contexts, num_gens, draft_len, seed=step)
        accepted, num_accepted = _accept(
            ours, target_tokens, drafts, num_contexts, batch_size, _step()
        )
        want_accepted, want_num = _accept_before(
            before, target_tokens, drafts, num_contexts, batch_size, _step()
        )
        torch.cuda.synchronize()

        assert accepted.dtype == want_accepted.dtype and accepted.shape == want_accepted.shape
        assert num_accepted.dtype == want_num.dtype and torch.equal(num_accepted, want_num), step
        # Context rows define column 0 only.
        assert torch.equal(accepted[:num_contexts, 0], want_accepted[:num_contexts, 0])
        assert torch.equal(accepted[num_contexts:], want_accepted[num_contexts:])
        # The draw position: created and advanced by the same steps on both sides.
        assert (ours._force_accept_rng_counter is None) == (
            before._force_accept_rng_counter is None
        )
        if before._force_accept_rng_counter is not None:
            assert torch.equal(ours._force_accept_rng_counter, before._force_accept_rng_counter)
            assert int(ours._force_accept_rng_counter) == step + 1
        seen |= set(num_accepted[num_contexts:].tolist())
    # Every step took the forced launch, and the counts are forced ones.
    assert len(forced_launches) == STEPS
    base = min(int(value) + 1, draft_len + 1)
    fractional = value > int(value) and base < draft_len + 1
    expected = {base, base + 1} if fractional else {base}
    assert seen <= expected
    if num_gens >= 5:
        assert seen == expected


@pytest.mark.parametrize(
    "value, spec_metadata",
    [(0.0, _step()), (2.5, _step(is_cuda_graph=True)), (3.0, _step(is_cuda_graph=True))],
    ids=["no forced count", "eager warmup, fractional", "eager warmup, whole"],
)
def test_real_acceptance_takes_the_launch_it_took(value, spec_metadata, forced_launches):
    num_contexts, num_gens, draft_len = 2, 9, 4
    batch_size = num_contexts + num_gens
    worker = _worker(value)
    target_tokens, drafts = _step_inputs(num_contexts, num_gens, draft_len, seed=11)

    accepted, num_accepted = _accept(
        worker, target_tokens, drafts, num_contexts, batch_size, spec_metadata
    )

    ref_accepted, ref_num = strict_accept.reference(target_tokens, drafts, num_contexts, batch_size)
    assert torch.equal(num_accepted, ref_num)
    assert torch.equal(accepted[:num_contexts, 0], ref_accepted[:num_contexts, 0])
    assert torch.equal(accepted[num_contexts:], ref_accepted[num_contexts:])
    # The drafts agree with the target for prefixes of several lengths: the counts are real ones.
    assert len(set(num_accepted[num_contexts:].tolist())) > 1
    assert not forced_launches
    assert worker._force_accept_rng_pool is None and worker._force_accept_rng_counter is None

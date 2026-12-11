# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's DSpark worker (``K31HelixDSparkWorker``), built without its constructor: which refresh of
the attention metadata its draft step runs, and which projection gives its drafted block's logits.

The family drafter's block decode reads none of the target's attention metadata, so over the Helix DSA metadata the
draft step refreshes the host side only; another metadata class, another drafter or the switch keeps the engine's
refresh, and without the option the step says nothing.

The drafted block's logits are this rank's shard of the LM head's projection. Where the family drafter keeps an
MXFP8 copy of that head (its ``mxfp8_max_rows``), blocks of up to the copy's row bound are projected on it; any
other block, head or drafter keeps the head's own projection.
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
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (  # noqa: E402
    HelixDSAMetadataMixin,
)


class _HelixMetadata(HelixDSAMetadataMixin):
    """Records the refreshes a worker asks of a Helix DSA metadata."""

    def __init__(self) -> None:
        self.refreshes = []

    def update_for_spec_dec(self, refresh_device_metadata: bool = True) -> None:
        self.refreshes.append("all" if refresh_device_metadata else "host")


def _worker(host_draft_refresh: bool):
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    worker.mapping = SimpleNamespace(rank=3)
    worker._host_draft_refresh = host_draft_refresh
    return worker


def test_draft_step_refreshes_the_host_side_of_the_helix_metadata() -> None:
    metadata = _HelixMetadata()
    worker = _worker(True)
    worker._update_metadata_for_draft(metadata)
    worker._update_metadata_for_draft(metadata)
    assert metadata.refreshes == ["host", "host"]
    assert worker._host_draft_refresh_reported


def test_draft_step_keeps_the_engine_refresh_without_the_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = []
    monkeypatch.setattr(modeling.logger, "info", said.append)
    monkeypatch.setattr(modeling.logger, "warning", said.append)
    metadata = _HelixMetadata()
    worker = _worker(False)
    worker._update_metadata_for_draft(metadata)
    assert metadata.refreshes == ["all"]
    # The engine's refresh, unreported: a deployment with the switch off logs what the base does.
    assert not said and not worker._host_draft_refresh_reported


def test_draft_step_keeps_the_engine_refresh_of_other_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned = []
    monkeypatch.setattr(modeling.logger, "warning", warned.append)
    refreshes = []
    other = SimpleNamespace(update_for_spec_dec=lambda: refreshes.append("all"))
    worker = _worker(True)
    worker._update_metadata_for_draft(other)
    worker._update_metadata_for_draft(other)
    assert refreshes == ["all", "all"]
    assert len(warned) == 1 and "SimpleNamespace is not a Helix DSA metadata" in warned[0]


@pytest.mark.parametrize("value, enabled", [(None, True), ("1", True), ("0", False)])
def test_host_draft_refresh_switch(monkeypatch: pytest.MonkeyPatch, value, enabled) -> None:
    name = "TRTLLM_K31_DSPARK_HELIX_HOST_DRAFT_REFRESH"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert modeling.dspark_host_draft_refresh_enabled() is enabled


def test_worker_takes_the_option_for_the_family_drafter_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRTLLM_K31_DSPARK_HELIX_HOST_DRAFT_REFRESH", raising=False)
    for base in modeling.K31HelixDSparkWorker.__mro__[1:]:
        if "set_draft_model" in vars(base):
            monkeypatch.setattr(base, "set_draft_model", lambda self, draft_model: None)
            break
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    family = modeling.K31DSparkDraftModel.__new__(modeling.K31DSparkDraftModel)
    worker.set_draft_model(family)
    assert worker._host_draft_refresh
    worker.set_draft_model(object())
    assert not worker._host_draft_refresh
    monkeypatch.setenv("TRTLLM_K31_DSPARK_HELIX_HOST_DRAFT_REFRESH", "0")
    worker.set_draft_model(family)
    assert not worker._host_draft_refresh


def _vocab_head(lm_head):
    """The engine's vocab-parallel head as the worker reads it: the LM head, and that head's own projection."""
    return SimpleNamespace(
        lm_head=lm_head, local_logits=lambda hidden_states: ("head", hidden_states)
    )


def _drafter_with_a_head_copy(lm_head, max_rows: int):
    """A family drafter, built without its constructor, that keeps an MXFP8 copy of ``lm_head`` for blocks of up to
    ``max_rows`` rows. The MXFP8 projection is a stand-in that names its operands."""
    drafter = modeling.K31DSparkDraftModel.__new__(modeling.K31DSparkDraftModel)
    torch.nn.Module.__init__(drafter)
    drafter.lm_head = lm_head
    drafter._mxfp8_max_rows = modeling.DSparkMxfp8Rows(head=max_rows)
    drafter._head_mxfp8 = ("values", "scales")
    drafter._mxfp8_ops = SimpleNamespace(
        mxfp8_project=lambda x, values, scales: ("copy", x, values, scales)
    )
    return drafter


def test_draft_logits_read_the_family_drafters_copy_of_the_head_up_to_its_bound() -> None:
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    lm_head = object()
    head = _vocab_head(lm_head)
    drafter = _drafter_with_a_head_copy(lm_head, 10)
    block, larger = torch.zeros((10, 8)), torch.zeros((15, 8))
    kind, rows, values, scales = worker._draft_shard_logits(drafter, head, block)
    assert (kind, values, scales) == ("copy", "values", "scales") and rows is block
    # More rows than the bound: the LM head's own projection.
    kind, rows = worker._draft_shard_logits(drafter, head, larger)
    assert kind == "head" and rows is larger
    # The worker of the other layouts asks the head whatever the drafter keeps.
    kind, rows = modeling.K31DFlashWorker._draft_shard_logits(worker, drafter, head, block)
    assert kind == "head" and rows is block


def test_draft_logits_keep_the_heads_projection_without_a_copy_of_that_head() -> None:
    worker = modeling.K31HelixDSparkWorker.__new__(modeling.K31HelixDSparkWorker)
    lm_head = object()
    head = _vocab_head(lm_head)
    block = torch.zeros((10, 8))
    # A family drafter without the switch, one whose copy is of another head, and another drafter.
    without = modeling.K31DSparkDraftModel.__new__(modeling.K31DSparkDraftModel)
    for drafter in (without, _drafter_with_a_head_copy(object(), 10), object()):
        kind, rows = worker._draft_shard_logits(drafter, head, block)
        assert kind == "head" and rows is block

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's DSpark worker (``K31HelixDSparkWorker``), built without its constructor: which refresh of
the attention metadata its draft step runs.

The family drafter's block decode reads none of the target's attention metadata, so over the Helix DSA metadata the
draft step refreshes the host side only; another metadata class, another drafter or the switch keeps the engine's
refresh, and without the option the step says nothing.
"""

from types import SimpleNamespace

import pytest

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

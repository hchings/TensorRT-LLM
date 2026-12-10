# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's DSpark build (``K31ForCausalLM._build_dspark``), on a model built without its constructor:
the family's GQA drafter over this target's Helix mappings, with each of its kernels behind its switch, and the
Helix DSpark worker.

The drafter and the worker are stand-ins that keep what they were built with: the test is of the arguments the
target builds them with.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)

_WINDOW = 2048
_MASK_TOKEN = 163839
#: The drafter option each switch sets, and the option without the switch.
_SWITCHES = {
    "helix_one_launch_partial": ("TRTLLM_K31_DSPARK_HELIX_WINDOW_KERNEL", True),
    "helix_fused_norm_rope": ("TRTLLM_K31_DSPARK_HELIX_NORM_ROPE_KERNEL", True),
    "helix_plan_kernel": ("TRTLLM_K31_DSPARK_HELIX_PLAN_KERNEL", True),
    "tp_fusions": ("TRTLLM_K31_DSPARK_TP_FUSIONS", False),
}


class _Built:
    """Stands for the drafter or the worker: keeps its constructor arguments and what the build sets on it."""

    block_size = 5

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.context_kv_only = kwargs.get("context_kv_only", False)
        self.mask_token_id = kwargs.get("mask_token_id")

    def set_draft_model(self, draft_model):
        self.draft_model = draft_model

    def set_target_model(self, target_model):
        self.target_model = target_model


def _build(monkeypatch, switches: dict):
    """``_build_dspark`` with the environment of ``switches`` (a value of None: unset). Returns the model, the
    speculative config and the drafter config the build was given."""
    for name, _ in _SWITCHES.values():
        monkeypatch.delenv(name, raising=False)
    for option, value in switches.items():
        if value is not None:
            monkeypatch.setenv(_SWITCHES[option][0], value)
    for name in ("K31DSparkDraftModel", "K31HelixDSparkWorker"):
        monkeypatch.setattr(modeling, name, type(name, (_Built,), {}))
    draft_config = SimpleNamespace()
    monkeypatch.setattr(
        modeling, "dspark_checkpoint_config", lambda checkpoint: {"sliding_window": _WINDOW}
    )
    monkeypatch.setattr(modeling, "dspark_sliding_window", lambda raw: raw["sliding_window"])
    monkeypatch.setattr(modeling, "dflash2_draft_config", lambda model_config, spec: draft_config)
    monkeypatch.setattr(modeling, "should_use_separate_draft_kv_cache", lambda spec: False)
    monkeypatch.setattr(modeling, "dflash2_context_kv_only", lambda spec: False)
    monkeypatch.setattr(modeling, "dspark_helix_mapping", lambda config: ("helix mapping", config))
    monkeypatch.setattr(
        modeling, "text_config_of", lambda config: SimpleNamespace(vocab_size=_MASK_TOKEN + 1)
    )
    monkeypatch.setattr(modeling, "disagg_role", lambda: None)
    model = modeling.K31ForCausalLM.__new__(modeling.K31ForCausalLM)
    model.epilogue = []
    model.logits_processor = object()
    model.mapping_with_cp = "the target's CP mapping"
    model_config = SimpleNamespace(
        pretrained_config=object(),
        mapping=SimpleNamespace(mapping_for_full_rows=lambda: "full rows"),
    )
    spec_config = SimpleNamespace(
        speculative_model="/models/DSpark",
        max_draft_len=5,
        mask_token_id=_MASK_TOKEN,
        _allow_separate_draft_kv_cache=True,
    )
    model._build_dspark(model_config, spec_config)
    return model, spec_config, draft_config


def test_build_gives_the_family_drafter_the_helix_mappings_and_the_switches_defaults(monkeypatch):
    model, spec_config, draft_config = _build(monkeypatch, {})
    drafter, worker = model.draft_model, model.spec_worker
    assert type(drafter).__name__ == "K31DSparkDraftModel"
    assert type(worker).__name__ == "K31HelixDSparkWorker"
    assert drafter.args == (draft_config,)
    assert drafter.kwargs == dict(
        max_draft_len=5,
        window=_WINDOW,
        mask_token_id=_MASK_TOKEN,
        context_kv_only=False,
        helix_mapping=("helix mapping", draft_config),
        helix_exchange_mapping="the target's CP mapping",
        **{option: default for option, (_, default) in _SWITCHES.items()},
    )
    # The drafter's context lives in the unified draft cache: no separate draft KV cache.
    assert spec_config._allow_separate_draft_kv_cache is False
    assert worker.args == (spec_config, "full rows", False)
    assert drafter.logits_processor is model.logits_processor
    assert (worker.draft_model, worker.target_model) == (drafter, model)
    assert model.epilogue == [drafter, worker]


@pytest.mark.parametrize("option", sorted(_SWITCHES))
@pytest.mark.parametrize("value", ["0", "1"])
def test_build_passes_each_switch_to_its_own_option(monkeypatch, option, value):
    model, _, _ = _build(monkeypatch, {option: value})
    expected = {name: default for name, (_, default) in _SWITCHES.items()}
    expected[option] = value == "1"
    kwargs = model.draft_model.kwargs
    assert {name: kwargs[name] for name in _SWITCHES} == expected

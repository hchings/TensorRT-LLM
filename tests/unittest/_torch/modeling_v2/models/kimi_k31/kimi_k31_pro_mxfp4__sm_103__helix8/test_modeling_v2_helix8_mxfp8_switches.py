# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the helix8 target reads the row bounds of its opt-in MXFP8 switches (``modeling._MXFP8_SWITCH_MAX_ROWS``).

Unset, empty or 0 is off; a row count up to the switch's largest bound is taken as is; anything else is refused at
model build with the variable's name, so a mistyped bound cannot pass for "off" or for a smaller bound.
"""

import pytest

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

SWITCHES = tuple(modeling._MXFP8_SWITCH_MAX_ROWS.items())


@pytest.mark.parametrize("env, largest", SWITCHES, ids=[env for env, _ in SWITCHES])
def test_switch_parsing(monkeypatch, env: str, largest: int) -> None:
    assert largest >= 1
    monkeypatch.delenv(env, raising=False)
    assert modeling._mxfp8_switch_rows(env) == 0
    for raw, rows in (("", 0), ("0", 0), ("1", 1), (" 24 ", 24), (str(largest), largest)):
        monkeypatch.setenv(env, raw)
        assert modeling._mxfp8_switch_rows(env) == rows
    for raw in ("-3", str(largest + 1), "1.5", "many"):
        monkeypatch.setenv(env, raw)
        with pytest.raises(ValueError, match=env):
            modeling._mxfp8_switch_rows(env)

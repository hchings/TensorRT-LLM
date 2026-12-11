# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helix8 target's Helix generation attention under the deterministic attention settings
(``K31MLA._attn_forward_gen``): one block per row.

``FORCE_DETERMINISTIC=1`` or ``FORCE_ATTENTION_KERNEL_DETERMINISTIC=1`` turns off the attention op's work splits
that are sized by the batch. For the Helix sparse MLA the op's kernel selection still splits a row's kept keys at a
step of few rows, so under either setting the target's Helix generation calls hold the selection to one block per
row (``SparseRuntimeParams.max_num_ctas_per_seq_kv = 1``).

On a stand-in layer: the constructor reads the settings as the attention op reads them; a Helix generation call
then hands the backend a carrier of its own with the limit, which the engine's forward keeps in the op's carrier;
and every other call is the caller's, argument for argument, so it launches what it launched: a launch without the
settings, a context call, a call outside Helix, and the family's own Helix call, which the general targets make,
with or without the settings.

On one sm_103 GPU, in a child process that holds the setting (the attention op reads it once per process;
``_helix8_sparse_mla_step``), for rows that keep 0 to 512 keys, rows that keep up to the whole Top-K width and
requests that hold 250 keys on the rank: with the limit the partials and the softmax statistics of a decode step's
rows agree with an FP32 reference, and the partials with the op's own selection, within the band of the engine's
FP8 decode tests; the call leaves the rows that keep nothing as it found them, which a merge kernel would have
written; a row's partial and statistics are the same bits whether 6 or 48 rows share its step; and a CUDA graph of
the call replays to the bits of the eager call, also on other queries and kept keys. Which steps the
op's own selection splits is the attention library's choice, so the tests read it from the run and hold for any
choice: a step whose bits the limit changes is one the selection split, and there the partials are about as
close to the reference with the limit as without it (within 1% of the deviation for rows that keep up to 512 keys,
within 5% for rows that keep up to 2048, where one block is measurably the further one); a step whose bits it does
not change is one the selection already held to one block per row, and a row with the limit has the bits the
selection gives it there.
"""

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the helix8 target imports the CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.hooks import (  # noqa: E402
    prepare_sparse_runtime_params,
)
from tensorrt_llm._torch.attention.backends.sparse.params import SparseRuntimeParams  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8 import (  # noqa: E402, E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix  # noqa: E402

__extra_import_path__ = [".."]
from _k31_utils import on_sm  # noqa: E402 — needs the path declared above

pytestmark = on_sm(103, cutedsl=True)

SETTINGS = ("FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC")
GENERATION = dict(attention_input_type=AttentionInputType.generation_only)
ONE_BLOCK = SparseRuntimeParams(max_num_ctas_per_seq_kv=1)
forward = modeling.K31MLA._attn_forward_gen


def _unset(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("setting", SETTINGS)
def test_the_settings_are_read_as_the_attention_op_reads_them(monkeypatch, setting):
    """Either variable, and only the value ``1``."""
    _unset(monkeypatch)
    assert not modeling._attention_kernel_deterministic()
    for raw, on in (
        ("1", True),
        ("", False),
        ("0", False),
        ("2", False),
        ("11", False),
        (" 1", False),
    ):
        monkeypatch.setenv(setting, raw)
        assert modeling._attention_kernel_deterministic() is on


def test_the_constructor_reads_the_settings_under_helix(monkeypatch):
    """``K31MLA.__init__`` reads the settings in its Helix branch, before it builds the attention backend. The
    constructor runs up to that backend, on stand-ins of the layer's projections and norms."""
    from tensorrt_llm.mapping import Mapping

    class Reached(Exception):
        pass

    def backend(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(helix, "create_helix_attention", backend)
    monkeypatch.setattr(
        modeling,
        "k31_dsa_params",
        lambda *args: modeling.K31DSAParams.__new__(modeling.K31DSAParams),
    )
    monkeypatch.setattr(modeling, "_k31_decode_plan", lambda mapping: None)
    for name in ("K31Linear", "K31RMSNorm"):
        monkeypatch.setattr(modeling, name, lambda *args, **kwargs: torch.nn.Identity())

    def built():
        # The layer as the constructor left it when it reached the attention backend.
        layer = modeling.K31MLA.__new__(modeling.K31MLA)
        with pytest.raises(Reached):
            modeling.K31MLA.__init__(
                layer,
                hidden_size=64,
                num_attention_heads=8,
                num_key_value_heads=8,
                qk_nope_head_dim=16,
                qk_rope_head_dim=8,
                v_head_dim=16,
                q_lora_rank=32,
                kv_lora_rank=32,
                predicted_tokens_per_seq=1,
                max_position_embeddings=64,
                pos_embd_params=SimpleNamespace(
                    rope=SimpleNamespace(mscale_all_dim=1.0, scale=1.0)
                ),
                layer_idx=3,
                dtype=torch.bfloat16,
                mapping_with_cp=Mapping(
                    world_size=8,
                    rank=0,
                    cp_size=8,
                    tp_size=1,
                    cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
                    gpus_per_node=8,
                ),
            )
        return layer

    _unset(monkeypatch)
    monkeypatch.delenv(modeling.ENV_HELIX_VALUE_MAX_ROWS, raising=False)
    assert built()._k31_helix_one_block_per_row is False
    for setting in SETTINGS:
        monkeypatch.setenv(setting, "1")
        assert built()._k31_helix_one_block_per_row is True
        monkeypatch.setenv(setting, "0")
        assert built()._k31_helix_one_block_per_row is False


def test_a_layer_built_without_init_keeps_the_ops_selection():
    assert modeling.K31MLA.__new__(modeling.K31MLA)._k31_helix_one_block_per_row is False


def _layer(one_block, *, under_helix=True, backend=None, **attrs):
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: under_helix),
        mqa=backend,
        _k31_helix_one_block_per_row=one_block,
        **attrs,
    )


def _handed(monkeypatch):
    """What the target hands the family's Helix call, call by call; the CP combine passes the partial through."""
    handed = []

    def partials(mla, q, metadata, **kwargs):
        handed.append(kwargs)
        return "partial", "stats"

    monkeypatch.setattr(modeling, "helix_mla_partials", partials)
    monkeypatch.setattr(modeling, "helix_mla_combine", lambda mla, partial, stats, md: partial)
    return handed


def test_a_helix_generation_call_holds_one_block_per_row(monkeypatch):
    handed = _handed(monkeypatch)
    layer = _layer(True)
    arguments = dict(predicted=object(), latent_cache=object(), **GENERATION)
    for _ in range(2):
        assert forward(layer, "q", "metadata", **arguments) == "partial"
    first, second = handed
    # The limit, in a carrier that holds nothing else, beside the caller's arguments.
    carrier = first.pop("sparse_runtime_params")
    assert carrier == ONE_BLOCK and first == arguments
    # A carrier of each call's own: the backend's prediction may write into the one it is handed.
    assert second["sparse_runtime_params"] == ONE_BLOCK
    assert second["sparse_runtime_params"] is not carrier
    # A carrier the caller hands keeps what it holds, and is not written to.
    given = SparseRuntimeParams(aux_kv_cache_pool_ptr=5)
    forward(layer, "q", "metadata", sparse_runtime_params=given, **GENERATION)
    assert handed[-1]["sparse_runtime_params"] == SparseRuntimeParams(
        aux_kv_cache_pool_ptr=5, max_num_ctas_per_seq_kv=1
    )
    assert given == SparseRuntimeParams(aux_kv_cache_pool_ptr=5)


@pytest.mark.parametrize("preset", [1, 4])
def test_a_limit_the_caller_preset_stays(monkeypatch, preset):
    """No caller presets one today. One that does is handed on as it came: its carrier, with its limit."""
    handed = _handed(monkeypatch)
    given = SparseRuntimeParams(aux_kv_cache_pool_ptr=5, max_num_ctas_per_seq_kv=preset)
    forward(_layer(True), "q", "metadata", sparse_runtime_params=given, **GENERATION)
    assert handed[-1]["sparse_runtime_params"] is given
    assert given == SparseRuntimeParams(aux_kv_cache_pool_ptr=5, max_num_ctas_per_seq_kv=preset)


@pytest.mark.parametrize(
    "case", ["without_the_settings", "context_call", "no_input_type", "outside_helix"]
)
def test_every_other_call_is_the_callers(monkeypatch, case):
    """A launch without the settings, and under them a context call, a call that names no input type (the layer
    makes none: the limit follows the generation type alone) and a call outside Helix: the backend is handed the
    caller's arguments and no carrier, as before."""
    handed = _handed(monkeypatch)
    arguments = dict(latent_cache=object(), q_pe=object(), **GENERATION)
    if case == "context_call":
        arguments["attention_input_type"] = AttentionInputType.context_only
    elif case == "no_input_type":
        del arguments["attention_input_type"]

    class Backend:
        def forward(self, q, metadata, **kwargs):
            handed.append(kwargs)
            return "partial"

    layer = _layer(
        case != "without_the_settings", under_helix=case != "outside_helix", backend=Backend()
    )
    assert forward(layer, "q", "metadata", **arguments) == "partial"
    # Under Helix the target also names the prediction made ahead, here none.
    assert handed == [arguments if case == "outside_helix" else dict(predicted=None, **arguments)]


class _Backend:
    """What the family's Helix call and the engine's forward read of an attention backend: the sparse predictions,
    and a forward that builds the op's carrier from the call's as the engine's does
    (``prepare_sparse_runtime_params``)."""

    sparse_params = SimpleNamespace(indices_block_size=1)
    _k31_predicted_topk = None

    def __init__(self):
        self.indices = torch.zeros(6, 4, dtype=torch.int32)
        self.op_carriers = []

    def sparse_kv_predict(self, q, k, metadata, forward_args):
        return None, None

    def sparse_attn_predict(self, q, k, metadata, forward_args):
        return self.indices, None

    def block_sparse_attn_predict(self, q, k, v, metadata, forward_args):
        return None

    def forward(self, q, k, v, metadata, forward_args):
        self.op_carriers.append(
            prepare_sparse_runtime_params(self, q, k, v, metadata, forward_args)
        )
        return q


def _helix_layer(one_block):
    backend = _Backend()
    layer = _layer(
        one_block,
        backend=backend,
        num_heads_attn=4,
        num_heads_tp=3,
        kv_lora_rank=8,
        aux_stream=None,
        ln_events=None,
    )
    return layer, backend, SimpleNamespace(token_sparse_call=contextlib.nullcontext)


@pytest.mark.parametrize("one_block", [True, False])
def test_the_limit_reaches_the_ops_carrier(monkeypatch, one_block):
    """Through the family's Helix call and the engine's forward: under the settings the op's carrier holds the
    limit beside the call's predicted indices, without them no limit."""
    monkeypatch.setattr(modeling, "helix_mla_combine", lambda mla, partial, stats, md: partial)
    layer, backend, metadata = _helix_layer(one_block)
    q = torch.zeros(6, 8)
    assert forward(layer, q, metadata, **GENERATION) is q
    (carrier,) = backend.op_carriers
    assert carrier.max_num_ctas_per_seq_kv == (1 if one_block else None)
    assert carrier.sparse_attn_indices is backend.indices
    assert carrier.sparse_attn_indices_block_size == 1


@pytest.mark.parametrize("setting", SETTINGS)
def test_the_familys_helix_call_adds_no_limit(monkeypatch, setting):
    """The general targets make the family's Helix call themselves (``helix_mla_attention``), without this
    target's carrier: under the settings, too, the op is handed no limit."""
    _unset(monkeypatch)
    monkeypatch.setenv(setting, "1")
    monkeypatch.setattr(helix, "helix_target_combine", lambda partial, *args: partial)
    layer, backend, metadata = _helix_layer(False)
    q = torch.zeros(6, 8)
    assert helix.helix_mla_attention(layer, q, metadata, **GENERATION) is q
    (carrier,) = backend.op_carriers
    assert carrier.max_num_ctas_per_seq_kv is None
    assert carrier.sparse_attn_indices is backend.indices


# The band of the engine's FP8 decode tests against an FP32 reference over the stored operands
# (``attention/test_modeling_v2_thop_attention``: ``FP8_DECODE_ATOL`` and ``FP8_DECODE_RTOL``), E4M3's largest
# relative rounding error: the kernels round the softmax probabilities, an operand of the value product, to E4M3.
# On sm_103 the partials of the 48-row step use about half of it (a tenth for rows that keep up to 2048 keys), with
# the limit and with the op's own selection alike, at a relative RMS deviation under 1e-2; the two selections'
# partials of a 6-row step are about a seventh of it apart.
ATOL = RTOL = 2**-4
REL_RMS = 2e-2
#: The child's step sizes, as its result names them.
SIZES = ("6", "12", "24", "36", "39", "48")
#: The child's sets of inputs, and where its result holds each: rows that keep 0 to 512 keys of a request's 4096 on
#: the rank under the Top-K bound; rows that keep up to the whole Top-K width, 2048; and requests that hold 250 keys
#: on the rank, a host bound of 256.
INPUTS = {"rows_keep_0_to_512": None, "rows_keep_up_to_2048": "long", "requests_hold_250": "short"}
# The one-block partials are not the closer ones. Per set of inputs, how far their relative RMS deviation from the
# reference may lie above the split kernels' at a step size the selection splits. On sm_103 it is that deviation
# within 0.3% for rows that keep up to 512 keys, mostly above it, and 0.9% to 3.5% above it for rows that keep up
# to 2048: the more keys a row keeps in one block, the further, and most at the smallest step.
DEVIATION_MARGIN = {
    "rows_keep_0_to_512": 1e-2,
    "rows_keep_up_to_2048": 5e-2,
    "requests_hold_250": 1e-2,
}
#: For the child: the import, the calls of six step sizes with and without the limit on three sets of inputs, and
#: a CUDA graph.
CHILD_TIMEOUT_S = 300


@pytest.fixture(scope="module")
def step() -> dict:
    """The measurements of ``_helix8_sparse_mla_step`` in a child that holds the setting."""
    # Without a compute-sanitizer target's injection variables: they would load the tool into the child too.
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("NV_SANITIZER_", "NVIDIA_PROCESS_INJECTION_"))
        and name != "NVTX_INJECTION64_PATH"
    }
    env["FORCE_ATTENTION_KERNEL_DETERMINISTIC"] = "1"
    script = Path(__file__).with_name("_helix8_sparse_mla_step.py")
    try:
        child = subprocess.run(
            [sys.executable, str(script), str(ATOL), str(RTOL)],
            env=env,
            capture_output=True,
            text=True,
            timeout=CHILD_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError(
            f"no result after {CHILD_TIMEOUT_S} s: {str(error.stdout)[-2000:]}"
        ) from None
    results = [line for line in child.stdout.splitlines() if line.startswith("RESULT ")]
    assert child.returncode == 0 and len(results) == 1, (child.stdout + child.stderr)[-3000:]
    result = json.loads(results[0][len("RESULT ") :])
    print(f"OPCHECK case=helix8_one_block_attention {result}")
    return result


@pytest.fixture(params=list(INPUTS))
def inputs(request) -> str:
    return request.param


def _measured(step: dict, inputs: str) -> dict:
    """The child's measurements on one set of inputs."""
    return step if INPUTS[inputs] is None else step[INPUTS[inputs]]


def test_one_block_partials_agree_with_the_reference(step, inputs):
    measured = _measured(step, inputs)
    one = measured["one"]
    assert step["sm"] == 103 and one["finite"]
    assert one["band"] <= 1.0 and one["rel_rms"] <= REL_RMS, one
    # The softmax statistics the CP combine weights the ranks by: the largest logit and the sum below it.
    assert one["stats_max_abs"] <= 1e-3 and one["stats_sum_rel"] <= 1e-3, one
    # And with the op's own selection at a step of one request: up to the rounding points.
    assert measured["one_against_unset"]["band"] <= 1.0, measured["one_against_unset"]


def test_how_far_one_block_partials_are_from_the_reference_against_the_split_ones(step, inputs):
    """On the same inputs, at every step size where the limit changes the bits, that is where the op's own
    selection splits a row's keys (the library's choice, read from the run): the relative RMS deviation of the
    partials from the FP32 reference with the limit is the one without it, within the margin of the inputs."""
    measured = _measured(step, inputs)
    one, unset = measured["one"]["rel_rms_of"], measured["unset"]["rel_rms_of"]
    assert set(measured["same_with_and_without"]) == set(SIZES)
    for rows, same in measured["same_with_and_without"].items():
        if not same:
            assert one[rows] <= unset[rows] * (1 + DEVIATION_MARGIN[inputs]), (rows, one, unset)


def test_the_call_leaves_the_rows_that_keep_nothing(step, inputs):
    """With the limit the call writes neither the partial nor the statistics of a row of which the rank keeps no
    key, at any step size: one kernel, and no second one that writes a merge of blocks into every row."""
    untouched = _measured(step, inputs)["one"]["unkept_rows_untouched"]
    assert set(untouched) == set(SIZES) and all(untouched.values()), untouched


def test_a_rows_partial_does_not_follow_the_rows_of_its_step(step, inputs):
    """With the limit a row's partial and statistics are the same bits in steps of 6 to 48 rows."""
    one = _measured(step, inputs)["one"]
    assert set(one["same_as_smallest"]) == set(one["same_as_largest"]) == set(SIZES)
    assert all(one["same_as_smallest"].values()) and all(one["same_as_largest"].values()), one


def test_a_row_has_the_bits_of_the_steps_the_op_does_not_split(step):
    """A step whose bits the limit does not change is one the op's own selection already holds to one block per
    row; which steps those are is the library's choice, read from the run. A row of the smallest step with the
    limit has the bits the selection gives it in each of them: the kernel the engine already launches there."""
    unsplit = 0
    for inputs in INPUTS:
        measured = _measured(step, inputs)
        for rows, same in measured["same_with_and_without"].items():
            if same:
                unsplit += 1
                assert measured["small_step_with_as_step_without"][rows], (inputs, rows)
    if not unsplit:
        pytest.skip("the op's own selection splits every step compared")


def test_a_captured_call_replays(step):
    """A CUDA graph of the 6-row call with the limit: the bits of the eager call, on the inputs it was captured
    on and on another window's queries and kept keys."""
    assert step["graph"]["replay_same_as_eager"] == [True, True], step["graph"]
    assert 0 < step["graph"]["live_rows_of_the_second_window"] < 6

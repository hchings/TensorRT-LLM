# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the Kimi K3.1 ``k31_dspark_push_add_rmsnorm`` and ``k31_dspark_push_rmsnorm`` entries
(``ops/spec/dspark_push_add_rmsnorm``: a row-parallel projection of the DSpark drafter, its all-reduce and the norm
after it in two kernel launches), on one GB300 tray (four MPI ranks).

Every rank builds the engine ``AllReduce`` module the drafter's projections reduce over (BF16, MNNVL forced: one
tray) and regenerates every rank's inputs and weight shards from the case's seed. The shards are the ones the
drafter has on the Helix decode server's group of eight ranks (``o_proj`` K = 768, the MLP down projection
K = 1,792, ``fc`` K = 4,480 columns of each rank's slice of the features), reduced here over four with the
transports of eight: one-shot up to 9 rows, one-shot in the two-shot kernel's order up to 15, two-shot above.

The cells. Every certified cell of the two entries. Gates: every rank holds the same result; the normalized rows
and the updated residual against the entry's FP32 reference in BF16 ULP of each row's scale. The entries round each
rank's partial to BF16 before the sum, as the projection and the engine all-reduce do: up to half a ULP of each
partial, which is at most the row's scale, plus the final rounding. The launches the entries replace (projection,
engine all-reduce, FlashInfer add and norm; for ``fc`` the whole projection and its norm) are measured against the
same reference and printed beside them, with the share of the elements in which the two agree: the residual form is
the three launches' but for the few elements where the push GEMM, which is not the library GEMM, rounds a partial
the other way (gate: 99.9%), the split ``fc`` is another rounding of the same sum (about 61%).

A CUDA graph. One capture of the three projections' push and finish launches, replayed over inputs refilled in
place: each replay against the references and, bit for bit, against the same calls made eagerly. The kernels read
the buffer of the group's workspace a call uses from the workspace's own state, so a graph holds none of it: one
more collective between two replays starts every replay at another buffer of the workspace's rotation.

The drafter. ``K31DSparkDraftModel`` over those shards, its weights loaded through ``load_weights``: with the
option the load keeps this rank's columns of ``fc``, compiles every kernel (one request for each of the two
kernels per row count) and returns the row counts they serve, which are the row counts the entries' own
predicates serve; after it ``fc``, ``o_proj`` and the down projection compile nothing at any row count, the
drafter's calls are the entries' on the same tensors, and a call past those rows runs as without the option
(``fc`` whole, bit for bit; the projections' three launches). Without the option the load sets nothing up.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the entries are a CuTe DSL kernel pair", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (  # noqa: E402
    NUM_BUFFERS,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_push_add_rmsnorm import (  # noqa: E402
    k31_dspark_push_add_rmsnorm,
    k31_dspark_push_rmsnorm,
)

__extra_import_path__ = ["../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    bf16_deviation,
    on_ranks,
    pickle_by_value,
    run_per_rank,
    tray_allreduce,
)

pickle_by_value(__name__)

WORLD = 4
H = 7168
EPS = 1e-6
#: The shards of the drafter's projections on a group of eight ranks.
K_O_PROJ, K_DOWN, K_FC = 768, 1792, 4480
#: The one-shot threshold that gives four ranks the transports of eight: one-shot up to 9 rows.
_ONE_SHOT_BYTES = 9 * H * WORLD * 2
# Gate in BF16 ULP against the FP32 reference: half a ULP of each rank's rounded partial, and the final rounding.
ELEMENT_ULP, RMS_ULP = 0.5 * WORLD + 1.0, 1.0
#: The least share of the elements in which a fused projection with a residual is the three launches' (measured:
#: 99.955% to 100%).
RESIDUAL_FORM_EQUAL = 0.999
pytestmark = on_ranks(WORLD, 103, cutedsl=True)


def _on_a_rank(body, *args):
    """``body(rank, all_reduce, mod, *args)`` in a worker: on this rank's device, over the tray's all-reduce, with
    the entries' module (``mod``) at the one-shot threshold that gives four ranks the transports of eight."""
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import (
        dspark_push_add_rmsnorm as mod,
    )

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    _, ar = tray_allreduce(rank, WORLD, gpus_per_node=4)
    assert ar.mnnvl_allreduce is not None, "MNNVL was not built on this tray"
    threshold = mod.DEFAULT_ONE_SHOT_MAX_BYTES
    mod.DEFAULT_ONE_SHOT_MAX_BYTES = _ONE_SHOT_BYTES
    try:
        with torch.inference_mode():
            return body(rank, ar, mod, *args)
    finally:
        mod.DEFAULT_ONE_SHOT_MAX_BYTES = threshold


def _transport_of(rows: int) -> tuple:
    """``(one_shot, two_shot_bits)`` of a call of ``rows`` on a group of eight ranks."""
    return rows <= 15, 9 < rows <= 15


def _randn(gen, *shape, scale=1.0):
    return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(torch.bfloat16)


def _norm_weight(gen):
    return (1 + _randn(gen, H, scale=0.1).float()).bfloat16()


def _weights(gen, k: int) -> list:
    """Every rank's shard ``[H, k]`` of a projection split over the group by its K."""
    return [_randn(gen, H, k, scale=(WORLD * k) ** -0.5) for _ in range(WORLD)]


def _columns(k: int) -> list:
    """Every rank's columns of the features and of ``fc``, in rank order."""
    return [slice(rank * k, (rank + 1) * k) for rank in range(WORLD)]


def _digest(t: torch.Tensor) -> int:
    return zlib.crc32(t.contiguous().view(torch.int16).cpu().numpy().tobytes())


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _equal_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.view(torch.int16) == b.view(torch.int16)).float().mean())


def _within_gate(deviation: tuple) -> bool:
    return deviation[0] <= ELEMENT_ULP and deviation[1] <= RMS_ULP


# -- the certified cells -----------------------------------------------------


def _rank_cell(rank: int, ar, mod, form: str, spec: dict, seed: int) -> dict:
    import torch.nn.functional as F

    from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
        flashinfer_fused_add_rmsnorm,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
        FUSION_NONE,
        allreduce_module,
    )

    rows, k = spec["rows"], spec["k"]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    result = dict(rank=rank, transport=mod._transport(rows, H, WORLD))
    if form == "residual":
        op = mod.k31_dspark_push_add_rmsnorm
        xs = [_randn(gen, rows, k) for _ in range(WORLD)]
        ws = _weights(gen, k)
        residual, norm_w = _randn(gen, rows, H), _norm_weight(gen)
        x, w = xs[rank], ws[rank]
        op.is_valid(x, w, ar, residual, norm_w, EPS)
        fused_res = residual.clone()
        out, res = op(x, w, ar, fused_res, norm_w, EPS)
        assert res is fused_res
        separate_res = residual.clone()
        partial = allreduce_module(F.linear(x, w), ar, FUSION_NONE, None, None)
        separate, separate_res = flashinfer_fused_add_rmsnorm(partial, separate_res, norm_w, EPS)
        ref, ref_res = op.reference(xs, ws, ar, residual, norm_w, EPS)
        result.update(
            residual_ulp=bf16_deviation(fused_res, ref_res),
            residual_equal_to_separate=_equal_fraction(fused_res, separate_res),
        )
    else:
        op = mod.k31_dspark_push_rmsnorm
        features = _randn(gen, rows, WORLD * k)
        fc = _randn(gen, H, WORLD * k, scale=(WORLD * k) ** -0.5)
        norm_w = _norm_weight(gen)
        columns = _columns(k)
        # The drafter's call: a column slice of the features, this rank's columns of fc as a copy.
        x, w = features[:, columns[rank]], fc[:, columns[rank]].contiguous()
        op.is_valid(x, w, ar, norm_w, EPS)
        out = op(x, w, ar, norm_w, EPS)
        separate = F.rms_norm(F.linear(features, fc), (H,), norm_w, EPS)
        ref = op.reference(
            [features[:, c] for c in columns], [fc[:, c] for c in columns], ar, norm_w, EPS
        )
    torch.cuda.synchronize()
    result.update(
        shape=tuple(out.shape),
        digest=_digest(out),
        ulp=bf16_deviation(out, ref),
        separate_ulp=bf16_deviation(separate, ref),
        equal_to_separate=_equal_fraction(out, separate),
    )
    return result


CELLS = tuple(("residual", cell) for cell in k31_dspark_push_add_rmsnorm.CELLS) + tuple(
    ("no-residual", cell) for cell in k31_dspark_push_rmsnorm.CELLS
)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "form, cell",
    CELLS,
    ids=[f"{form}-K{cell.spec['k']}-{cell.spec['rows']}rows" for form, cell in CELLS],
)
def test_certified_cells(form, cell, mpi_pool_executor) -> None:
    assert cell.spec["world"] == WORLD, cell
    rows = cell.spec["rows"]
    results = run_per_rank(
        mpi_pool_executor,
        _on_a_rank,
        _rank_cell,
        form,
        dict(cell.spec),
        cell.seed_base() % 2**31,
        world=WORLD,
    )
    for r in results:
        assert r["shape"] == (rows, H), r
        assert r["transport"] == _transport_of(rows), r
        # Every rank holds the same rows.
        assert r["digest"] == results[0]["digest"], r
        assert _within_gate(r["ulp"]), r
        if form == "residual":
            assert _within_gate(r["residual_ulp"]), r
            assert r["equal_to_separate"] >= RESIDUAL_FORM_EQUAL, r
            assert r["residual_equal_to_separate"] >= RESIDUAL_FORM_EQUAL, r
    r = results[0]
    print(
        f"{cell.why} (K {cell.spec['k']}, {rows} rows; one-shot {r['transport'][0]}, two-shot order "
        f"{r['transport'][1]}): {r['ulp'][0]:.2f} / {r['ulp'][1]:.3f} ULP (element / RMS) of the FP32 "
        f"reference, the launches it replaces {r['separate_ulp'][0]:.2f} / {r['separate_ulp'][1]:.3f}; "
        f"{100.0 * r['equal_to_separate']:.4f}% of the elements equal theirs"
        + (
            f", {100.0 * r['residual_equal_to_separate']:.4f}% of the residual's"
            if form == "residual"
            else ""
        )
    )


# -- a CUDA graph ------------------------------------------------------------


def _graph_inputs(rows: int, seed: int) -> dict:
    """The inputs of one step: every rank's rows of ``o_proj`` and of the down projection, the residual and the
    features. Identical on every rank."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return dict(
        o_proj=[_randn(gen, rows, K_O_PROJ) for _ in range(WORLD)],
        down=[_randn(gen, rows, K_DOWN) for _ in range(WORLD)],
        residual=_randn(gen, rows, H),
        features=_randn(gen, rows, WORLD * K_FC),
    )


def _rank_graph(rank: int, ar, mod, rows: int, seed: int) -> dict:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.oproj_allreduce_push import (
        lamport_workspace,
    )

    add_norm, norm_only = mod.k31_dspark_push_add_rmsnorm, mod.k31_dspark_push_rmsnorm
    gen = torch.Generator(device="cuda").manual_seed(seed)
    o_ws, down_ws = _weights(gen, K_O_PROJ), _weights(gen, K_DOWN)
    fc = _randn(gen, H, WORLD * K_FC, scale=(WORLD * K_FC) ** -0.5)
    norm_w = _norm_weight(gen)
    columns = _columns(K_FC)
    fc_shard = fc[:, columns[rank]].contiguous()
    # The step's input tensors, which a captured graph reads where they are: refilled in place.
    current = _graph_inputs(rows, seed + 1)
    held = dict(
        o_proj=current["o_proj"][rank].clone(),
        down=current["down"][rank].clone(),
        residual=current["residual"].clone(),
        features=current["features"].clone(),
    )

    def refill(step_seed: int) -> None:
        nonlocal current
        current = _graph_inputs(rows, step_seed)
        held["o_proj"].copy_(current["o_proj"][rank])
        held["down"].copy_(current["down"][rank])
        held["residual"].copy_(current["residual"])
        held["features"].copy_(current["features"])

    def step() -> tuple:
        """The three projections of a drafter step: ``(fc, o_proj, o_proj's residual, down, down's residual)``."""
        projected = norm_only(held["features"][:, columns[rank]], fc_shard, ar, norm_w, EPS)
        attn, attn_res = add_norm(
            held["o_proj"], o_ws[rank], ar, held["residual"].clone(), norm_w, EPS
        )
        mlp, mlp_res = add_norm(
            held["down"], down_ws[rank], ar, held["residual"].clone(), norm_w, EPS
        )
        return projected, attn, attn_res, mlp, mlp_res

    def references() -> tuple:
        projected = norm_only.reference(
            [current["features"][:, c] for c in columns],
            [fc[:, c] for c in columns],
            ar,
            norm_w,
            EPS,
        )
        attn = add_norm.reference(current["o_proj"], o_ws, ar, current["residual"], norm_w, EPS)
        mlp = add_norm.reference(current["down"], down_ws, ar, current["residual"], norm_w, EPS)
        return (projected, *attn, *mlp)

    names = ("fc", "o_proj", "o_proj residual", "down", "down residual")
    problems, digests, buffers = [], [], []
    # An eager step first: it compiles the kernels and grows the group's workspace, which a capture cannot.
    step()
    torch.cuda.synchronize()
    workspace = lamport_workspace(ar, rows, H, mod._transport(rows, H, WORLD)[0])
    refill(seed + 2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    for replay in range(NUM_BUFFERS):
        refill(seed + 10 + replay)
        torch.cuda.synchronize()
        # The buffer of the workspace's rotation this replay starts at.
        buffers.append(int(workspace.flags.view(torch.int32)[0].item()))
        graph.replay()
        torch.cuda.synchronize()
        got = [t.clone() for t in captured]
        # The same calls, eager, on the same inputs: the replay's bits.
        eager = step()
        torch.cuda.synchronize()
        for name, out, want, ref in zip(names, got, eager, references()):
            if not _same_bits(out, want):
                problems.append(f"replay {replay} {name}: not the eager call's bits")
            deviation = bf16_deviation(out, ref)
            if not _within_gate(deviation):
                problems.append(f"replay {replay} {name}: {deviation} ULP off the reference")
        digests.append([_digest(t) for t in got])
        # One more collective before the next replay. A step is three, as many as the workspace has buffers: the
        # replays would otherwise all start at the buffer the first one did.
        add_norm(held["o_proj"], o_ws[rank], ar, held["residual"].clone(), norm_w, EPS)
        torch.cuda.synchronize()
    del graph
    return dict(rank=rank, problems=problems, digests=digests, buffers=buffers)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("rows", [5, 10, 16], ids=["one-shot", "two-shot-order", "two-shot"])
def test_replays_in_a_cuda_graph(rows, mpi_pool_executor) -> None:
    results = run_per_rank(
        mpi_pool_executor, _on_a_rank, _rank_graph, rows, 20261210 + rows, world=WORLD
    )
    for r in results:
        assert not r["problems"], r
        # Every rank holds the same rows after every replay.
        assert r["digests"] == results[0]["digests"], r
        # The replays started at every buffer of the workspace's rotation.
        assert sorted(r["buffers"]) == list(range(NUM_BUFFERS)), r
    # A replay over new inputs gives new rows.
    digests = results[0]["digests"]
    assert all(one != other for one, other in zip(digests, digests[1:]))


# -- the drafter -------------------------------------------------------------


def _rank_drafter(rank: int, ar, mod, seed: int) -> dict:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import (
        bf16_ar_push_gemm as push_gemm,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
        dspark_lamport_add_rmsnorm as finish,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import (
        K31DSparkDraftModel,
    )

    gen = torch.Generator(device="cuda").manual_seed(seed)

    def compiles() -> tuple:
        """The kernels compiled so far (push GEMM, finish), then the requests for one, compiled before or not: an
        earlier test of this pool may have compiled some of the kernels a load asks for."""
        push, fin = push_gemm._compiled.cache_info(), finish._compiled.cache_info()
        return push.misses, fin.misses, push.hits + push.misses, fin.hits + fin.misses

    features_width = WORLD * K_FC
    checkpoint = {
        "fc.weight": _randn(gen, H, features_width, scale=features_width**-0.5),
        "hidden_norm.weight": _norm_weight(gen),
    }
    norm = SimpleNamespace(weight=_norm_weight(gen), variance_epsilon=EPS)
    o_proj = SimpleNamespace(weight=_weights(gen, K_O_PROJ)[rank], all_reduce=ar)
    down_proj = SimpleNamespace(weight=_weights(gen, K_DOWN)[rank], all_reduce=ar)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=o_proj, num_heads=6, head_dim=128, num_kv_heads=2),
        mlp=SimpleNamespace(down_proj=down_proj),
        input_layernorm=norm,
        post_attention_layernorm=norm,
    )

    def drafter_of(tp_fusions: bool):
        """A drafter without its constructor over one layer's reducing projections, its weights loaded through
        ``load_weights``: the backbone holds no module to load a shard into."""
        drafter = K31DSparkDraftModel.__new__(K31DSparkDraftModel)
        torch.nn.Module.__init__(drafter)
        backbone = torch.nn.Module()
        backbone.layers, backbone.norm = [layer], norm
        drafter.model = backbone
        drafter.config = SimpleNamespace(rms_norm_eps=EPS)
        drafter.context_kv_only = False
        drafter._markov_rank = 0
        drafter._tp_fusions = tp_fusions
        drafter.load_weights(dict(checkpoint))
        return drafter

    before = compiles()
    off = drafter_of(False)
    unfused = compiles()
    on = drafter_of(True)
    loaded = compiles()
    columns = on._fc_columns
    served = dict(o_proj=on._o_proj_rows, down=on._down_rows, fc=on._fc_rows)
    result = dict(
        rank=rank,
        off=off._tp_fusion_ops is None
        and off._fc_shard is None
        and not (off._o_proj_rows or off._down_rows or off._fc_rows)
        and unfused == before,
        ops=on._tp_fusion_ops is mod,
        columns=None if columns is None else (columns.start, columns.stop),
        compiled_at_load=(loaded[0] - unfused[0], loaded[1] - unfused[1]),
        asked_at_load=(loaded[2] - unfused[2], loaded[3] - unfused[3]),
        served={name: (min(rows), max(rows), len(rows)) for name, rows in served.items() if rows},
        calls={},
    )
    if columns is None or len(result["served"]) != len(served):
        return result
    fc, hidden_norm = on.fc.weight, on.hidden_norm.weight
    result["shard"] = bool(torch.equal(on._fc_shard, fc[:, columns]))

    # The rows the load returned are the rows the entries' own predicates serve, at every row count.
    other = []
    for rows in range(1, max(max(r) for r in served.values()) + 3):
        residual = torch.zeros((rows, H), dtype=torch.bfloat16, device="cuda")
        for name, linear in (("o_proj", o_proj), ("down", down_proj)):
            x = torch.zeros((rows, linear.weight.shape[1]), dtype=torch.bfloat16, device="cuda")
            asked = mod.k31_dspark_push_add_rmsnorm_serves(
                x, linear.weight, ar, residual, norm.weight
            )
            if asked != (rows in served[name]):
                other.append((name, rows))
        features = torch.zeros((rows, features_width), dtype=torch.bfloat16, device="cuda")
        asked = mod.k31_dspark_push_rmsnorm_serves(
            features[:, columns], on._fc_shard, ar, hidden_norm
        )
        if asked != (rows in served["fc"]):
            other.append(("fc", rows))
    result["rows_the_predicates_serve_otherwise"] = other

    # fc: this rank's columns and the all-reduce, against the reference of the whole projection.
    every_column = _columns(K_FC)
    for rows in (1, 5, 6, 30, 80):
        features = _randn(gen, rows, features_width)
        out = on.project_target_hidden(features)
        ref = mod.k31_dspark_push_rmsnorm.reference(
            [features[:, c] for c in every_column],
            [fc[:, c] for c in every_column],
            ar,
            hidden_norm,
            EPS,
        )
        result["calls"][f"fc-{rows}"] = dict(
            digest=_digest(out), within_gate=_within_gate(bf16_deviation(out, ref))
        )
    # The calls above took the fused form, which the drafter reports at its first one.
    result["fc_fused"] = on._fc_shard_reported and not off._fc_shard_reported
    on._fc_shard_reported = False
    features = _randn(gen, max(served["fc"]) + 1, features_width)
    result["fc_past_the_rows"] = bool(
        torch.equal(on.project_target_hidden(features), off.project_target_hidden(features))
        and not on._fc_shard_reported
    )

    # o_proj and the down projection: the drafter's call is the entry's, on the same tensors.
    for name, linear, rows_list in (
        ("o_proj", o_proj, (5, 16, 160)),
        ("down", down_proj, (5, 30, 80)),
    ):
        k = linear.weight.shape[1]
        for rows in rows_list:
            x, residual = _randn(gen, rows, k), _randn(gen, rows, H)
            fused_res = residual.clone()
            fused = on._fused_projection(linear, x, fused_res, norm, served[name])
            assert fused is not None, (name, rows)
            assert (
                off._fused_projection(linear, x, residual.clone(), norm, off._o_proj_rows) is None
            )
            direct, direct_res = mod.k31_dspark_push_add_rmsnorm(
                x, linear.weight, ar, residual.clone(), norm.weight, EPS
            )
            result["calls"][f"{name}-{rows}"] = dict(
                digest=_digest(fused[0]),
                in_place=fused[1] is fused_res,
                the_entry_s=_same_bits(fused[0], direct) and _same_bits(fused_res, direct_res),
            )
        past = max(served[name]) + 1
        result[f"{name}_past_the_rows"] = (
            on._fused_projection(
                linear, _randn(gen, past, k), _randn(gen, past, H), norm, served[name]
            )
            is None
        )
    torch.cuda.synchronize()
    after = compiles()
    result["compiled_at_steps"] = (after[0] - loaded[0], after[1] - loaded[1])
    return result


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_the_drafter_compiles_at_load_and_fuses_its_three_projections(mpi_pool_executor) -> None:
    results = run_per_rank(mpi_pool_executor, _on_a_rank, _rank_drafter, 20261210, world=WORLD)
    for r in results:
        rank = r["rank"]
        assert r["off"], f"a load without the option set something up: {r}"
        # The rows the kernels serve on these shards: every row count up to the push GEMM's last.
        assert r["served"] == dict(o_proj=(1, 192, 192), down=(1, 80, 80), fc=(1, 80, 80)), r
        assert r["ops"] and r["columns"] == (rank * K_FC, (rank + 1) * K_FC) and r["shard"], r
        # The load asks for the two kernels of every row count it returned, once each, and the steps after it
        # compile none.
        asked = sum(count for _, _, count in r["served"].values())
        assert r["asked_at_load"] == (asked, asked), f"not one request per served row count: {r}"
        assert not r["rows_the_predicates_serve_otherwise"], r
        assert r["compiled_at_steps"] == (0, 0), f"a step compiled a kernel: {r}"
        assert r["fc_fused"], f"fc ran whole at the rows its columns are served: {r}"
        assert r["fc_past_the_rows"] and r["o_proj_past_the_rows"] and r["down_past_the_rows"], r
        for name, call in r["calls"].items():
            assert call["digest"] == results[0]["calls"][name]["digest"], (name, rank)
            if name.startswith("fc-"):
                assert call["within_gate"], (name, call)
            else:
                assert call["in_place"] and call["the_entry_s"], (name, call)
    first = results[0]
    print(
        f"drafter load: asked for {first['asked_at_load'][0]} push GEMM and {first['asked_at_load'][1]} "
        f"finish kernels, compiled {first['compiled_at_load'][0]} and {first['compiled_at_load'][1]} "
        "that this pool had not compiled yet"
    )

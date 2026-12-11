# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helix CP on the engine's DSA metadata: ``HelixDSAMetadataMixin`` (``dsa_metadata.py``) and the general target's
Helix pieces (``helix.py``: ``K31HelixDSAMetadata``, the decode Top-K, the attention call).

CPU: the rank-local lengths under Helix, in the indexer K-cache table and in every length-taking preparation step;
the token-sparse view; the decode Top-K's Helix bounds and CP merge; which deployments and steps the key-sharded
decode Top-K serves; the family calls and the decode Top-K hook on the engine indexer over FP8 and FP4 index keys;
the attention call that takes a sparse prediction made ahead of it, and where such a prediction records the event
its caller starts other work on: behind the index logits of the key-sharded merge, else ahead of its launches.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["."]
from _rubin_dsa_metadata_util import bare  # noqa: E402

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import K31HelixDSAMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_merge_helix_topk import (
    rubin_merge_helix_topk,
)

cpu_only = pytest.mark.cpu_only

#: A step of one context request and two generation requests of 3-token verify groups.
_CACHED = [5, 6, 9]
_SEQ_LENS_KV = [4, 3, 3]
#: The new generation tokens this rank owns, per generation request (verify groups).
_OWNED = [1, 2]
#: Whether this rank is not the active one, per generation request (no speculation).
_INACTIVE = [True, False]
#: The KV page size of the indexer K-cache table checks: the local lengths above differ in pages.
_PAGE = 2


def _step(cls, *, helix: bool, spec: bool, **attrs):
    """A bare ``cls`` metadata object holding the step above."""
    return bare(
        cls,
        num_contexts=1,
        num_generations=2,
        num_seqs=3,
        enable_helix=helix,
        _helix_spec_tokens_valid=spec,
        helix_owned_new_tokens_cpu=torch.tensor(_OWNED, dtype=torch.int32),
        helix_is_inactive_rank_cpu=torch.tensor(_INACTIVE),
        seq_lens_kv=torch.tensor(_SEQ_LENS_KV, dtype=torch.int32),
        kv_cache_params=SimpleNamespace(
            use_cache=True, num_cached_tokens_per_seq=list(_CACHED), num_extra_kv_tokens=0
        ),
        **attrs,
    )


def _helix_kv_lens(spec: bool) -> torch.Tensor:
    """The rank-local KV lengths of the step: the context appends all its tokens; a generation request appends its
    owned tokens (verify groups) or its one token on the active rank."""
    cached = torch.tensor(_CACHED)
    ctx = cached[:1] + torch.tensor(_SEQ_LENS_KV[:1])
    if spec:
        gen = cached[1:] + torch.tensor(_OWNED)
    else:
        gen = cached[1:] + torch.tensor(
            [0 if i else n for i, n in zip(_INACTIVE, _SEQ_LENS_KV[1:])]
        )
    return torch.cat([ctx, gen]).int()


@cpu_only
@pytest.mark.parametrize("spec, expected", [(False, [9, 6, 12]), (True, [9, 7, 11])])
def test_helix_local_kv_lens(spec, expected):
    """The context appends its 4 tokens; without speculation the inactive generation request appends nothing and
    the active one its 3 tokens; with speculation each appends the tokens it owns (1 and 2)."""
    md = _step(K31HelixDSAMetadata, helix=True, spec=spec)
    kv_lens = md._helix_local_kv_lens(torch.tensor(_CACHED, dtype=torch.int32))
    assert kv_lens.tolist() == expected


# --- the preparation steps under Helix ---


def _indexer_k_cache_step(cls, *, helix: bool, spec: bool = False):
    pool = 100 + torch.arange(3 * 8, dtype=torch.int32).view(3, 8)
    md = _step(
        cls,
        helix=helix,
        spec=spec,
        kv_cache_manager=SimpleNamespace(tokens_per_block=_PAGE),
        block_table=torch.full((4, 8), -9, dtype=torch.int32),
    )
    md._update_indexer_k_cache_block_offsets = lambda: pool.clone()
    return md


@cpu_only
@pytest.mark.parametrize("spec", [False, True])
def test_prepare_for_indexer_k_cache_under_helix_takes_the_local_lengths(spec):
    md = _indexer_k_cache_step(K31HelixDSAMetadata, helix=True, spec=spec)
    md.prepare_for_indexer_k_cache()
    pages = (_helix_kv_lens(spec) + _PAGE - 1) // _PAGE
    width = int(pages.max())
    expected = 100 + torch.arange(3 * 8, dtype=torch.int32).view(3, 8)[:, :width]
    expected = expected.masked_fill(torch.arange(width)[None] >= pages[:, None], -1)
    assert torch.equal(md.block_table[:3, :width], expected)
    assert bool((md.block_table[:3, width:] == -9).all())


_PREPARE_STEPS = (
    "_validate_ragged_verification",
    "_invalidate_pool_view_cache",
    "_prepare_device_window_kv_lens",
    "prepare_for_mla_rope_append",
    "prepare_for_skip_indexer",
    "prepare_for_indices_conversion",
    "prepare_for_indexer_k_cache",
    "prepare_for_spec_decode",
    "_prepare_helix_sparse_rows",
)


def _prepare_step(cls, monkeypatch, calls, *, helix: bool, spec: bool = False):
    md = _step(cls, helix=helix, spec=spec, sparse_offload_state=None)

    def recorder(name):
        def record(*args):
            calls.append((name, tuple(a.clone() if torch.is_tensor(a) else a for a in args)))
            return args[0] if name == "_prepare_device_window_kv_lens" else None

        return record

    for name in _PREPARE_STEPS:
        setattr(md, name, recorder(name))
    return md


@pytest.fixture
def prepare_stubs(monkeypatch):
    calls = []
    monkeypatch.setattr(TrtllmAttentionMetadata, "prepare", lambda self: calls.append(("base", ())))
    monkeypatch.setattr(
        Indexer, "prepare", staticmethod(lambda metadata: calls.append(("indexer", ())))
    )
    return calls


@cpu_only
@pytest.mark.parametrize("spec", [False, True])
def test_prepare_under_helix_takes_the_local_lengths_and_lays_out_the_sparse_rows(
    prepare_stubs, monkeypatch, spec
):
    md = _prepare_step(K31HelixDSAMetadata, monkeypatch, prepare_stubs, helix=True, spec=spec)
    md.prepare()
    names = [name for name, _ in prepare_stubs]
    assert names[-1] == "_prepare_helix_sparse_rows"
    expected = _helix_kv_lens(spec)
    for name, args in prepare_stubs:
        if name in (
            "prepare_for_skip_indexer",
            "prepare_for_spec_decode",
            "_prepare_helix_sparse_rows",
        ):
            assert torch.equal(args[0].int(), expected), name


# --- the token-sparse view ---


def _view_step(num_rows: int, *, ragged: bool = False):
    rows = 8
    return bare(
        K31HelixDSAMetadata,
        is_ragged_verify=ragged,
        _attn_num_rows=0,
        _helix_num_rows=num_rows,
        helix_row_kv_lens_cuda=torch.arange(rows, dtype=torch.int32),
        helix_row_kv_lens_host=torch.arange(rows, dtype=torch.int32),
        helix_row_prompt_lens_cpu=torch.ones(rows, dtype=torch.int32),
        helix_row_prompt_lens_cuda=torch.ones(rows, dtype=torch.int32),
        helix_row_request_types_host=torch.ones(rows, dtype=torch.int32),
        helix_row_block_offsets=torch.zeros(1, rows, 2, 4, dtype=torch.int32),
    )


@cpu_only
def test_token_major_gen_view_presents_the_helix_rows_only_to_token_sparse_calls():
    md = _view_step(5)
    assert md.token_major_gen_view() is None
    view = md.token_major_gen_view(token_sparse=True)
    assert view.num_rows == 5 and view.max_num_rows == 8
    assert torch.equal(view.sequence_length, torch.arange(5, dtype=torch.int32))
    with md.token_sparse_call():
        assert md.token_major_gen_view().num_rows == 5
    assert md.token_major_gen_view() is None
    # No Helix rows this step, or a ragged step: the engine's view.
    assert _view_step(0).token_major_gen_view(token_sparse=True) is None
    assert _view_step(5, ragged=True).token_major_gen_view(token_sparse=True) is None


# --- the decode Top-K ---


def _merge_reference(scores, local_rows, other_scores, cp_rank):
    """The merge of this rank's candidates with another rank's, through the merge op's reference."""
    valid = local_rows >= 0
    mine = torch.gather(scores.float(), 1, local_rows.clamp(min=0).long()).masked_fill(
        ~valid, float("-inf")
    )
    ranks = [mine, other_scores] if cp_rank == 0 else [other_scores, mine]
    return rubin_merge_helix_topk.reference(torch.stack(ranks), local_rows, cp_rank)


@cpu_only
@pytest.mark.parametrize("bounded", [False, True])
def test_decode_top_k_merges_over_the_cp_ranks(monkeypatch, bounded):
    torch.manual_seed(0)
    rows, width, k = 4, 16, 3
    scores = torch.randn(rows, width)
    local = torch.stack([torch.randperm(width)[:k] for _ in range(rows)]).int()
    other = torch.randn(rows, k)
    bounds = torch.tensor([5, 0, 7, 2], dtype=torch.int32)
    selected = {}

    def select(scores_, out, *, is_prefill, row_kv_lens=None, next_n=1, **kwargs):
        selected.update(row_kv_lens=row_kv_lens, next_n=next_n, is_prefill=is_prefill)
        out.copy_(local)
        return out

    gathered = {}

    def allgather(t, mapping, dim):
        gathered["shape"] = tuple(t.shape)
        return torch.cat([t, other.unsqueeze(0)], dim=dim)

    monkeypatch.setattr(helix, "cp_allgather", allgather)
    kept = {}
    md = SimpleNamespace(
        enable_helix=True,
        mapping=SimpleNamespace(cp_size=2, cp_rank=0),
        helix_spec_row_kv_lens=lambda n: bounds[:n] if bounded else None,
        set_helix_sparse_row_lens=lambda r: kept.update(rows=r.clone()),
    )
    out = torch.full((rows, k), -9, dtype=torch.int32)
    helix._helix_decode_top_k(
        select, {"metadata": md}, scores, out, is_prefill=False, row_kv_lens=None, next_n=3
    )
    assert selected["is_prefill"] is False
    if bounded:
        assert selected["row_kv_lens"] is not None and selected["next_n"] == 1
    else:
        assert selected["row_kv_lens"] is None and selected["next_n"] == 3
    expected_local = local.clone()
    if bounded:
        expected_local[bounds == 0] = -1
    assert torch.equal(out, _merge_reference(scores, expected_local, other, 0))
    assert gathered["shape"] == (1, rows, k)
    assert torch.equal(kept["rows"], out)


# --- the key-sharded decode Top-K's decisions ---

#: A deployment and a step the key-sharded decode Top-K serves: CP 4 with the exchange over MNNVL, FP8 index keys on
#: 64-token pages; 5 requests of 6-row verify windows with per-token bounds, behind 3 context rows.
_KEY_SHARD = dict(
    cp_size=4,
    tp_size=1,
    enable_attention_dp=False,
    cp_config={"use_nccl_for_alltoall": False},
    use_fp4=False,
    enable_helix=True,
    use_cute_dsl_paged_mqa_logits=True,
    _indexer_compress_ratio=1,
    _tokens_per_block=64,
    num_generations=5,
    num_tokens=33,
    is_ragged_verify=False,
    indexer_schedule_stale=False,
    _helix_spec_tokens_valid=True,
)


def _key_shard_decided(**changes):
    """The metadata of ``_KEY_SHARD`` with ``changes``, after the deployment's decision (made in ``__post_init__``)
    and the step's (made in ``on_update_kv_lens``)."""
    attrs = {**_KEY_SHARD, **changes}
    mapping = SimpleNamespace(
        **{k: attrs.pop(k) for k in ("cp_size", "tp_size", "enable_attention_dp", "cp_config")}
    )
    md = bare(
        K31HelixDSAMetadata,
        mapping=mapping,
        kv_cache_manager=SimpleNamespace(use_fp4=attrs.pop("use_fp4")),
        num_ctx_tokens=3,
        helix_kv_bounds=torch.zeros(64, dtype=torch.int32),
        **attrs,
    )
    md._helix_key_shard_served = helix._helix_key_shard_served(md)
    md.helix_key_shard_next_n = helix._helix_key_shard_next_n(md)
    return md


@cpu_only
def test_key_shard_serves_even_generation_rows_of_its_deployment():
    md = _key_shard_decided()
    assert md._helix_key_shard_served and md.helix_key_shard_next_n == 6
    # A window wider than the logits tile fixed with the hook stays with the all-gather merge.
    assert helix._helix_key_shard_top_k(None, 5, md, None, None, None, 3, 30) is False
    # A plain decode step: one row per request, no per-token bounds.
    plain = _key_shard_decided(num_tokens=8, _helix_spec_tokens_valid=False)
    assert plain.helix_key_shard_next_n == 1
    # FP4 index keys: the same deployments and steps.
    fp4 = _key_shard_decided(use_fp4=True)
    assert fp4._helix_key_shard_served and fp4.helix_key_shard_next_n == 6


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(enable_helix=False),
        dict(cp_size=3),
        dict(tp_size=2),
        dict(enable_attention_dp=True),
        dict(cp_config={}),  # the CP exchange over NCCL, the default
        dict(use_cute_dsl_paged_mqa_logits=False),
        dict(_indexer_compress_ratio=4),
        dict(_tokens_per_block=32),
    ],
    ids=lambda change: next(iter(change)),
)
def test_key_shard_is_not_served_to_other_deployments(change):
    md = _key_shard_decided(**change)
    assert not md._helix_key_shard_served and md.helix_key_shard_next_n == 0


@cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(is_ragged_verify=True),
        dict(num_tokens=32),  # 29 generation rows over 5 requests
        dict(indexer_schedule_stale=True),
        dict(_helix_spec_tokens_valid=False),  # verify windows without per-token bounds
        dict(num_generations=0),
    ],
    ids=lambda change: next(iter(change)),
)
def test_key_shard_leaves_other_steps_to_the_all_gather_merge(change):
    md = _key_shard_decided(**change)
    assert md._helix_key_shard_served and md.helix_key_shard_next_n == 0
    # The engine's decode branch then fills the rows; the hook touches nothing.
    assert helix._helix_key_shard_top_k(None, 8, md, None, None, None, 3, 30) is False



# --- the combine's no-op rows ---

#: A context request ahead of three generation requests. Verify windows of two rows with per-token bounds: a row
#: that keeps keys, rows without local KV, a row with local KV whose Top-K kept nothing. Or one row per request.
_NOOP_BOUNDS = {True: [3, 0, 0, 5, 7, 2], False: [5, 0, 8]}
_NOOP_COUNTS = {True: [2, 0, 0, 0, 4, 1], False: [0, 0, 3]}
_NOOP_ROWS = {True: [False, True, True, True, False, False], False: [True, True, False]}


def _noop_step(spec: bool, **attrs):
    """The step's metadata after a merge wrote the kept counts behind the context row, with what the key-sharded
    decode Top-K reads of a step."""
    rows = len(_NOOP_BOUNDS[spec])
    step = dict(
        num_contexts=1,
        num_generations=3,
        num_seqs=4,
        enable_helix=True,
        _helix_spec_tokens_valid=spec,
        # Longer than the step, as the engine's buffers are.
        helix_kv_bounds=torch.tensor(_NOOP_BOUNDS[True] + [9, 9], dtype=torch.int32),
        kv_lens_cuda=torch.tensor([6] + _NOOP_BOUNDS[False] + [9], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([4] + [rows // 3] * 3, dtype=torch.int32),
        _helix_num_rows=1 + rows,
        _helix_rows_set=True,
        helix_row_kv_lens_cuda=torch.tensor([9] + _NOOP_COUNTS[spec] + [9, 9], dtype=torch.int32),
        helix_key_shard_next_n=rows // 3,
        gen_indexer_kv_lens_cuda_runtime=torch.tensor(_NOOP_BOUNDS[False], dtype=torch.int32),
        kv_cache_manager=SimpleNamespace(get_indexer_k_cache_buffers=lambda layer: None),
        indexer_k_cache_block_offsets=torch.zeros(4, 1, dtype=torch.int32),
        scheduler_metadata_buffer=None,
    )
    return bare(K31HelixDSAMetadata, **{**step, **attrs}), rows


@cpu_only
@pytest.mark.parametrize("spec", [True, False], ids=["verify windows", "one row per request"])
def test_zero_kv_bounds_are_what_the_zero_kv_mask_compares(spec):
    md, rows = _noop_step(spec)
    bounds = helix.helix_gen_zero_kv_bounds(md, rows)
    assert bounds.dtype == torch.int32 and bounds.tolist() == _NOOP_BOUNDS[spec]
    assert torch.equal(bounds == 0, helix.helix_gen_zero_kv_mask(md, rows))
    # The step's own buffer, not a copy: a merge reads it where it lies.
    source, first = (md.helix_kv_bounds, 0) if spec else (md.kv_lens_cuda, 1)
    assert bounds.data_ptr() == source[first:].data_ptr()


@cpu_only
def test_zero_kv_bounds_are_none_where_the_mask_is_not_one_tensors_compare():
    # Verify windows without per-token bounds: the mask repeats each request's flag over its rows.
    md, _ = _noop_step(False, seq_lens_cuda=torch.tensor([4, 2, 2, 2], dtype=torch.int32))
    assert helix.helix_gen_zero_kv_bounds(md, 6) is None
    assert helix.helix_gen_zero_kv_mask(md, 6).tolist() == [False, False, True, True, False, False]
    # No length buffers: no mask at all.
    for missing in ("kv_lens_cuda", "seq_lens_cuda"):
        md, rows = _noop_step(False, **{missing: None})
        assert helix.helix_gen_zero_kv_bounds(md, rows) is None
        assert helix.helix_gen_zero_kv_mask(md, rows) is None


@cpu_only
@pytest.mark.parametrize("spec", [True, False], ids=["verify windows", "one row per request"])
def test_the_combine_takes_the_no_op_rows_its_merge_handed_once(spec):
    md, rows = _noop_step(spec)
    want = torch.tensor(_NOOP_ROWS[spec])
    # No merge handed any: computed from the bounds and the kept counts.
    assert torch.equal(helix.helix_combine_noop_rows(md, rows), want)
    handed = want.clone()
    md.hand_helix_noop_rows(handed)
    assert helix.helix_combine_noop_rows(md, rows) is handed
    # Taken: a later combine computes its own, the same values while nothing changed.
    again = helix.helix_combine_noop_rows(md, rows)
    assert again is not handed and torch.equal(again, want)


def _other_row_count(md, rows):
    assert helix.helix_combine_noop_rows(md, rows - 1).tolist() == _NOOP_ROWS[True][: rows - 1]


def _all_gather_merge(md, rows):
    md.set_helix_sparse_row_lens(torch.full((rows, 4), -1, dtype=torch.int32))


_DROPS = {
    "a combine of another row count": _other_row_count,
    "the all-gather merge's counts": _all_gather_merge,
    "another merge's counts": lambda md, rows: md.helix_sparse_row_lens_dest(rows),
    "the next step's rows": lambda md, rows: md._prepare_helix_sparse_rows(None),
    "new row buffers": lambda md, rows: md._create_helix_sparse_row_buffers(),
}


@cpu_only
@pytest.mark.parametrize("drop", list(_DROPS), ids=list(_DROPS))
def test_handed_no_op_rows_do_not_outlive_their_counts(drop):
    """Whatever writes the kept counts anew or lays the rows out again drops the rows a merge handed: the next
    combine computes its mask from the lengths as they then are."""
    # A step without generation rows lays none out; without Helix there are no row buffers to allocate.
    changes = {
        "the next step's rows": dict(num_generations=0),
        "new row buffers": dict(enable_helix=False),
    }
    md, rows = _noop_step(True, **changes.get(drop, {}))
    md.hand_helix_noop_rows(torch.zeros(rows, dtype=torch.bool))
    _DROPS[drop](md, rows)
    assert md.take_helix_noop_rows(rows) is None
    if drop == "the all-gather merge's counts":
        # Every row now kept nothing.
        assert helix.helix_combine_noop_rows(md, rows).tolist() == [True] * rows


class _KeyShardStep:
    """Stand-ins for the launches of one key-sharded decode Top-K call, and the merge's arguments."""

    def __init__(self, monkeypatch, rows: int):
        self.ws = SimpleNamespace(
            local_logits=torch.zeros(16, 8),
            local_topk=torch.zeros(16, 4, dtype=torch.int32),
            local_k=512,
            local_width=131_328,
        )
        self.shard = SimpleNamespace(
            ws=self.ws,
            synced={(3, rows // 3, 1)},
            gvr_rows=frozenset(),
            noop_rows=torch.zeros(16, dtype=torch.bool),
        )
        self.merges = []
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(helix, "_helix_key_shard", lambda metadata, top_k: self.shard)
        monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", lambda *args: args[-1])
        monkeypatch.setattr(helix, "rubin_topk_decode_cute", lambda *args: None)
        monkeypatch.setattr(helix, "rubin_dsa_key_shard_pack", lambda *args: None)
        monkeypatch.setattr(
            helix,
            "rubin_dsa_key_shard_merge",
            lambda *args, **kwargs: self.merges.append((args, kwargs)),
        )

    def run(self, md, rows: int) -> tuple:
        """The call's merge arguments: (counts, bounds, no-op rows)."""
        taken = helix._helix_key_shard_top_k(
            SimpleNamespace(layer_idx=0),
            8,
            md,
            torch.zeros(4 + rows, 2, 4),
            torch.zeros(4 + rows, 2),
            torch.zeros(4 + rows, 2048, dtype=torch.int32),
            4,
            rows,
        )
        assert taken and len(self.merges) == 1
        (out, counts, bounds, noop_rows, ws), kwargs = self.merges.pop()
        assert ws is self.ws and kwargs == dict(failing_only=True) and out.shape[0] == rows
        return counts, bounds, noop_rows


@cpu_only
@pytest.mark.parametrize("spec", [True, False], ids=["verify windows", "one row per request"])
def test_the_key_shard_merge_writes_the_no_op_rows_and_hands_them_to_the_combine(monkeypatch, spec):
    md, rows = _noop_step(spec, _helix_rows_set=False)
    step = _KeyShardStep(monkeypatch, rows)
    counts, bounds, noop_rows = step.run(md, rows)
    # The merge counts into the step's row lengths, compares the tensor the zero-KV mask compares and writes
    # the workspace's rows.
    assert counts.data_ptr() == md.helix_row_kv_lens_cuda[1:].data_ptr() and counts.shape == (rows,)
    assert bounds.data_ptr() == helix.helix_gen_zero_kv_bounds(md, rows).data_ptr()
    assert bounds.tolist() == _NOOP_BOUNDS[spec]
    assert noop_rows.data_ptr() == step.shard.noop_rows.data_ptr() and noop_rows.shape == (rows,)
    # What the merge kernel stores there, from those bounds and the counts it wrote.
    noop_rows.copy_((bounds == 0) | (counts == 0))
    taken = helix.helix_combine_noop_rows(md, rows)
    assert taken.data_ptr() == step.shard.noop_rows.data_ptr()
    # The mask the combine computes from the same step, as before: the same values.
    computed = helix.helix_combine_noop_rows(md, rows)
    assert computed.data_ptr() != step.shard.noop_rows.data_ptr()
    assert torch.equal(taken, computed) and taken.tolist() == _NOOP_ROWS[spec]


@cpu_only
@pytest.mark.parametrize(
    "change",
    [dict(_helix_num_rows=0), dict(kv_lens_cuda=None)],
    ids=["no Helix sparse rows this step", "no tensor of the rows' bounds"],
)
def test_the_key_shard_merge_writes_no_no_op_rows_it_cannot_prove(monkeypatch, change):
    """The merge then runs as before, and the combine computes its mask as before."""
    md, rows = _noop_step(False, _helix_rows_set=False, **change)
    step = _KeyShardStep(monkeypatch, rows)
    counts, bounds, noop_rows = step.run(md, rows)
    assert (counts is None) == ("_helix_num_rows" in change)
    assert bounds is None and noop_rows is None
    assert md.take_helix_noop_rows(rows) is None


# --- the engine indexer's family calls and decode Top-K hook, by index-key type ---


class _EngineIndexer:
    """The engine indexer's calls the Helix attention wraps: the projection returns the five intermediates, and the
    prediction makes the decode Top-K hook's call on the step's generation rows as ``sparse_attn_indexer`` does
    (a generation-only call's query rows are counted from the first generation row)."""

    n_heads = 32

    def __init__(self, use_fp4: bool) -> None:
        self.use_fp4 = use_fp4
        self.use_cute_dsl_paged_mqa_logits = True
        self.top_k = SimpleNamespace(forward=lambda *args, **kwargs: None)
        self.projected = []
        self.predicted = []

    def pre_indexer_proj(self, qr, hidden_states, position_ids):
        self.projected.append(position_ids)
        return "q", "k", "k_scale", "weights", "q_scale"

    def forward_from_projected(
        self, metadata, hidden_states, indexer_intermediates, is_generation=None
    ):
        self.predicted.append(list(indexer_intermediates))
        fill = getattr(self, "_fill_decode_topk", None)
        if fill is None:
            return None
        q = indexer_intermediates[0]
        num_ctx, num_gen = metadata.num_ctx_tokens, metadata.num_tokens - metadata.num_ctx_tokens
        if is_generation:
            return fill(metadata, q[num_ctx:], "weights", "rows", 0, num_gen)
        return fill(metadata, q, "weights", "rows", num_ctx, num_gen)


@cpu_only
def test_family_calls_over_fp8_index_keys_leave_the_query_scale_to_the_engine():
    indexer = _EngineIndexer(use_fp4=False)
    helix._take_family_indexer_calls(indexer)
    assert indexer.pre_indexer_proj("qr", "hidden") == ("q", "k", "k_scale", "weights")
    assert indexer.projected == [None]
    indexer.forward_from_projected("metadata", "hidden", ["q", "k", "k_scale", "weights"])
    assert indexer.predicted == [["q", "k", "k_scale", "weights", None]]
    assert not hasattr(indexer, "run_fp4_decode_prologue")


@cpu_only
def test_family_calls_over_fp4_index_keys_carry_the_query_scale(monkeypatch):
    indexer = _EngineIndexer(use_fp4=True)
    fused = []

    def run_fp4_decode_prologue(self, *args, **kwargs):
        fused.append((self, args, kwargs))
        return "fused"

    monkeypatch.setattr(helix.K31Indexer, "run_fp4_decode_prologue", run_fp4_decode_prologue)
    helix._take_family_indexer_calls(indexer)
    five = ["q", "k", "k_scale", "weights", "q_scale"]
    assert list(indexer.pre_indexer_proj("qr", "hidden")) == five
    assert indexer.projected == [None]
    indexer.forward_from_projected("metadata", "hidden", five)
    assert indexer.predicted == [five]
    # The fused prologue of the family ops finds the family indexer's one launch on the engine indexer.
    assert indexer.run_fp4_decode_prologue("index_q", fuse_k_norm=True) == "fused"
    assert fused == [(indexer, ("index_q",), dict(fuse_k_norm=True))]


@cpu_only
@pytest.mark.parametrize("is_generation", [None, True], ids=["mixed", "generation only"])
@pytest.mark.parametrize("use_fp4, max_next_n", [(False, 8), (True, 7)], ids=["fp8", "fp4"])
def test_decode_top_k_hook_by_index_key_type(monkeypatch, use_fp4, max_next_n, is_generation):
    """The hook takes windows of up to 8 rows per request over FP8 index keys and 7 over FP4 ones (32 index heads
    per row in the logits kernels' widest tiles, 256 and 224), and over FP4 index keys it gets the query scales of
    the rows it is called with. Over either it gets the fork event a prediction made ahead handed the metadata."""
    calls = []

    def key_shard_top_k(
        indexer_, max_rows, metadata, q, weights, rows, offset, count, q_scale=None, fork_event=None
    ):
        calls.append(
            dict(
                indexer=indexer_,
                max_rows=max_rows,
                q=q,
                rows=slice(offset, offset + count),
                q_scale=q_scale,
                fork_event=fork_event,
            )
        )
        return True

    monkeypatch.setattr(helix, "_helix_key_shard_top_k", key_shard_top_k)
    monkeypatch.setattr(helix, "_fp4_max_n_tile", lambda: 224)
    indexer = _EngineIndexer(use_fp4)
    helix._take_family_indexer_calls(indexer)
    helix._take_helix_decode_top_k(indexer)
    # 3 context rows ahead of 6 generation rows, of the family's metadata: a prediction handed it its fork event.
    md = bare(
        K31HelixDSAMetadata, num_ctx_tokens=3, num_tokens=9, helix_spec_row_kv_lens=lambda n: None
    )
    md.hand_helix_fork_event("the fork event")
    q, q_scale = torch.arange(9), torch.arange(9) + 100
    intermediates = [q, "k", "k_scale", "weights"] + ([q_scale] if use_fp4 else [])
    assert indexer.forward_from_projected(md, "hidden", intermediates, is_generation) is True
    (call,) = calls
    assert call["indexer"] is indexer and call["max_rows"] == max_next_n
    assert torch.equal(call["q"][call["rows"]], q[3:])
    assert call["fork_event"] == "the fork event"
    if use_fp4:
        assert torch.equal(call["q_scale"][call["rows"]], q_scale[3:])
    else:
        assert call["q_scale"] is None
    # The scale and the event are the call's: nothing of them outlives the call.
    indexer._fill_decode_topk(md, q, "weights", "rows", 3, 6)
    assert calls[-1]["q_scale"] is None and calls[-1]["fork_event"] is None


# --- the attention call and a prediction made ahead of it ---


class _PredictingBackend:
    """The engine backend's two calls the Helix attention makes: ``forward`` asks ``sparse_attn_predict`` for the
    call's sparse indices, as the engine's ``prepare_sparse_runtime_params`` does."""

    def __init__(self) -> None:
        self.own = []
        self.attended = []
        self.fail = False

    def sparse_attn_predict(self, q, k, metadata, forward_args):
        self.own.append(
            (
                metadata._token_sparse_call,
                forward_args.attention_input_type,
                forward_args.sparse_backend_args,
            )
        )
        return (torch.full((q.shape[0], 2), len(self.own)), None)

    def forward(self, q, k, v, metadata, forward_args=None):
        assert k is None and v is None and metadata._token_sparse_call
        if self.fail:
            raise RuntimeError("the attention failed")
        self.attended.append(self.sparse_attn_predict(q, k, metadata, forward_args))
        return q


def _predicting_mla(monkeypatch):
    backend = _PredictingBackend()
    helix._take_predicted_top_k(backend)
    # The CP combine is the exchange test's (test_modeling_v2_helix): this rank's partial passes through.
    monkeypatch.setattr(helix, "helix_target_combine", lambda partial, *args: partial)
    mla = SimpleNamespace(
        mqa=backend,
        num_heads_attn=4,
        num_heads_tp=3,
        kv_lora_rank=8,
        mapping=None,
        aux_stream=None,
        ln_events=None,
    )
    return mla, backend, bare(K31HelixDSAMetadata)


_GENERATION = dict(attention_input_type=AttentionInputType.generation_only)


@cpu_only
def test_attention_call_predicts_without_a_prediction_made_ahead(monkeypatch):
    mla, backend, md = _predicting_mla(monkeypatch)
    q = torch.zeros(5, 6)
    assert backend._k31_predicted_topk is None
    assert helix.helix_mla_attention(mla, q, md, sparse_backend_args="args", **_GENERATION) is q
    # One prediction, inside the call, with the call's forward arguments.
    assert backend.own == [(True, AttentionInputType.generation_only, "args")]
    assert torch.equal(backend.attended[0][0], torch.full((5, 2), 1))


@cpu_only
def test_attention_call_takes_the_prediction_made_ahead(monkeypatch):
    mla, backend, md = _predicting_mla(monkeypatch)
    q = torch.zeros(5, 6)
    predicted = helix.helix_mla_predict(mla, q, md, sparse_backend_args="args", **_GENERATION)
    # The backend's own prediction, as a token-sparse call of the step makes it; the mark does not outlive it.
    assert backend.own == [(True, AttentionInputType.generation_only, "args")]
    assert not md._token_sparse_call and backend._k31_predicted_topk is None

    out = helix.helix_mla_attention(
        mla, q, md, predicted=predicted, sparse_backend_args="args", **_GENERATION
    )
    assert out is q
    # The call attended over the prediction made ahead: the same object, and no second prediction.
    assert backend.attended[0] is predicted and len(backend.own) == 1
    # The prediction served that call only: the next one predicts.
    assert backend._k31_predicted_topk is None
    helix.helix_mla_attention(mla, q, md, sparse_backend_args="args", **_GENERATION)
    assert len(backend.own) == 2 and torch.equal(backend.attended[1][0], torch.full((5, 2), 2))


@cpu_only
def test_the_partials_take_the_prediction_made_ahead(monkeypatch):
    # The call of a target that combines the partials itself (helix_mla_partials, then its own combine).
    mla, backend, md = _predicting_mla(monkeypatch)
    q = torch.zeros(5, 6)
    predicted = helix.helix_mla_predict(mla, q, md, sparse_backend_args="args", **_GENERATION)
    partial, stats = helix.helix_mla_partials(
        mla, q, md, predicted=predicted, sparse_backend_args="args", **_GENERATION
    )
    assert partial is q and tuple(stats.shape) == (5, 4, 2)
    assert backend.attended[0] is predicted and len(backend.own) == 1
    assert backend._k31_predicted_topk is None and not md._token_sparse_call


@cpu_only
def test_a_failed_attention_call_drops_the_prediction_made_ahead(monkeypatch):
    mla, backend, md = _predicting_mla(monkeypatch)
    q = torch.zeros(5, 6)
    predicted = helix.helix_mla_predict(mla, q, md, sparse_backend_args="args", **_GENERATION)
    backend.fail = True
    with pytest.raises(RuntimeError, match="the attention failed"):
        helix.helix_mla_attention(mla, q, md, predicted=predicted, **_GENERATION)
    assert backend._k31_predicted_topk is None and not md._token_sparse_call


# --- the event a prediction made ahead records for its caller's other work ---


class _HookBackend:
    """The engine backend's prediction of a generation-only call of a layer with an indexer: the indexer asks its
    decode Top-K hook as the Helix attention installs it (``_helix_key_shard_top_k``, with ``max_next_n`` rows per
    request, over FP4 index keys the query scales, and the fork event the metadata was handed) and, where the hook
    leaves the step to it, its decode branch scores the rows."""

    def __init__(self, launches: list, rows: int, max_next_n: int = 8, fp4: bool = False) -> None:
        self.launches = launches
        self.rows = rows
        self.max_next_n = max_next_n
        self.q_scale = torch.zeros(4 + rows, 2) if fp4 else None
        self.indexer = SimpleNamespace(layer_idx=0)

    def sparse_attn_predict(self, q, k, metadata, forward_args):
        rows = self.rows
        taken = helix._helix_key_shard_top_k(
            self.indexer,
            self.max_next_n,
            metadata,
            torch.zeros(4 + rows, 2, 4),
            torch.zeros(4 + rows, 2),
            torch.zeros(4 + rows, 2048, dtype=torch.int32),
            4,
            rows,
            self.q_scale,
            fork_event=metadata.take_helix_fork_event(),
        )
        if not taken:
            self.launches.append("decode branch")
        return taken


def _fork_event_step(monkeypatch, push_first: bool = False, **backend):
    """A verify step the key-sharded merge serves, its launches logged in order among the records of the fork event
    a prediction is handed: (the MLA, the step's metadata, the event, the log). With ``push_first`` the group
    agreed on the push-first form, which serves the step."""
    md, rows = _noop_step(True, _helix_rows_set=False)
    step = _KeyShardStep(monkeypatch, rows)
    launches = []
    for name, attr in (
        ("logits", "cute_dsl_fp8_paged_mqa_logits"),
        ("logits", "_fp4_paged_mqa_logits_into"),
        ("top_k", "rubin_topk_decode_cute"),
        ("pack", "rubin_dsa_key_shard_pack"),
        ("merge", "rubin_dsa_key_shard_merge"),
    ):
        monkeypatch.setattr(helix, attr, lambda *args, _name=name, **kwargs: launches.append(_name))
    if push_first:
        step.shard.push_first = "the form the group agreed on"

        def push_first_step(shard, *args):
            launches.append("push and merge")
            return True

        monkeypatch.setattr(helix, "helix_key_shard_push_first_step", push_first_step)
    event = SimpleNamespace(record=lambda: launches.append("event"))
    mla = SimpleNamespace(mqa=_HookBackend(launches, rows, **backend))
    return mla, md, event, launches


@cpu_only
@pytest.mark.parametrize("fp4", [False, True], ids=["fp8 index keys", "fp4 index keys"])
def test_the_key_shard_merge_records_the_event_behind_its_logits(monkeypatch, fp4):
    """The logits take every SM, so work launched with them queues with them: what waits for the event starts
    behind the logits and runs beside the local Top-K, the push and the merge."""
    mla, md, event, launches = _fork_event_step(monkeypatch, fp4=fp4)
    q = torch.zeros(6, 6)
    assert helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION) is True
    assert launches == ["logits", "event", "top_k", "pack", "merge"]
    # Recorded once, by that prediction only: the same launches without it, from a caller that hands no event
    # and from the attention call's own prediction.
    assert md.take_helix_fork_event() is None and not md._token_sparse_call
    launches.clear()
    assert helix.helix_mla_predict(mla, q, md, **_GENERATION) is True
    assert mla.mqa.sparse_attn_predict(q, None, md, None) is True
    assert launches == ["logits", "top_k", "pack", "merge"] * 2


@cpu_only
def test_the_push_first_step_follows_the_event_behind_the_logits(monkeypatch):
    """Where the group agreed on the push-first form, the push and the merge are one launch: what waits for the
    event still starts behind the logits, and runs beside the local Top-K and that launch."""
    mla, md, event, launches = _fork_event_step(monkeypatch, push_first=True)
    q = torch.zeros(6, 6)
    assert helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION) is True
    assert launches == ["logits", "event", "top_k", "push and merge"]
    assert md.take_helix_fork_event() is None and not md._token_sparse_call
    # The same launches from a caller that hands no event.
    launches.clear()
    assert helix.helix_mla_predict(mla, q, md, **_GENERATION) is True
    assert launches == ["logits", "top_k", "push and merge"]


@cpu_only
@pytest.mark.parametrize(
    "left", ["a window wider than the hook's tile", "no workspace in a capture"]
)
def test_a_step_left_to_the_decode_branch_records_the_event_ahead_of_it(monkeypatch, left):
    """The step's metadata names the key-sharded merge, and the hook leaves the step to the decode branch after
    all: it launches nothing, and records the event ahead of that branch's logits."""
    wide = left.startswith("a window")
    mla, md, event, launches = _fork_event_step(monkeypatch, max_next_n=1 if wide else 8)
    if not wide:
        monkeypatch.setattr(helix, "_helix_key_shard", lambda metadata, top_k: None)
    q = torch.zeros(6, 6)
    assert helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION) is False
    assert launches == ["event", "decode branch"]
    assert md.take_helix_fork_event() is None


@cpu_only
@pytest.mark.parametrize("why", ["a layer that shares a Top-K", "a step of the all-gather merge"])
def test_a_prediction_with_no_key_shard_logits_ahead_records_the_event_first(monkeypatch, why):
    """No logits of the key-sharded merge are ahead: the event is recorded before the prediction's first launch,
    where a caller that hands no event forks, so the caller's other work runs beside every launch of the
    prediction as it did. Nothing is left for the hook or for the end of the prediction to record."""
    shares = why.startswith("a layer")
    mla, backend, md = _predicting_mla(monkeypatch)
    backend.indexer = None if shares else SimpleNamespace(layer_idx=0)
    md.helix_key_shard_next_n = 2 if shares else 0
    records = []
    predict = backend.sparse_attn_predict

    def predicting(q, k, metadata, forward_args):
        # What the hook's call would take of the metadata.
        records.append(("handed", metadata.take_helix_fork_event()))
        return predict(q, k, metadata, forward_args)

    backend.sparse_attn_predict = predicting
    event = SimpleNamespace(record=lambda: records.append(("event", len(backend.own))))
    q = torch.zeros(5, 6)
    predicted = helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION)
    assert torch.equal(predicted[0], torch.full((5, 2), 1))
    assert records == [("event", 0), ("handed", None)]
    assert md.take_helix_fork_event() is None and not md._token_sparse_call


@cpu_only
@pytest.mark.parametrize("fails", [False, True], ids=["predicted", "failed"])
def test_a_prediction_that_never_asks_the_merge_records_the_event_before_it_returns(
    monkeypatch, fails
):
    """A step whose metadata names the key-sharded merge, of a layer with an indexer, whose hook is never asked (a
    reused Top-K, a prediction that fails before it asks): the prediction records the event it still holds once
    the backend's call is over. The caller's other work waits for it, and the next prediction must not find it."""
    mla, backend, md = _predicting_mla(monkeypatch)
    backend.indexer = SimpleNamespace(layer_idx=0)
    md.helix_key_shard_next_n = 2
    records = []
    event = SimpleNamespace(record=lambda: records.append(len(backend.own)))
    q = torch.zeros(5, 6)
    if fails:
        predict = backend.sparse_attn_predict

        def failed(q, k, metadata, forward_args):
            raise RuntimeError("the prediction failed")

        backend.sparse_attn_predict = failed
        with pytest.raises(RuntimeError, match="the prediction failed"):
            helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION)
        backend.sparse_attn_predict = predict
        assert records == [0]
    else:
        predicted = helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION)
        assert torch.equal(predicted[0], torch.full((5, 2), 1))
        # After the backend's prediction, once.
        assert records == [1]
    assert md.take_helix_fork_event() is None and not md._token_sparse_call
    # A prediction without the event records nothing.
    helix.helix_mla_predict(mla, q, md, **_GENERATION)
    assert len(records) == 1


@cpu_only
def test_a_hook_that_fails_ahead_of_its_record_keeps_no_event(monkeypatch):
    """The hook's call took the event, and its logits launch fails: the failure leaves with the event unrecorded.
    Nothing waits for it (``maybe_execute_in_parallel`` leaves with the failure before its other stream waits),
    and the metadata keeps none for the next prediction, which records only its own."""
    mla, md, event, launches = _fork_event_step(monkeypatch)
    logits = helix.cute_dsl_fp8_paged_mqa_logits

    def failed(*args):
        raise RuntimeError("the logits failed")

    monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", failed)
    q = torch.zeros(6, 6)
    with pytest.raises(RuntimeError, match="the logits failed"):
        helix.helix_mla_predict(mla, q, md, fork_event=event, **_GENERATION)
    assert md.take_helix_fork_event() is None and not md._token_sparse_call
    monkeypatch.setattr(helix, "cute_dsl_fp8_paged_mqa_logits", logits)
    del launches[:]
    assert helix.helix_mla_predict(mla, q, md, **_GENERATION) is True
    assert launches == ["logits", "top_k", "pack", "merge"]


@cpu_only
def test_update_for_spec_dec_can_refresh_the_host_side_only(monkeypatch):
    """``refresh_device_metadata=False`` runs the base's invalidations and sets the host fields, without the engine's
    device-side rebuild (``on_update_kv_lens`` of the DSA metadata, the Helix ownership); the default is the
    engine's refresh."""
    calls = []

    class _Engine:
        def update_for_spec_dec(self):
            calls.append("engine refresh")

        def on_update_kv_lens(self, skip_indexer_schedule=False):
            calls.append("device rebuild")

        def _invalidate_pool_view_cache(self):
            calls.append("pool view")

    class _Metadata(helix.HelixDSAMetadataMixin, _Engine):
        pass

    monkeypatch.setattr(
        TrtllmAttentionMetadata, "update_for_spec_dec", lambda self: calls.append("base state")
    )
    monkeypatch.setattr(
        TrtllmAttentionMetadata, "on_update_kv_lens", lambda self: calls.append("base kv lens")
    )
    metadata = _Metadata.__new__(_Metadata)
    metadata.max_ctx_kv_len, metadata.num_ctx_cached_tokens, metadata.max_gen_seq_len = 9, 4, 3

    # Either refresh is for a draft forward, whose KV lengths differ: the no-op rows a merge of the target
    # forward handed its combine do not reach it.
    metadata.hand_helix_noop_rows(torch.zeros(2, dtype=torch.bool))
    metadata.update_for_spec_dec()
    assert calls == ["engine refresh"]
    assert metadata.max_gen_seq_len == 3
    assert metadata.take_helix_noop_rows(2) is None

    calls.clear()
    metadata.hand_helix_noop_rows(torch.zeros(2, dtype=torch.bool))
    metadata.update_for_spec_dec(refresh_device_metadata=False)
    assert metadata.take_helix_noop_rows(2) is None
    assert calls == ["base state", "base kv lens", "pool view"]
    assert (metadata.max_ctx_kv_len, metadata.num_ctx_cached_tokens, metadata.max_gen_seq_len) == (
        0,
        0,
        1,
    )

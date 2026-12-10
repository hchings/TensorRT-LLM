# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the general targets' key-sharded decode Top-K under Helix (``ops/attention/helix.py``) on one tray
of four GPUs.

Four MPI ranks of a Helix CP 4 group run decode steps as a Helix generation server does. Every rank rebuilds the
whole group's index keys, queries and weights from one seed, keeps the keys of its own pages (page ``g`` of a
request on rank ``g % 4``) in a paged index-key cache, decides the step as the Helix DSA metadata does and makes
the engine indexer's ``_fill_decode_topk`` call.
Its rows and kept counts must equal the merge entry's reference over every rank's exact local logits, bit for bit:
on a plain decode step and on verify windows, behind a context request's rows, with requests shorter than the
Top-K and requests some ranks hold no key of, and with short requests only (three of the four ranks then hold no
key at all). A second step runs through the same workspace. The same holds in a deployment that opts in to the GVR
local Top-K, over a workspace whose rows can hold a long request and with the steps run as a decode graph captured
for long requests runs them: a step of up to 12 rows then takes its local Top-K on the deterministic GVR, a larger
one on the radix kernel.

Over FP4 index keys (``sparse_attention_config.indexer_k_dtype: fp4``) the same steps score with the engine's CuTe
DSL FP4 paged logits, written into the merge workspace: the workspace's logits must equal, bit for bit, the logits
of the engine's FP4 op that the all-gather path calls on the same inputs (and the exact values), and the rows and
kept counts the merge entry's reference. A window wider than the FP4 logits tile is left to the all-gather path.

MPI-spawning: under srun the pool hangs, so run it under ``mpirun -n 1`` without the Slurm/PMIx environment.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../.."]
from _k31_utils import (  # noqa: E402 — needs the path declared above
    on_ranks,
    pickle_by_value,
    run_per_rank,
)

pickle_by_value(__name__)

WORLD = 4
PAGE = 64
HEADS, DIM = 32, 128
TOP_K = 2048
#: Keys of each generation request over the whole group, the step's new tokens included: more than the Top-K;
#: fewer; two keys on rank 1 and none on ranks 2 and 3; one page (rank 0 only); barely more keys than a window
#: has rows.
_LENS = (9000, 300, 66, 40, 9)
#: Short requests only, each on one page: rank 0 holds every key, the other ranks none.
_SHORT_LENS = (40, 9, 30)
#: Two requests, so that a verify window of 5 rows is a step of 10: on every rank one has more keys than the local
#: Top-K keeps and the other fewer.
_TWO_LENS = (9000, 300)
#: The largest step, in rows, whose local Top-K can run on the GVR (``helix._KEY_SHARD_GVR_MAX_ROWS``).
_GVR_ROWS = 12
#: Pages of a sequence on a rank whose workspace rows can hold a long request (``helix._KEY_SHARD_GVR_MIN_KEYS``).
_LONG_BLOCKS = 320
#: Rows of the context request ahead of the generation rows.
_CTX_ROWS = 3
#: The widest verify window of the server (1 + max draft), which sizes the workspace.
_MAX_NEXT_N = 8
#: The widest verify window the key-sharded Top-K takes over FP4 index keys: 7 rows x 32 heads fill the FP4 logits
#: kernel's widest tile (224).
_FP4_MAX_NEXT_N = 7
#: The values of an FP4 (E2M1) code's low three bits; bit 3 is the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
pytestmark = on_ranks(WORLD, 103, 107, cutedsl=True)


def _group_step(lens: tuple, next_n: int, seed: int):
    """The step's inputs over the whole group: each generation request's keys ``[len, 128]`` and scales ``[len]``,
    and the generation rows' queries ``[rows, 32, 128]`` and weights ``[rows, 32]``. Small integers, power-of-two
    scales and weights in sixteenths: every logit is an exact fp32 value, and equal scores occur."""
    gen = torch.Generator().manual_seed(seed)
    keys = [torch.randint(-3, 4, (n, DIM), generator=gen).float() for n in lens]
    scales = [torch.pow(2.0, torch.randint(-6, 2, (n,), generator=gen).float()) for n in lens]
    rows = len(lens) * next_n
    q = torch.randint(-3, 4, (rows, HEADS, DIM), generator=gen).float()
    w = torch.randint(-3, 4, (rows, HEADS), generator=gen).float() / 16
    return keys, scales, q, w


def _e2m1(codes: torch.Tensor) -> torch.Tensor:
    """The values of FP4 codes (uint8, 0..15)."""
    return torch.tensor(_E2M1)[(codes & 7).long()] * (1.0 - 2.0 * (codes >> 3).float())


def _fp4_bytes(codes: torch.Tensor) -> torch.Tensor:
    """FP4 codes ``[..., 128]`` packed two per byte ``[..., 64]``, the even element in the low nibble."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _ue8m0(exponents: torch.Tensor) -> torch.Tensor:
    """``2 ** exponents`` as the four UE8M0 bytes of a 128-wide row (one per 32 elements, here equal), one int32
    per row."""
    one = (exponents + 127).to(torch.uint8)
    return one.unsqueeze(-1).expand(*one.shape, 4).contiguous().view(torch.int32).squeeze(-1)


def _fp4_group_step(lens: tuple, next_n: int, seed: int):
    """``_group_step`` over FP4 index keys: every code of the codebook, a power-of-two scale per key and per query
    head, and weights in sixteenths, so every logit is again an exact fp32 value. Also returns the codes and the
    scale exponents: of each request's keys, and of the queries."""
    gen = torch.Generator().manual_seed(seed)
    key_codes = [torch.randint(0, 16, (n, DIM), generator=gen).to(torch.uint8) for n in lens]
    key_exps = [torch.randint(-6, 2, (n,), generator=gen) for n in lens]
    rows = len(lens) * next_n
    q_codes = torch.randint(0, 16, (rows, HEADS, DIM), generator=gen).to(torch.uint8)
    q_exps = torch.randint(-1, 1, (rows, HEADS), generator=gen)
    w = torch.randint(-3, 4, (rows, HEADS), generator=gen).float() / 16
    keys = [_e2m1(codes) for codes in key_codes]
    scales = [torch.pow(2.0, exps.float()) for exps in key_exps]
    q = _e2m1(q_codes) * torch.pow(2.0, q_exps.float()).unsqueeze(-1)
    return keys, scales, q, w, (key_codes, key_exps, q_codes, q_exps)


def _owned(length: int, rank: int) -> torch.Tensor:
    """The positions, ascending, of the keys ``rank`` holds of a request of ``length`` keys."""
    pos = torch.arange(length)
    return pos[(pos // PAGE) % WORLD == rank]


def _paged_cache(keys, scales, gen: torch.Generator):
    """An index-key cache ``[pages, 64, 1, 132]`` holding each request's keys on random pages (random bytes
    elsewhere), and its ``[requests, pages]`` table."""
    pages = [-(-k.shape[0] // PAGE) for k in keys]
    total = sum(pages) + 4
    base = torch.randint(0, 256, (total, PAGE * (DIM + 4)), generator=gen).to(torch.uint8)
    perm = torch.randperm(total, generator=gen).tolist()
    table = torch.zeros(len(keys), max(max(pages), 1), dtype=torch.int32)
    used = 0
    for b, (k, s) in enumerate(zip(keys, scales)):
        for i in range(pages[b]):
            page = perm[used]
            used += 1
            table[b, i] = page
            chunk = slice(i * PAGE, min((i + 1) * PAGE, k.shape[0]))
            count = chunk.stop - chunk.start
            base[page, : count * DIM] = (
                k[chunk].to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
            )
            base[page, PAGE * DIM : PAGE * DIM + 4 * count] = (
                s[chunk].contiguous().view(torch.uint8)
            )
    return base.cuda().view(total, PAGE, 1, DIM + 4), table.cuda()


def _fp4_paged_cache(codes, exps, gen: torch.Generator):
    """``_paged_cache`` over FP4 index keys: ``[pages, 64, 1, 68]``, a page's 64 packed bytes per key ahead of its
    4 scale bytes per key."""
    half = DIM // 2
    pages = [-(-c.shape[0] // PAGE) for c in codes]
    total = sum(pages) + 4
    base = torch.randint(0, 256, (total, PAGE * (half + 4)), generator=gen).to(torch.uint8)
    perm = torch.randperm(total, generator=gen).tolist()
    table = torch.zeros(len(codes), max(max(pages), 1), dtype=torch.int32)
    used = 0
    for b, (c, e) in enumerate(zip(codes, exps)):
        for i in range(pages[b]):
            page = perm[used]
            used += 1
            table[b, i] = page
            chunk = slice(i * PAGE, min((i + 1) * PAGE, c.shape[0]))
            count = chunk.stop - chunk.start
            base[page, : count * half] = _fp4_bytes(c[chunk]).reshape(-1)
            base[page, PAGE * half : PAGE * half + 4 * count] = (
                _ue8m0(e[chunk]).contiguous().view(torch.uint8)
            )
    return base.cuda().view(total, PAGE, 1, half + 4), table.cuda()


def _rank_step(
    lens: tuple, next_n: int, seed: int, fp4: bool = False, long_graph: bool = False
) -> dict:
    """One rank's two steps of a cell; runs inside an MPI pool worker. ``fp4``: over FP4 index keys.
    ``long_graph``: over a workspace whose rows can hold a long request, as a decode graph captured for long
    requests runs the steps."""
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
        rubin_dsa_key_shard_merge,
        rubin_dsa_key_shard_sync,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
    from tensorrt_llm.mapping import Mapping

    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    mapping = Mapping(
        world_size=WORLD,
        rank=rank,
        tp_size=1,
        cp_size=WORLD,
        cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
        gpus_per_node=WORLD,
    )
    num_gen, rows = len(lens), len(lens) * next_n
    indexer = SimpleNamespace(n_heads=HEADS, layer_idx=0)
    num_sms = torch.cuda.get_device_properties(rank).multi_processor_count
    # The rows per request the hook takes, as ``_take_helix_decode_top_k`` fixes them.
    max_next_n = (helix._fp4_max_n_tile() if fp4 else helix.MAX_N_TILE) // HEADS
    fails = []
    for step in range(2):
        if fp4:
            keys, scales, q, w, (key_codes, key_exps, q_codes, q_exps) = _fp4_group_step(
                lens, next_n, seed + step
            )
        else:
            keys, scales, q, w = _group_step(lens, next_n, seed + step)
        # What each rank holds of each request, and how much of it each row sees.
        owned = [[_owned(n, r) for n in lens] for r in range(WORLD)]
        seen = [n - next_n + t + 1 for n in lens for t in range(next_n)]
        bounds = [
            torch.tensor(
                [int((owned[r][row // next_n] < seen[row]).sum()) for row in range(rows)],
                dtype=torch.int32,
            )
            for r in range(WORLD)
        ]
        # Every rank's exact local logits, for the merge reference.
        width = max(o.numel() for per_rank in owned for o in per_rank)
        local_logits = [torch.zeros(rows, width) for _ in range(WORLD)]
        for b in range(num_gen):
            k = (keys[b].double() * scales[b].double()[:, None]).cuda()
            req = slice(b * next_n, (b + 1) * next_n)
            score = torch.einsum("thd,jd->thj", q[req].double().cuda(), k).relu()
            exact = (score * w[req].double().cuda()[:, :, None]).sum(1).float().cpu()
            for r in range(WORLD):
                local_logits[r][req, : owned[r][b].numel()] = exact[:, owned[r][b]]
        want_rows, want_counts, _ = rubin_dsa_key_shard_merge.reference(
            local_logits, bounds, rank, TOP_K, None
        )

        # This rank's step: its own keys in a paged cache, behind a context request's rows.
        gen = torch.Generator().manual_seed(seed + 100 * rank + step)
        if fp4:
            cache, table = _fp4_paged_cache(
                [key_codes[b][owned[rank][b]] for b in range(num_gen)],
                [key_exps[b][owned[rank][b]] for b in range(num_gen)],
                gen,
            )
        else:
            cache, table = _paged_cache(
                [keys[b][owned[rank][b]] for b in range(num_gen)],
                [scales[b][owned[rank][b]] for b in range(num_gen)],
                gen,
            )
        table = torch.cat([torch.zeros_like(table[:1]), table])
        local_lens = torch.tensor([o.numel() for o in owned[rank]], dtype=torch.int32).cuda()
        row_lens = torch.full((1 + rows,), -7, dtype=torch.int32, device="cuda")
        my_bounds = bounds[rank].cuda()
        metadata = SimpleNamespace(
            mapping=mapping,
            enable_helix=True,
            kv_cache_manager=SimpleNamespace(
                get_indexer_k_cache_buffers=lambda layer: cache,
                max_blocks_per_seq=_LONG_BLOCKS if long_graph else 40,
                max_draft_len=_MAX_NEXT_N - 1,
                max_total_draft_tokens=_MAX_NEXT_N - 1,
            ),
            use_cute_dsl_paged_mqa_logits=True,
            # The local Top-K kernel the step's decode graph was captured with: 1 the GVR, None no graph.
            decode_graph_variant=lambda name: 1 if long_graph else None,
            max_num_sequences=num_gen,
            _draft_sizing_cap=0,
            _indexer_compress_ratio=1,
            _tokens_per_block=PAGE,
            num_contexts=1,
            num_generations=num_gen,
            num_seqs=1 + num_gen,
            num_ctx_tokens=_CTX_ROWS,
            num_tokens=_CTX_ROWS + rows,
            is_ragged_verify=False,
            indexer_schedule_stale=False,
            # A plain decode step carries no per-token bounds: each row sees all its request's local keys.
            helix_spec_row_kv_lens=lambda n: my_bounds[:n] if next_n > 1 else None,
            helix_sparse_row_lens_dest=lambda n: row_lens[1 : 1 + n],
            gen_indexer_kv_lens_cuda_runtime=local_lens,
            indexer_k_cache_block_offsets=table,
            scheduler_metadata_buffer=get_paged_mqa_logits_metadata(
                local_lens.view(-1, 1), PAGE, num_sms
            ),
        )
        q_scale = None
        if fp4:
            # The packed FP4 queries and their scales, behind the context rows'.
            pad_q = torch.randint(0, 16, (_CTX_ROWS, HEADS, DIM), generator=gen).to(torch.uint8)
            q8 = _fp4_bytes(torch.cat([pad_q, q_codes])).view(torch.int8).cuda()
            pad_exps = torch.zeros(_CTX_ROWS, HEADS, dtype=q_exps.dtype)
            q_scale = _ue8m0(torch.cat([pad_exps, q_exps])).unsqueeze(-1).cuda()
        else:
            pad_q = torch.randint(-3, 4, (_CTX_ROWS, HEADS, DIM), generator=gen).float()
            q8 = torch.cat([pad_q, q]).to(torch.float8_e4m3fn).cuda()
        weights = torch.cat([torch.ones(_CTX_ROWS, HEADS), w]).cuda()
        out = torch.full((_CTX_ROWS + rows, TOP_K), -7, dtype=torch.int32, device="cuda")
        # The metadata's two decisions: the deployment at init, the step on every KV-length refresh.
        metadata._helix_key_shard_served = helix._helix_key_shard_served(metadata)
        metadata.helix_key_shard_next_n = helix._helix_key_shard_next_n(metadata)
        if metadata.helix_key_shard_next_n != next_n:
            fails.append(
                (step, f"step decided as {metadata.helix_key_shard_next_n} rows per request")
            )
        with torch.inference_mode():
            taken = helix._helix_key_shard_top_k(
                indexer,
                max_next_n,
                metadata,
                q8,
                weights,
                out,
                _CTX_ROWS,
                rows,
                q_scale,
            )
        torch.cuda.synchronize()
        if next_n > max_next_n:
            # A window wider than the logits tile: the hook leaves the rows to the engine's decode branch.
            if taken or not bool((out == -7).all()) or not bool((row_lens == -7).all()):
                fails.append((step, "took or wrote a window wider than the logits tile"))
            continue
        ws = helix._helix_key_shard(metadata, TOP_K).ws
        # A server's ranks meet again at the Helix exchange of the layer's attention outputs before any of them
        # scores the next layer; here they meet on the host.
        rubin_dsa_key_shard_sync(ws)
        if not taken:
            fails.append((step, "not taken"))
            continue
        if not torch.equal(out[_CTX_ROWS:].cpu(), want_rows):
            fails.append((step, "rows"))
        if not torch.equal(row_lens[1:].cpu(), want_counts):
            fails.append((step, "counts"))
        if not bool((out[:_CTX_ROWS] == -7).all()) or int(row_lens[0]) != -7:
            fails.append((step, "wrote outside the generation rows"))
        if fp4:
            # The logits of the engine's FP4 op, which the all-gather path scores with, on the same inputs.
            # `torch.ops` is a module subclass cloudpickle cannot pickle with this module's functions; reach it
            # by name.
            with torch.inference_mode():
                general = getattr(torch, "ops").trtllm.cute_dsl_fp4_paged_mqa_logits(
                    q8[_CTX_ROWS:].view(torch.uint8).view(num_gen, next_n, HEADS, DIM // 2),
                    q_scale[_CTX_ROWS:].view(num_gen, next_n, HEADS),
                    cache,
                    weights[_CTX_ROWS:],
                    local_lens,
                    table[1:],
                    metadata.scheduler_metadata_buffer,
                    ws.local_width,
                )
            # Each row's keys within its bound on this rank.
            columns = torch.arange(width, device="cuda")[None, :] < my_bounds[:, None]
            scored = ws.local_logits[:rows, :width][columns]
            if not torch.equal(scored, general[:, :width][columns]):
                fails.append((step, "logits differ from the engine's FP4 paged logits"))
            if not torch.equal(scored.cpu(), local_logits[rank][columns.cpu()]):
                fails.append((step, "logits differ from the exact values"))
    return dict(rank=rank, fails=fails)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("lens", [_LENS, _SHORT_LENS], ids=["long and short", "short only"])
@pytest.mark.parametrize("next_n", [1, 5, _MAX_NEXT_N])
def test_key_shard_top_k_over_four_cp_ranks(mpi_pool_executor, next_n, lens):
    """A plain decode step (one row per request), a verify window of 5 rows and the widest one of 8."""
    results = run_per_rank(mpi_pool_executor, _rank_step, lens, next_n, 1000 + next_n, world=WORLD)
    for r in results:
        assert not r["fails"], r


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("lens", [_LENS, _SHORT_LENS], ids=["long and short", "short only"])
@pytest.mark.parametrize("next_n", [1, 5, _FP4_MAX_NEXT_N, _MAX_NEXT_N])
def test_key_shard_top_k_over_fp4_index_keys(mpi_pool_executor, next_n, lens):
    """The same steps over FP4 index keys: a plain decode step, a verify window of 5 rows, the widest one the FP4
    logits tile holds (7), and one row more, which the hook leaves to the all-gather path."""
    results = run_per_rank(
        mpi_pool_executor, _rank_step, lens, next_n, 2000 + next_n, True, world=WORLD
    )
    for r in results:
        assert not r["fails"], r


def _rank_step_counting_kernels(lens: tuple, next_n: int, seed: int, fp4: bool = False) -> dict:
    """:func:`_rank_step` as a decode graph of long requests, with this rank's local Top-K launches counted by
    kernel; runs inside an MPI pool worker. ``fp4``: over FP4 index keys."""
    import os

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import helix

    launches = {"gvr": 0, "radix": 0}
    kernels = dict(gvr=helix.indexer_topk_decode_gvr, radix=helix.rubin_topk_decode_cute)

    def counted(name):
        def launch(*args):
            launches[name] += 1
            return kernels[name](*args)

        return launch

    # The deployment opts in to the GVR local Top-K, which is off by default.
    before = os.environ.get(helix._ENV_KEY_SHARD_GVR)
    os.environ[helix._ENV_KEY_SHARD_GVR] = "1"
    helix._helix_key_shard_gvr_enabled.cache_clear()
    try:
        # Not counted: the first step of a deployment builds the rank's workspace, which compiles the GVR's
        # launch shapes with launches of its own.
        _rank_step(lens, next_n, seed, fp4, long_graph=True)
        helix.indexer_topk_decode_gvr = counted("gvr")
        helix.rubin_topk_decode_cute = counted("radix")
        result = _rank_step(lens, next_n, seed, fp4, long_graph=True)
    finally:
        helix.indexer_topk_decode_gvr, helix.rubin_topk_decode_cute = (
            kernels["gvr"],
            kernels["radix"],
        )
        if before is None:
            del os.environ[helix._ENV_KEY_SHARD_GVR]
        else:
            os.environ[helix._ENV_KEY_SHARD_GVR] = before
        helix._helix_key_shard_gvr_enabled.cache_clear()
    return dict(result, launches=launches, gvr_device=helix.gvr_topk_device(result["rank"]))


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "next_n, fp4",
    [(1, False), (5, False), (_MAX_NEXT_N, False), (5, True)],
    ids=["1", "5", str(_MAX_NEXT_N), "5-fp4"],
)
def test_key_shard_top_k_with_the_gvr_local_top_k(mpi_pool_executor, next_n, fp4):
    """Steps of 2, 10 and 16 rows: the first two take their local Top-K on the deterministic GVR where the family
    takes that kernel (sm_103), the last one on the radix kernel, and each writes the reference's rows. The
    step of 10 rows also runs over FP4 index keys: the FP4 logits fill the workspace and the GVR selects
    from them."""
    results = run_per_rank(
        mpi_pool_executor,
        _rank_step_counting_kernels,
        _TWO_LENS,
        next_n,
        2000 + next_n,
        fp4,
        world=WORLD,
    )
    rows = len(_TWO_LENS) * next_n
    for r in results:
        assert not r["fails"], r
        kernel = "gvr" if rows <= _GVR_ROWS and r["gvr_device"] else "radix"
        # Two steps, one local Top-K launch each.
        assert r["launches"] == {"gvr": 0, "radix": 0, kernel: 2}, r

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

Every step runs on the family's Helix metadata: its merge also writes the Helix combine's no-op rows (no local KV
within a row's bound, or nothing kept), which the step's combine takes, and they must equal both the merge
reference's mask and the rows the combine computes from the same step, as it did before. The combine is the family
entry the general targets and the helix8 target's generic path call (``helix_target_combine``), over the group's
fifo v2 exchange: its sender reads the rows where the merge wrote them, every rank's partials are poisoned in its
own no-op rows, and the result must be the entry's reference and, bit for bit, the result of a second combine that
computes the rows. One cell starves a rank: none of its keys of the longest request is in a row's Top-K, so its step
has rows without local KV, rows of local KV that kept nothing, and rows that keep keys.

In a deployment that opts in to the push-first form (``ops/attention/helix_key_shard_push_first.py``) the ranks
agree on it over the workspace they build (a rank without the switch, or with another value, stops the others), a
generation-only step of up to the switch's rows then makes the push and the merge as one launch once the group has
run its shape, and writes the same rows, counts and no-op rows, which the step's combine takes as it takes the
merge's: as local indices, as the paged-pool indices of the attention call's pool view, behind the GVR local Top-K,
over FP4 index keys and with a starved rank. A larger step keeps the pack and the merge. Either kind of step,
captured in a CUDA graph on every rank and replayed, writes the rows, counts and no-op rows again.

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
#: The step's combine: real and padded attention heads (12 a rank, as a helix8 rank owns) and the latent width.
_C_HEADS, _C_PADDED, _C_LATENT = 48, 64, 512
#: Pages of a sequence on a rank whose workspace rows can hold a long request (``helix._KEY_SHARD_GVR_MIN_KEYS``).
_LONG_BLOCKS = 320
#: Rows of the context request ahead of the generation rows.
_CTX_ROWS = 3
#: The largest step, in rows, that the push-first cells' deployment runs as one launch.
_PUSH_FIRST_ROWS = 32
#: Pages of a sequence on a rank in the push-first cells, without and with the GVR local Top-K: workspaces no other
#: cell builds (the pool's workers keep theirs), so the form the group agrees on there stays with these cells.
_PUSH_FIRST_BLOCKS = 48
_PUSH_FIRST_LONG_BLOCKS = 328
#: The pool view of a push-first cell's attention call: pages of a request's table, the pool's page stride in
#: pages per layer and the layer's offset.
_POOL_PAGES, _POOL_SCALE, _POOL_LAYER = 40, 24, 7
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
    lens: tuple,
    next_n: int,
    seed: int,
    fp4: bool = False,
    long_graph: bool = False,
    starved: int = -1,
    contexts: int = 1,
    blocks: int = 0,
    paged: bool = False,
    captured: bool = False,
) -> dict:
    """One rank's two steps of a cell; runs inside an MPI pool worker. ``fp4``: over FP4 index keys.
    ``long_graph``: over a workspace whose rows can hold a long request, as a decode graph captured for long
    requests runs the steps. ``starved``: the rank whose keys of the first request score 0 where every other key
    scores above it (FP8 index keys). ``contexts``: the context requests ahead of the generation rows (1, or 0: a
    generation-only step). ``blocks``: a sequence's pages on a rank, which size the workspace (0: the cell's own).
    ``paged``: the step's attention call offers its pool view (``take_paged_top_k``), so a step in the push-first
    form writes its rows as paged-pool indices; the result counts those steps (``paged_steps``). ``captured``:
    each step is then also captured in a CUDA graph, as a decode graph holds it, and replayed. Also returns the
    kinds of rows the rank's steps held, as (no local KV within the row's bound, nothing kept)."""
    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
        helix,
        helix_key_shard_push_first,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
        HelixDSAMetadataMixin,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.rubin_dsa_key_shard import (
        rubin_dsa_key_shard_merge,
        rubin_dsa_key_shard_push_merge,
        rubin_dsa_key_shard_sync,
    )
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
    from tensorrt_llm.mapping import Mapping

    class _Metadata(HelixDSAMetadataMixin, SimpleNamespace):
        """What the step reads of a Helix DSA metadata, over the family's own token-sparse row lengths, per-token
        bounds and no-op rows."""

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
    ctx_rows = _CTX_ROWS * contexts
    paged_steps = 0
    indexer = SimpleNamespace(n_heads=HEADS, layer_idx=0)
    num_sms = torch.cuda.get_device_properties(rank).multi_processor_count
    # The rows per request the hook takes, as ``_take_helix_decode_top_k`` fixes them.
    max_next_n = (helix._fp4_max_n_tile() if fp4 else helix.MAX_N_TILE) // HEADS
    fails, kinds = [], set()
    for step in range(2):
        if fp4:
            keys, scales, q, w, (key_codes, key_exps, q_codes, q_exps) = _fp4_group_step(
                lens, next_n, seed + step
            )
        else:
            keys, scales, q, w = _group_step(lens, next_n, seed + step)
        # What each rank holds of each request, and how much of it each row sees.
        owned = [[_owned(n, r) for n in lens] for r in range(WORLD)]
        if starved >= 0:
            # No weight is negative, so no key scores below 0; the starved rank's keys of the first request are
            # zero vectors, which score exactly 0.
            w = w.abs()
            keys[0][owned[starved][0]] = 0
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
        # The reference's mask over this rank's row bounds: the Helix combine's no-op rows.
        want_rows, want_counts, want_noop = rubin_dsa_key_shard_merge.reference(
            local_logits, bounds, rank, TOP_K, bounds[rank]
        )
        kinds |= set(zip((bounds[rank] == 0).tolist(), (want_counts == 0).tolist()))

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
        table = torch.cat([torch.zeros_like(table[:contexts]), table])
        local_lens = torch.tensor([o.numel() for o in owned[rank]], dtype=torch.int32).cuda()
        row_lens = torch.full((contexts + rows,), -7, dtype=torch.int32, device="cuda")
        my_bounds = bounds[rank].cuda()
        metadata = _Metadata(
            mapping=mapping,
            enable_helix=True,
            kv_cache_manager=SimpleNamespace(
                get_indexer_k_cache_buffers=lambda layer: cache,
                max_blocks_per_seq=blocks or (_LONG_BLOCKS if long_graph else 40),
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
            num_contexts=contexts,
            num_generations=num_gen,
            num_seqs=contexts + num_gen,
            num_ctx_tokens=ctx_rows,
            num_tokens=ctx_rows + rows,
            is_ragged_verify=False,
            indexer_schedule_stale=False,
            # A plain decode step carries no per-token bounds: each row sees all its request's local keys, and
            # the combine reads its zero-KV rows from the requests' local KV lengths.
            _helix_spec_tokens_valid=next_n > 1,
            helix_kv_bounds=my_bounds,
            kv_lens_cuda=torch.cat([local_lens.new_tensor([77] * contexts), local_lens]),
            seq_lens_cuda=torch.tensor(
                [_CTX_ROWS] * contexts + [next_n] * num_gen, dtype=torch.int32, device="cuda"
            ),
            # The token-sparse rows: the context request's, then one per generation row, whose lengths the
            # merge writes.
            helix_row_kv_lens_cuda=row_lens,
            _helix_num_rows=contexts + rows,
            _helix_rows_set=False,
            gen_indexer_kv_lens_cuda_runtime=local_lens,
            indexer_k_cache_block_offsets=table,
            scheduler_metadata_buffer=get_paged_mqa_logits_metadata(
                local_lens.view(-1, 1), PAGE, num_sms
            ),
        )
        offer = None
        if paged:
            # The pool view of the step's attention call: each row's request and the requests' pool pages, one of
            # which the table does not hold. The call offers it to the indexer's fill for the length of the call.
            pool_table = torch.randperm(10_000, generator=gen)[: num_gen * _POOL_PAGES]
            pool_table = pool_table.to(torch.int32).view(num_gen, _POOL_PAGES).clone()
            pool_table[0, 1] = -1
            req_idx = (torch.arange(rows) // next_n).to(torch.int32)
            pool_view = (req_idx, pool_table, _POOL_SCALE * PAGE, _POOL_LAYER * PAGE)
            metadata._ensure_pool_view_cached = lambda: None
            metadata._cached_req_idx_gen = req_idx.cuda()
            metadata._cached_block_table_gen = pool_table.cuda()
            metadata._cached_tokens_per_block = PAGE
            metadata.kv_cache_manager.get_primary_pool_page_index_params = lambda layer: (
                _POOL_SCALE,
                _POOL_LAYER + layer,
            )
            offer = helix_key_shard_push_first._PagedTopK(
                SimpleNamespace(get_local_layer_idx=lambda metadata: 0)
            )
            indexer._k31_paged_top_k = offer
        q_scale = None
        if fp4:
            # The packed FP4 queries and their scales, behind the context rows'.
            pad_q = torch.randint(0, 16, (ctx_rows, HEADS, DIM), generator=gen).to(torch.uint8)
            q8 = _fp4_bytes(torch.cat([pad_q, q_codes])).view(torch.int8).cuda()
            pad_exps = torch.zeros(ctx_rows, HEADS, dtype=q_exps.dtype)
            q_scale = _ue8m0(torch.cat([pad_exps, q_exps])).unsqueeze(-1).cuda()
        else:
            pad_q = torch.randint(-3, 4, (ctx_rows, HEADS, DIM), generator=gen).float()
            q8 = torch.cat([pad_q, q]).to(torch.float8_e4m3fn).cuda()
        weights = torch.cat([torch.ones(ctx_rows, HEADS), w]).cuda()
        out = torch.full((ctx_rows + rows, TOP_K), -7, dtype=torch.int32, device="cuda")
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
                ctx_rows,
                rows,
                q_scale,
            )
        torch.cuda.synchronize()
        if offer is not None and offer.taken:
            # The step took the push-first form and the call's pool view: its rows are the pool rows of the
            # reference's.
            paged_steps += 1
            want_rows = rubin_dsa_key_shard_push_merge.reference(
                local_logits, bounds, rank, TOP_K, None, pool_view
            )[0]
        if next_n > max_next_n:
            # A window wider than the logits tile: the hook leaves the rows to the engine's decode branch.
            if taken or not bool((out == -7).all()) or not bool((row_lens == -7).all()):
                fails.append((step, "took or wrote a window wider than the logits tile"))
            if metadata.take_helix_noop_rows(rows) is not None:
                fails.append((step, "handed no-op rows of a step it did not take"))
            continue
        shard = helix._helix_key_shard(metadata, TOP_K)
        ws = shard.ws
        # A server's ranks meet again at the Helix exchange of the layer's attention outputs before any of them
        # scores the next layer; here they meet on the host.
        rubin_dsa_key_shard_sync(ws)
        if not taken:
            fails.append((step, "not taken"))
            continue
        if not torch.equal(out[ctx_rows:].cpu(), want_rows):
            fails.append((step, "rows"))
        if not torch.equal(row_lens[contexts:].cpu(), want_counts):
            fails.append((step, "counts"))
        if not bool((out[:ctx_rows] == -7).all()) or not bool((row_lens[:contexts] == -7).all()):
            fails.append((step, "wrote outside the generation rows"))
        # The step's combine, as the general targets and the helix8 target's generic path make it: the family entry
        # over the group's fifo v2 exchange, on the step's metadata. It takes the merge's no-op rows, once, and the
        # exchange's sender reads them where the merge wrote them. Every rank's partials are poisoned in its own
        # no-op rows (and in the padding heads), so a rank that sent a row it should not shows on every rank. A
        # second combine computes the rows from the step's bounds and kept counts, as every combine did before.
        noops = torch.stack(
            [
                rubin_dsa_key_shard_merge.reference(local_logits, bounds, r, TOP_K, bounds[r])[2]
                for r in range(WORLD)
            ]
        ).cuda()
        group_gen = torch.Generator(device="cuda").manual_seed(seed + 31 * step)
        partials = torch.randn(
            WORLD, rows, _C_PADDED, _C_LATENT, generator=group_gen, device="cuda"
        ).bfloat16()
        stats = torch.randn(WORLD, rows, _C_PADDED, 2, generator=group_gen, device="cuda")
        stats[..., 1] = stats[..., 1].abs() + 1
        partials[noops] = float("nan")
        partials[:, :, _C_HEADS:] = float("nan")
        reference_stats = stats[:, :, :_C_HEADS].clone()
        reference_stats[..., 0].masked_fill_(noops[:, :, None], -torch.inf)
        reference_stats[..., 1].masked_fill_(noops[:, :, None], 0)
        # What the exchange is given as its no-op rows, call by call.
        given = []
        post_process = helix._helix_post_process

        def spied(*args, zero_kv_mask=None, **kwargs):
            given.append(zero_kv_mask)
            return post_process(*args, zero_kv_mask=zero_kv_mask, **kwargs)

        helix._helix_post_process = spied
        try:
            with torch.inference_mode():
                expected = helix.helix_target_combine.reference(
                    partials[:, :, :_C_HEADS], reference_stats, rank
                )
                combined = [
                    helix.helix_target_combine(
                        partials[rank].flatten(1),
                        stats[rank],
                        mapping,
                        _C_HEADS,
                        _C_LATENT,
                        metadata,
                        None,
                        None,
                    ).clone()
                    for _ in range(2)
                ]
        finally:
            helix._helix_post_process = post_process
        torch.cuda.synchronize()
        merged, computed = given
        if merged.data_ptr() != shard.noop_rows.data_ptr():
            fails.append((step, "the combine did not take the merge's no-op rows"))
        if computed.data_ptr() == shard.noop_rows.data_ptr():
            fails.append((step, "a second combine took the merge's no-op rows"))
        if merged.shape != (rows,) or not torch.equal(merged, computed):
            fails.append((step, "the merge's no-op rows are not the combine's"))
        if not torch.equal(merged.cpu(), want_noop):
            fails.append((step, "no-op rows"))
        # The rows some rank contributes to; a row no rank holds a key of has no combine to speak of.
        live = ~noops.all(0)
        if not bool(live.any()):
            fails.append((step, "no row with a contribution"))
        first, second = (c.view_as(expected)[live] for c in combined)
        if not torch.allclose(first.float(), expected[live].float(), atol=0.02, rtol=0.02):
            fails.append((step, "the combine over the merge's no-op rows is not the reference"))
        if not torch.equal(first, second):
            fails.append((step, "the combines over the merge's and the computed no-op rows differ"))
        if captured:
            # The step as a decode graph holds it: its launches captured, then replayed over outputs that show a
            # row the replay left unwritten. The ranks replay together, as the steps of a server's ranks do.
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(graph):
                helix._helix_key_shard_top_k(
                    indexer, max_next_n, metadata, q8, weights, out, ctx_rows, rows, q_scale
                )
            handed = metadata.take_helix_noop_rows(rows)
            with torch.inference_mode():
                out.fill_(-7)
                row_lens.fill_(-7)
                shard.noop_rows[:rows].copy_(~want_noop.cuda())
            torch.cuda.synchronize()
            rubin_dsa_key_shard_sync(ws)
            graph.replay()
            torch.cuda.synchronize()
            rubin_dsa_key_shard_sync(ws)
            if handed is None or handed.data_ptr() != shard.noop_rows.data_ptr():
                fails.append((step, "the captured step handed no no-op rows"))
            if not torch.equal(out[ctx_rows:].cpu(), want_rows):
                fails.append((step, "the replay's rows"))
            if not torch.equal(row_lens[contexts:].cpu(), want_counts):
                fails.append((step, "the replay's counts"))
            if not torch.equal(shard.noop_rows[:rows].cpu(), want_noop):
                fails.append((step, "the replay's no-op rows"))
        if fp4:
            # The logits of the engine's FP4 op, which the all-gather path scores with, on the same inputs.
            # `torch.ops` is a module subclass cloudpickle cannot pickle with this module's functions; reach it
            # by name.
            with torch.inference_mode():
                general = getattr(torch, "ops").trtllm.cute_dsl_fp4_paged_mqa_logits(
                    q8[ctx_rows:].view(torch.uint8).view(num_gen, next_n, HEADS, DIM // 2),
                    q_scale[ctx_rows:].view(num_gen, next_n, HEADS),
                    cache,
                    weights[ctx_rows:],
                    local_lens,
                    table[contexts:],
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
    return dict(rank=rank, fails=fails, kinds=sorted(kinds), paged_steps=paged_steps)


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


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("next_n", [1, 5])
def test_key_shard_top_k_with_a_rank_that_keeps_nothing(mpi_pool_executor, next_n):
    """Rank 2 holds a quarter of the longest request's keys, and every other rank's keys of it score higher: the
    rows of that request keep nothing on rank 2. With the requests it holds no key of and the one it keeps keys
    of, its step has every kind of row of the Helix combine, and the merge's no-op rows are the combine's on every
    rank."""
    results = run_per_rank(
        mpi_pool_executor, _rank_step, _LENS, next_n, 3000 + next_n, False, False, 2, world=WORLD
    )
    for r in results:
        assert not r["fails"], r
    # (no local KV within the row's bound, nothing kept)
    starved = next(r for r in results if r["rank"] == 2)
    assert {(False, False), (False, True), (True, True)} <= {tuple(k) for k in starved["kinds"]}, (
        starved
    )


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


def _rank_step_push_first(
    lens: tuple,
    next_n: int,
    seed: int,
    paged: bool = False,
    gvr: bool = False,
    starved: int = -1,
    fp4: bool = False,
) -> dict:
    """:func:`_rank_step` on generation-only steps of a deployment that opts in to the push-first form (with
    ``gvr`` also to the GVR local Top-K, the steps run as a decode graph of long requests runs them; with ``fp4``
    over FP4 index keys), twice; runs inside an MPI pool worker. The first call builds the group's workspace where
    no cell before it did, and runs a new shape's first step as the pack and the merge; the second call's launches
    are counted, each step made eagerly and then captured in a CUDA graph and replayed. Each step's combine takes
    the no-op rows of whichever launch wrote them, and a replay writes them again (:func:`_rank_step`)."""
    import os

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
        helix,
        helix_key_shard_push_first,
    )

    launches = {"pack": 0, "merge": 0, "push_merge": 0, "gvr": 0, "radix": 0}
    owners = dict(
        pack=(helix, "rubin_dsa_key_shard_pack"),
        merge=(helix, "rubin_dsa_key_shard_merge"),
        push_merge=(helix_key_shard_push_first, "rubin_dsa_key_shard_push_merge"),
        gvr=(helix, "indexer_topk_decode_gvr"),
        radix=(helix, "rubin_topk_decode_cute"),
    )
    originals = {name: getattr(*owner) for name, owner in owners.items()}

    def counted(name):
        def launch(*args, **kwargs):
            launches[name] += 1
            return originals[name](*args, **kwargs)

        return launch

    # The deployment's switches, off by default, and their readers, which read once.
    switches = {helix_key_shard_push_first.ENV_PUSH_FIRST_MAX_ROWS: str(_PUSH_FIRST_ROWS)}
    if gvr:
        switches[helix._ENV_KEY_SHARD_GVR] = "1"
    readers = (
        helix_key_shard_push_first.helix_key_shard_push_first_max_rows,
        helix._helix_key_shard_gvr_enabled,
    )
    before = {name: os.environ.get(name) for name in switches}
    os.environ.update(switches)
    for reader in readers:
        reader.cache_clear()
    blocks = _PUSH_FIRST_LONG_BLOCKS if gvr else _PUSH_FIRST_BLOCKS
    try:
        first = _rank_step(lens, next_n, seed, fp4, gvr, starved, 0, blocks, paged)
        for name, (module, attribute) in owners.items():
            setattr(module, attribute, counted(name))
        result = _rank_step(lens, next_n, seed + 10, fp4, gvr, starved, 0, blocks, paged, True)
    finally:
        for name, (module, attribute) in owners.items():
            setattr(module, attribute, originals[name])
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
        for reader in readers:
            reader.cache_clear()
    return dict(
        result,
        fails=first["fails"] + result["fails"],
        launches=launches,
        gvr_device=helix.gvr_topk_device(result["rank"]),
    )


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("lens", [_LENS, _SHORT_LENS], ids=["long and short", "short only"])
@pytest.mark.parametrize(
    "next_n, paged",
    [(1, False), (1, True), (5, True), (_MAX_NEXT_N, True)],
    ids=["1", "1-paged", "5-paged", f"{_MAX_NEXT_N}-paged"],
)
def test_key_shard_top_k_in_the_push_first_form(mpi_pool_executor, next_n, paged, lens):
    """Generation-only steps of 3 to 40 rows in a deployment that opts in to the push-first form: a step of up to
    32 rows makes the push and the merge as one launch once the group has run its shape, a larger one keeps the
    pack and the merge, and each writes the reference's rows and counts, as local indices or as the paged-pool
    indices of the attention call's pool view, and the no-op rows its combine takes; captured in a CUDA graph,
    it replays them."""
    results = run_per_rank(
        mpi_pool_executor, _rank_step_push_first, lens, next_n, 3000 + next_n, paged, world=WORLD
    )
    fused = len(lens) * next_n <= _PUSH_FIRST_ROWS
    for r in results:
        assert not r["fails"], r
        # Two steps, each eager and captured: one launch each in place of the pack and the merge, or the pack and
        # the merge as before.
        launches = (
            dict(pack=0, merge=0, push_merge=4) if fused else dict(pack=4, merge=4, push_merge=0)
        )
        assert r["launches"] == dict(launches, gvr=0, radix=4), r
        assert r["paged_steps"] == (2 if fused and paged else 0), r


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_key_shard_top_k_in_the_push_first_form_with_the_gvr_local_top_k(mpi_pool_executor):
    """A step of 10 rows in a deployment that opts in to both: its local Top-K on the deterministic GVR where the
    family takes that kernel (sm_103), then the one launch, which writes the reference's rows as paged-pool
    indices."""
    results = run_per_rank(
        mpi_pool_executor, _rank_step_push_first, _TWO_LENS, 5, 3100, True, True, world=WORLD
    )
    for r in results:
        assert not r["fails"], r
        kernel = "gvr" if r["gvr_device"] else "radix"
        assert r["launches"] == {
            "pack": 0,
            "merge": 0,
            "push_merge": 4,
            "gvr": 0,
            "radix": 0,
            kernel: 4,
        }, r
        assert r["paged_steps"] == 2, r


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize("next_n", [1, 5])
def test_key_shard_top_k_in_the_push_first_form_with_a_rank_that_keeps_nothing(
    mpi_pool_executor, next_n
):
    """The starved rank of :func:`test_key_shard_top_k_with_a_rank_that_keeps_nothing` in the push-first form: its
    steps of 5 and 25 rows hold every kind of row of the Helix combine, the one launch writes the no-op rows on
    every rank, and each rank's combine takes them."""
    results = run_per_rank(
        mpi_pool_executor,
        _rank_step_push_first,
        _LENS,
        next_n,
        3200 + next_n,
        True,
        False,
        2,
        world=WORLD,
    )
    for r in results:
        assert not r["fails"], r
        assert r["launches"] == dict(pack=0, merge=0, push_merge=4, gvr=0, radix=4), r
        assert r["paged_steps"] == 2, r
    # (no local KV within the row's bound, nothing kept)
    starved = next(r for r in results if r["rank"] == 2)
    assert {(False, False), (False, True), (True, True)} <= {tuple(k) for k in starved["kinds"]}, (
        starved
    )


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
def test_key_shard_top_k_in_the_push_first_form_over_fp4_index_keys(mpi_pool_executor):
    """Verify windows of 5 rows over FP4 index keys in the push-first form: the logits are the engine's FP4 paged
    logits, and the one launch writes the reference's rows as paged-pool indices, the counts and the no-op rows,
    eagerly and replayed from a captured step."""
    results = run_per_rank(
        mpi_pool_executor,
        _rank_step_push_first,
        _LENS,
        5,
        3300,
        True,
        False,
        -1,
        True,
        world=WORLD,
    )
    for r in results:
        assert not r["fails"], r
        assert r["launches"] == dict(pack=0, merge=0, push_merge=4, gvr=0, radix=4), r
        assert r["paged_steps"] == 2, r


def _rank_push_first_agreement(switches: tuple, blocks: int) -> dict:
    """Build the group's key-sharded workspace as the group's first decode step does, this rank running with its
    entry of ``switches`` (the push-first switch's value; None: without the switch); runs inside an MPI pool
    worker. The outcome: the rows the agreed form serves, "no form", or the error's text."""
    import os

    import tensorrt_llm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
        helix,
        helix_key_shard_push_first,
    )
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
    # What the workspace's size is read from: 8 rows of ``blocks`` pages, a workspace no other cell builds.
    metadata = SimpleNamespace(
        mapping=mapping,
        kv_cache_manager=SimpleNamespace(max_blocks_per_seq=blocks, max_draft_len=0),
        max_num_sequences=8,
        _draft_sizing_cap=0,
    )
    name = helix_key_shard_push_first.ENV_PUSH_FIRST_MAX_ROWS
    reader = helix_key_shard_push_first.helix_key_shard_push_first_max_rows
    before = os.environ.get(name)
    if switches[rank] is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = switches[rank]
    reader.cache_clear()
    try:
        form = helix._helix_key_shard(metadata, TOP_K).push_first
        outcome = "no form" if form is None else f"rows {form.rows}"
    except RuntimeError as error:
        outcome = str(error)
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before
        reader.cache_clear()
    return dict(rank=rank, outcome=outcome)


@pytest.mark.gpu4
@pytest.mark.parametrize("mpi_pool_executor", [WORLD], indirect=True)
@pytest.mark.parametrize(
    "switches, blocks",
    [(("6", "6", "6", "6"), 50), (("6", "6", None, "6"), 51), (("6", "12", "6", "6"), 52)],
    ids=["the same on every rank", "a rank without the switch", "a rank with another value"],
)
def test_the_push_first_switch_over_four_cp_ranks(mpi_pool_executor, switches, blocks):
    """Every rank writes its switch into the group's workspace ahead of the builder's barrier and reads every
    rank's after it: the group agrees on the form, or the ranks that run with the switch stop, naming the variable
    and the ranks that differ. A rank without the switch builds the workspace as it always did."""
    results = run_per_rank(
        mpi_pool_executor, _rank_push_first_agreement, switches, blocks, world=WORLD
    )
    for r in results:
        mine = switches[r["rank"]]
        differ = ", ".join(
            f"rank {rank}: {'unset' if value is None else value}"
            for rank, value in enumerate(switches)
            if value != mine
        )
        if mine is None:
            assert r["outcome"] == "no form", r
        elif not differ:
            assert r["outcome"] == "rows 6", r
        else:
            assert r["outcome"] == (
                "TRTLLM_K31_HELIX_KEY_SHARD_PUSH_FIRST_MAX_ROWS must be the same on every rank of a Helix CP "
                f"group: rank {r['rank']} runs with {mine}, {differ} (unset: the rank runs without it, or built "
                "a key-sharded workspace of another size)"
            ), r

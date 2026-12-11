# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Helix rank's sparse MLA call of a Kimi K3.1 decode step at the op level, as a script for a process of its own.

The attention op reads the deterministic attention settings once per process, so
``test_modeling_v2_helix8_one_block_attention`` runs the calls here, in a child that holds
``FORCE_ATTENTION_KERNEL_DETERMINISTIC=1`` as the settings' launches do, and reads the line of JSON it prints.

The call is the one the helix8 target's backend makes under Helix (``ops/attention/helix``): one row per generation
token, 128 attended heads of which 96 hold a query, E4M3 queries (576 wide) over a paged E4M3 latent pool, 512-wide
partials, each row's kept keys as pool-token indices (ascending, then -1) with the kept count as its device length
and, as its host bound, the Top-K width or the keys a shorter request holds on the rank. ``limit`` is the carrier's
``max_num_ctas_per_seq_kv``: None as the op is called without the settings, 1 as the target calls it under them.

    _helix8_sparse_mla_step.py ATOL RTOL

Prints ``RESULT <json>``. For three sets of inputs (rows that keep 0 to 512 keys under the Top-K bound, at the top
level; ``long``: rows that keep up to the whole Top-K width; ``short``: requests that hold fewer keys on the rank
than ``SHORT_BOUND``), per limit: the worst use of the ``ATOL + RTOL * |reference|`` band and the relative RMS
deviation of the partials of the largest step against an FP32 reference over the stored E4M3 operands, that
deviation in every step size, the deviation of the softmax statistics, whether a row's partial and statistics are
the same bits in every step size, and whether the call left the rows that keep nothing as it found them; then the
two limits against each other in the smallest step, whether a step of each size is the same bits with and without
the limit, and whether a row of the smallest step with the limit has the bits the op's own selection gives it in a
step of each size. Which steps the op's own selection splits is the attention library's choice: the result holds
what this run found, for the test to read. Last, whether a CUDA graph of the 6-row call with the limit replays to
the bits of the eager call on other inputs.
"""

import json
import math
import sys
from dataclasses import replace

import torch

from tensorrt_llm._torch.attention.backends.fmha import fallback
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType, RopeParams
from tensorrt_llm.functional import AttentionMaskType

HEADS, QUERY_HEADS = 128, 96
LATENT, ROPE, NOPE = 512, 64, 128
WIDTH = LATENT + ROPE
TOP_K, PAGE = 2048, 64
#: The rows of one request's verify window, and the step sizes: 1, 2, 4, 6 and 8 requests, and 39 rows.
WINDOW = 6
SIZES = (6, 12, 24, 36, 39, 48)
ROWS = max(SIZES)
#: A request's keys on this rank, and how many of them each row of a window keeps (0: the rank contributes nothing
#: to that row); the windows alternate between the two lists.
KEYS = 4096
KEPT = ((256, 0, 17, 128, 400, 512), (64, 300, 512, 1, 0, 341))
#: The same for rows that keep more of them, up to the whole Top-K width on this one rank.
LONG_KEPT = ((2048, 0, 1024, 513, 1536, 2047), (1024, 2048, 700, 1, 0, 1300))
#: The same for requests that hold 250 keys on this rank: with the window a step appends, a host bound of 256.
SHORT_BOUND = 256
SHORT_KEPT = ((250, 0, 17, 128, 200, 64), (64, 100, 250, 1, 0, 141))
SCALE = 1.0 / math.sqrt(NOPE + ROPE)
DEVICE = "cuda"

_LIMIT = [None]
_forward_args = fallback._legacy_forward_args


def _forward_args_with_limit(arguments, **overrides):
    """The flat entry's forward arguments with the carrier's KV split limit of the call."""
    args = _forward_args(arguments, **overrides)
    args.sparse_runtime_params = replace(
        args.sparse_runtime_params, max_num_ctas_per_seq_kv=_LIMIT[0]
    )
    return args


class Step:
    """The inputs of the largest step; a smaller step is its leading rows. ``kept_per_window``: the kept counts of
    the two kinds of window; ``bound``: every row's host bound."""

    def __init__(self, kept_per_window=KEPT, bound: int = TOP_K) -> None:
        self.bound = bound
        gen = torch.Generator(device=DEVICE).manual_seed(31)
        host = torch.Generator().manual_seed(31)
        requests = ROWS // WINDOW
        keys = torch.randn((requests * KEYS, WIDTH), generator=gen, device=DEVICE)
        self.pool = keys.to(torch.float8_e4m3fn).view(torch.uint8).view(-1, PAGE, WIDTH)
        self.pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
        self.pool_pointers[0, 0] = self.pool.data_ptr()
        self.pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
        self.offsets = torch.zeros((1, ROWS, 2, KEYS // PAGE), dtype=torch.int32, device=DEVICE)
        query = torch.randn((ROWS, HEADS, WIDTH), generator=gen, device=DEVICE)
        query[..., :LATENT] *= 0.25
        query[:, QUERY_HEADS:] = 0
        self.query = query.to(torch.float8_e4m3fn).contiguous()
        self.fused_q = torch.zeros((ROWS, HEADS * WIDTH), dtype=torch.bfloat16, device=DEVICE)
        self.latent = torch.randn((ROWS, WIDTH), generator=gen, device=DEVICE).bfloat16()
        self.q_pe = torch.randn((ROWS, HEADS, ROPE), generator=gen, device=DEVICE).bfloat16()
        kept = []
        indices = torch.full((ROWS, TOP_K), -1, dtype=torch.int32)
        for row in range(ROWS):
            request, slot = divmod(row, WINDOW)
            count = kept_per_window[request % len(kept_per_window)][slot]
            kept.append(count)
            self.offsets[0, row] = torch.arange(KEYS // PAGE) + request * (KEYS // PAGE)
            chosen = torch.randperm(KEYS, generator=host)[:count].sort().values
            indices[row, :count] = (chosen + request * KEYS).int()
        self.indices = indices.to(DEVICE)
        self.kept = torch.tensor(kept, dtype=torch.int32, device=DEVICE)
        self.cu_q = (torch.arange(ROWS + 1, dtype=torch.int32) * HEADS).to(DEVICE)
        self.cu_kv = torch.zeros(ROWS + 1, dtype=torch.int32, device=DEVICE)
        self.cu_kv[1:] = self.kept.cumsum(0)
        self.inv_freq, self.cos_sin = RopeParams(
            dim=ROPE, theta=10000.0, max_positions=KEYS, duplicate_data=True
        ).create_rope_const_params()
        self.bmm1 = torch.tensor([SCALE, SCALE * math.log2(math.e)], device=DEVICE)
        self.bmm2 = torch.ones(1, device=DEVICE)
        self.counter = torch.zeros(1, dtype=torch.uint32, device=DEVICE)
        self.ones = torch.ones(ROWS, dtype=torch.int32)
        self.ones_device = self.ones.to(DEVICE)
        self.workspace = torch.empty(0, dtype=torch.int8, device=DEVICE)

    def attend(self, rows: int, limit, partial: torch.Tensor, stats: torch.Tensor) -> None:
        """The call of a step of ``rows`` rows into ``partial`` ``[rows, HEADS * LATENT]`` and ``stats``
        ``[rows, HEADS, 2]``."""
        _LIMIT[0] = limit
        self.counter.zero_()
        fallback.FallbackFmha.attention(
            q=self.fused_q[:rows],
            k=None,
            v=None,
            output=partial,
            output_sf=None,
            workspace=self.workspace,
            sequence_length=self.kept[:rows],
            host_past_key_value_lengths=torch.full((rows,), self.bound, dtype=torch.int32),
            host_total_kv_lens=torch.tensor([0, self.bound * rows], dtype=torch.int32),
            context_lengths=self.ones_device[:rows],
            host_context_lengths=self.ones[:rows],
            host_request_types=self.ones[:rows],
            max_context_q_len_override=None,
            kv_cache_block_offsets=self.offsets[:, :rows],
            host_kv_cache_pool_pointers=self.pool_pointers,
            host_kv_cache_pool_mapping=self.pool_mapping,
            cache_indirection=None,
            kv_scale_orig_quant=None,
            kv_scale_quant_orig=None,
            out_scale=None,
            rotary_inv_freq=self.inv_freq,
            rotary_cos_sin=self.cos_sin,
            latent_cache=self.latent[:rows],
            q_pe=self.q_pe[:rows],
            block_ids_per_seq=None,
            attention_sinks=None,
            is_fused_qkv=True,
            update_kv_cache=True,
            predicted_tokens_per_seq=1,
            local_layer_idx=0,
            num_heads=HEADS,
            num_kv_heads=1,
            head_size=WIDTH,
            tokens_per_block=PAGE,
            max_num_requests=ROWS,
            max_context_length=KEYS,
            max_seq_len=KEYS,
            attention_window_size=KEYS,
            beam_width=1,
            mask_type=AttentionMaskType.causal,
            quant_mode=128,  # QuantMode.FP8_KV_CACHE
            q_scaling=1.0,
            position_embedding_type=2,  # PositionEmbeddingType.rope_gpt_neox
            rope_dim=ROPE,
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=KEYS,
            rope_original_max_positions=KEYS,
            use_paged_context_fmha=False,
            attention_input_type=AttentionInputType.generation_only,
            is_mla_enable=True,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=1536,
            kv_lora_rank=LATENT,
            qk_nope_head_dim=NOPE,
            qk_rope_head_dim=ROPE,
            v_head_dim=LATENT,
            rope_append=True,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=stats,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=self.indices[:rows],
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=1,
            num_sparse_topk=TOP_K,
            cu_q_seqlens=self.cu_q[: rows + 1],
            cu_kv_seqlens=self.cu_kv[: rows + 1],
            fmha_scheduler_counter=self.counter,
            mla_bmm1_scale=self.bmm1,
            mla_bmm2_scale=self.bmm2,
            quant_q_buffer=self.query[:rows],
            num_contexts=0,
            num_ctx_tokens=0,
            max_num_sequences=ROWS,
        )

    def run(self, rows: int, limit):
        """``(partial, stats)`` of a step of ``rows`` rows, in buffers the call found filled with 7."""
        partial = torch.full((rows, HEADS * LATENT), 7.0, dtype=torch.bfloat16, device=DEVICE)
        stats = torch.full((rows, HEADS, 2), 7.0, device=DEVICE)
        self.attend(rows, limit, partial, stats)
        torch.cuda.synchronize()
        return partial, stats

    def reference(self):
        """FP32 over the stored operands: the partials ``[ROWS, QUERY_HEADS, LATENT]`` and, per row and head, the
        largest logit and the sum of the exponentials below it."""
        most = int(self.kept.max())
        keys = self.pool.view(-1, WIDTH)[self.indices[:, :most].clamp(min=0).long()]
        keys = keys.view(torch.float8_e4m3fn).float()
        query = self.query[:, :QUERY_HEADS].float()
        logits = torch.einsum("rhd,rkd->rhk", query, keys) * SCALE
        beyond = torch.arange(most, device=DEVICE)[None, :] >= self.kept[:, None]
        logits = logits.masked_fill(beyond[:, None, :], float("-inf"))
        partial = torch.einsum("rhk,rkd->rhd", logits.softmax(-1), keys[..., :LATENT])
        largest = logits.amax(-1)
        return partial, largest, (logits - largest[..., None]).exp().sum(-1)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(_bits(a), _bits(b)))


def _same_step(a, b, live: torch.Tensor) -> bool:
    """Two steps' ``(partial, stats)`` in the rows that keep a key."""
    return _same(a[0][live], b[0][live]) and _same(a[1][live], b[1][live])


def _heads(partial: torch.Tensor) -> torch.Tensor:
    return partial.view(partial.shape[0], HEADS, LATENT)[:, :QUERY_HEADS].float()


def _rel_rms(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())


def _untouched(run, rows: torch.Tensor) -> bool:
    """Whether a step's ``(partial, stats)`` still hold the 7s of ``Step.run`` in ``rows``."""
    return bool((run[0][rows].float() == 7.0).all() and (run[1][rows] == 7.0).all())


def _measure(step: Step, atol: float, rtol: float) -> dict:
    """The measurements of one set of inputs: per limit, and the two limits against each other."""
    live = step.kept > 0
    few = live[:WINDOW]
    ref, ref_largest, ref_sum = step.reference()
    result = dict(rows_that_keep_a_key=int(live.sum()), most_kept=int(step.kept.max()))
    runs = {}
    for name, limit in (("unset", None), ("one", 1)):
        runs[name] = {rows: step.run(rows, limit) for rows in SIZES}
        partial, stats = runs[name][ROWS]
        got = _heads(partial)[live]
        want = ref[live]
        error = (got - want).abs()
        stats = stats[:, :QUERY_HEADS][live]
        result[name] = dict(
            finite=bool(torch.isfinite(got).all()),
            band=float((error / (atol + rtol * want.abs())).max()),
            max_abs=float(error.max()),
            rel_rms=_rel_rms(got, want),
            # The same deviation over the rows of a step of each size.
            rel_rms_of={
                rows: _rel_rms(_heads(runs[name][rows][0])[live[:rows]], ref[:rows][live[:rows]])
                for rows in SIZES
            },
            stats_max_abs=float((stats[..., 0] - ref_largest[live]).abs().max()),
            stats_sum_rel=float(((stats[..., 1] - ref_sum[live]).abs() / ref_sum[live]).max()),
            # A row's bits in a step of each size against the same row of the smallest and of the largest step.
            same_as_smallest={
                rows: _same_step(
                    tuple(out[:WINDOW] for out in runs[name][rows]), runs[name][WINDOW], few
                )
                for rows in SIZES
            },
            same_as_largest={
                rows: _same_step(
                    runs[name][rows], tuple(out[:rows] for out in runs[name][ROWS]), live[:rows]
                )
                for rows in SIZES
            },
            # What the call left of the 7s in the rows that keep nothing: a merge kernel writes them.
            unkept_rows_untouched={
                rows: _untouched(runs[name][rows], ~live[:rows]) for rows in SIZES
            },
        )
    one, unset = _heads(runs["one"][WINDOW][0]), _heads(runs["unset"][WINDOW][0])
    result["one_against_unset"] = dict(
        same=_same(runs["one"][WINDOW][0][few], runs["unset"][WINDOW][0][few]),
        band=float(((one[few] - unset[few]).abs() / (atol + rtol * unset[few].abs())).max()),
        max_abs=float((one[few] - unset[few]).abs().max()),
    )
    # A step of each size with the limit against the same step without it.
    result["same_with_and_without"] = {
        rows: _same_step(runs["one"][rows], runs["unset"][rows], live[:rows]) for rows in SIZES
    }
    # A row of the smallest step with the limit against the same row of a step of each size without it.
    result["small_step_with_as_step_without"] = {
        rows: _same_step(
            runs["one"][WINDOW], tuple(out[:WINDOW] for out in runs["unset"][rows]), few
        )
        for rows in SIZES
    }
    return result


def _graph(step: Step) -> dict:
    """A CUDA graph of the 6-row call with the limit, replayed on the inputs it was captured on and on the second
    window's queries and kept keys (other kept counts, and another row that keeps nothing), each time against the
    eager call on the same inputs."""
    partial = torch.zeros((WINDOW, HEADS * LATENT), dtype=torch.bfloat16, device=DEVICE)
    stats = torch.zeros((WINDOW, HEADS, 2), device=DEVICE)
    step.attend(WINDOW, 1, partial, stats)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.attend(WINDOW, 1, partial, stats)
    same = []
    for window in (0, 1):
        if window:
            # The second window's inputs, in place: what the captured call reads on the device.
            rows = slice(WINDOW, 2 * WINDOW)
            step.query[:WINDOW] = step.query[rows].clone()
            step.indices[:WINDOW] = step.indices[rows].clone()
            step.kept[:WINDOW] = step.kept[rows].clone()
            step.cu_kv[1 : WINDOW + 1] = step.kept[:WINDOW].cumsum(0)
        live = step.kept[:WINDOW] > 0
        graph.replay()
        torch.cuda.synchronize()
        replayed = (partial[live].clone(), stats[live].clone())
        eager = step.run(WINDOW, 1)
        same.append(_same(replayed[0], eager[0][live]) and _same(replayed[1], eager[1][live]))
    return dict(replay_same_as_eager=same, live_rows_of_the_second_window=int(live.sum()))


def main() -> None:
    atol, rtol = float(sys.argv[1]), float(sys.argv[2])
    fallback._legacy_forward_args = _forward_args_with_limit
    step = Step()
    result = dict(
        sm=10 * torch.cuda.get_device_capability()[0] + torch.cuda.get_device_capability()[1]
    )
    result.update(_measure(step, atol, rtol))
    result["long"] = _measure(Step(LONG_KEPT), atol, rtol)
    result["short"] = _measure(Step(SHORT_KEPT, SHORT_BOUND), atol, rtol)
    result["graph"] = _graph(step)
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

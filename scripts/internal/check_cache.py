# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned vLLM prefix manager in a CPU-only test container.

Use synthetic cache specs. No Qwen weights, device memory or model kernels.
The worker's tensor layout and numerical results need separate tests.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

if not __debug__ or list(Path("/dev").glob("davinci*")):
    sys.exit("Run scripts/check_cpu.sh --cache without devices or -O")

# Transformers also probes optional backends at import time. This image
# deliberately has no host Ascend runtime or driver libraries mounted.
sys.modules["torch_npu"] = None

import torch
from vllm.config import CacheConfig, ObservabilityConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1 import kv_cache_interface as api
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/models"))
from qwen4_exp.qsa_cache import Ascend310PQSARawKeyCache
from qwen4_exp.scheduler import AlignedPrefillScheduler, TailAlignedPrefillScheduler, UnpaddedPrefillScheduler


def cache_layout(k, page, blocks=192):
    def group(name, spec):
        return api.KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)

    cfg = NS(compilation_config=NS(static_forward_context={}), num_speculative_tokens=k)
    raw = Ascend310PQSARawKeyCache(
        vllm_config=cfg, head_size=128, dtype=torch.float16, cache_rope_positions=True,
        cache_config=NS(block_size=page), prefix="raw", compress_ratio=4,
    ).get_kv_cache_spec(cfg)
    assert raw.block_size == min(n for n in range(4 + k, page + 1) if n % 4 == 0 and page % n == 0)
    assert raw.head_size == 140 and raw.head_size_v == 0
    groups = [
        group("raw", raw),
        group("keys", api.FullAttentionSpec(page, num_kv_heads=1, head_size=128, dtype=torch.float16)),
    ]
    for i in range(4):
        spec = api.MambaSpec(page, shapes=((3 + k, 128), (1, 8, 8)), dtypes=(torch.float16,) * 2,
                             mamba_cache_mode="align", num_speculative_blocks=k)
        groups.append(group(f"state{i}", spec))
    return api.KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[], kv_cache_groups=groups)


def setup(k, page, budget):
    layout = cache_layout(k, page)
    cache = NS(enable_prefix_caching=True, block_size=page, prefix_match_unit=None, mamba_cache_mode="align")
    config = NS(cache_config=cache, parallel_config=NS(decode_context_parallel_size=1), kv_transfer_config=None)
    size, unit = kv_cache_utils.resolve_kv_cache_block_sizes(layout, config)
    assert size == unit == page
    # A single MTP module reads the next token regardless of draft depth.
    lookahead = int(k > 0)
    manager = KVCacheManager(
        kv_cache_config=layout, max_model_len=65536, scheduler_block_size=size, hash_block_size=unit,
        max_in_flight_tokens=budget, enable_caching=True, use_eagle=False,
        num_hash_lookahead_tokens=lookahead, num_prefill_lookahead=lookahead,
    )
    # Run the production split hook without constructing an engine, a model
    # or a distributed worker. No inline checkpoint exporter is used on 310P.
    scheduler = object.__new__(TailAlignedPrefillScheduler)
    scheduler.__dict__.update(
        _prefix=True, cache_config=cache, block_size=size, hash_block_size=unit, max_num_scheduled_tokens=budget,
        scheduler_config=NS(long_prefill_token_threshold=0), vllm_config=config, use_eagle_block_drop=False,
        num_hash_lookahead_tokens=lookahead, mamba_partial_cache_hit=False, mamba_prefill_checkpoint_alignment=None,
        mamba_has_prefill_checkpoint_blocks=False, mamba_shared_prefix_checkpoint=False,
    )
    hasher = kv_cache_utils.get_request_block_hasher(unit, get_hash_fn_by_name("sha256"), lookahead)
    return manager, scheduler, hasher


def admit(context, k, name, prompt, expected, salt="shared"):
    manager, scheduler, hasher = context
    req = Request(name, prompt, SamplingParams(max_tokens=32, temperature=0.0), None,
                  cache_salt=salt, block_hasher=hasher)
    manager.new_step_starts()
    hits, count, req.shared_prefix_boundary = manager.get_computed_blocks(req)
    assert count == expected, (name, len(prompt), count, expected)
    while True:
        offer = min(len(prompt) - req.num_computed_tokens - count, scheduler.max_num_scheduled_tokens)
        scheduler._step_has_work = False
        size = scheduler._mamba_block_aligned_split(req, offer, count)
        assert 0 < size <= offer
        new = manager.allocate_slots(req, size, count, hits, num_lookahead_tokens=0 if hits is not None else k)
        assert new is not None
        copies, held = manager.take_kv_cache_block_copies()
        assert not copies and not held
        req.num_computed_tokens += size + count
        if req.num_computed_tokens == len(prompt):
            return req, manager.get_block_ids(name)
        manager.new_step_starts()
        count, hits = 0, None


def check(k, page, budget):
    context = setup(k, page, budget)
    manager = context[0]
    # Keep all four requests alive to catch ring aliases. A branch that
    # differs just after a page must not reuse the last draft key on it.
    for delta in (-1, 0, 1):
        a = [101 + delta] * (4 * page + 25)
        b = a.copy()
        b[2 * page + delta] += 1
        step = max(1, budget // page) * page
        hit = (2 * page + delta - int(k > 0)) // step * step
        cold = admit(context, k, "cold", a, 0)
        branch = admit(context, k, "branch", b, hit)
        repeat = admit(context, k, "repeat", a, 4 * page)
        private = admit(context, k, "private", a, 0, salt="different")
        active = cold, branch, repeat, private
        assert len({tables[0][0] for _, tables in active}) == len(active)
        assert cold[1][1][:hit // page] == branch[1][1][:hit // page]
        assert cold[1][1][:4] == repeat[1][1][:4]
        assert not set(cold[1][1]).intersection(private[1][1])
        for req, _ in active:
            manager.free(req)
        assert manager.usage == 0


def check_replay(k, page, budget):
    context = setup(k, page, budget)
    manager = context[0]
    for n in (2 * page - 1, 2 * page, 2 * page + 1, 7936, 65280):
        prompt = [n % 1000 + 101] * n
        cold, _ = admit(context, k, "cold", prompt, 0)
        manager.free(cold)
        # Even at an exact page boundary, retain a token for the logits.
        expected = (n - 1) // page * page
        warm, _ = admit(context, k, "warm", prompt, expected)
        manager.free(warm)
        assert manager.usage == 0


def scheduler_config(k, page, budget, blocks):
    # Provide the small subset needed by the real scheduler. In particular,
    # never construct ModelConfig (it resolves model/tokenizer files).
    sched = SchedulerConfig(max_model_len=65536, max_num_seqs=4, max_num_batched_tokens=budget,
                            enable_chunked_prefill=True, is_encoder_decoder=False, async_scheduling=False)
    cache = CacheConfig(block_size=page, enable_prefix_caching=True, mamba_cache_mode="align", mamba_block_size=page)
    cache.num_gpu_blocks = blocks
    model = NS(is_diffusion=False, runner_type="generate", uses_mrope=True, return_sampling_mask=False,
               max_model_len=65536, is_encoder_decoder=False, supports_multimodal_inputs=False)
    parallel = NS(pipeline_parallel_size=1, data_parallel_size=1, data_parallel_index=0,
                  decode_context_parallel_size=1, prefill_context_parallel_size=1)
    spec = None
    if k:
        spec = object.__new__(SpeculativeConfig)
        spec.__dict__.update(method="mtp", num_speculative_tokens=k, num_speculative_tokens_per_batch_size=None,
                             disable_eagle_block_drop=False, disable_lookahead_block_hashes=False)
    cfg = NS(model_config=model, parallel_config=parallel, cache_config=cache, scheduler_config=sched,
             lora_config=None, kv_transfer_config=None, kv_events_config=None, ec_transfer_config=None,
             ec_manager_config=EncoderCacheManagerConfig(), observability_config=ObservabilityConfig(),
             aux_output_config=NS(enabled=False), is_mm_encoder_only=False, watermark_config=None,
             max_in_flight_tokens=budget, max_concurrent_batches=1, speculative_config=spec,
             num_speculative_tokens=k)
    cfg.num_lookahead_tokens = VllmConfig.num_lookahead_tokens.fget(cfg)
    cfg.num_prefill_lookahead_tokens = VllmConfig.num_prefill_lookahead_tokens.fget(cfg)
    cfg.num_hash_lookahead_tokens = VllmConfig._resolve_num_hash_lookahead_tokens(cfg)
    assert (cfg.num_lookahead_tokens, cfg.num_hash_lookahead_tokens) == (k, int(k > 0))
    return cfg


def check_last_token(scheduler_cls, k, page=1152, budget=1024):
    """A hot request with one remaining prompt token must not read K stale IDs."""
    layout = cache_layout(k, page)
    cfg = scheduler_config(k, page, budget, layout.num_blocks)
    hasher = kv_cache_utils.get_request_block_hasher(
        page, get_hash_fn_by_name("sha256"), cfg.num_hash_lookahead_tokens)
    output_manager = NS(accept_tokens=lambda *a, **kw: True, trim_spec_tokens=lambda req, ids: ids)
    sched = scheduler_cls(vllm_config=cfg, kv_cache_config=layout, block_size=page, hash_block_size=page,
                          structured_output_manager=output_manager)
    try:
        for name, hit in (("cold", 0), ("warm", page * 2)):
            req = Request(name, [101] * (page * 2 + 1), SamplingParams(max_tokens=12, temperature=0.0),
                          None, block_hasher=hasher)
            sched.add_request(req)
            admitted = verified = 0
            for step in range(32):
                batch = sched.schedule()
                assert not batch.kv_cache_block_copies
                count = batch.num_scheduled_tokens[name]
                drafts = batch.scheduled_spec_decode_tokens.get(name, [])
                for new in batch.scheduled_new_reqs:
                    assert new.num_computed_tokens == hit
                    if hit:
                        assert count == 1 and not drafts
                    admitted += 1
                if drafts:
                    assert count == k + 1 and drafts == [103] * k
                    verified += 1
                # Alternate full rejection with acceptance. Check that real
                # drafts resume after the unpadded one-token admission.
                n = 0 if req.is_prefill_chunk else 1 + (len(drafts) if step % 2 else 0)
                sched.update_from_output(batch, ModelRunnerOutput(req_ids=[name], sampled_token_ids=[[103] * n]))
                if req.is_finished():
                    break
                if k:
                    sched.update_draft_token_ids(DraftTokenIds([name], [[103] * k]))
            assert admitted == 1 and req.num_output_tokens == 12 and bool(verified) == bool(k)
            assert sched.kv_cache_manager.usage == 0
    finally:
        sched.shutdown()


if __name__ == "__main__":
    torch.set_num_threads(1)
    kv_cache_utils.init_none_hash(get_hash_fn_by_name("sha256"))
    for k in range(8):
        for page in (256, 384, 640, 768, 1152, 1536, 2304):
            check(k, page, 1024)
        for budget in (256, 1024, 2048, 4096):
            check_replay(k, 1152, budget)
        for cls in (UnpaddedPrefillScheduler, AlignedPrefillScheduler, TailAlignedPrefillScheduler):
            check_last_token(cls, k)
    print("PASS: vLLM whole pages, MTP lookahead, private rings, salts, one-token admission and release")

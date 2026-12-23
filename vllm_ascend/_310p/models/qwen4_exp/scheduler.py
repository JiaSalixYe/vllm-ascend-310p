# SPDX-License-Identifier: Apache-2.0
"""Synchronous local Qwen4 prefill with optional 64-token GDN boundaries."""
from vllm.v1.core.sched.scheduler import Scheduler


# Top-8 expands 128 tokens to 1024 W8A8 projection rows. Stay above
# that boundary and the shared gate's <=128-row implementation.
_MIN_PREFILL_ROWS = 129


class UnpaddedPrefillScheduler(Scheduler):
    """A new or resumed request has no draft IDs to verify yet."""

    _align = False
    _min_tail = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not hasattr(self, "need_mamba_block_aligned_split")
                or not hasattr(super(), "_mamba_block_aligned_split")):
            raise RuntimeError("This vLLM lacks the Qwen4 prefill split hook. Check the pinned version.")
        self._prefix = self.cache_config.enable_prefix_caching
        if self.need_mamba_block_aligned_split != self._prefix:
            raise ValueError("Qwen4 requires matching prefix and Mamba alignment settings")
        if self._prefix and (
            self.hash_block_size != self.block_size or self.block_size != self.cache_config.block_size
            or self.mamba_has_prefill_checkpoint_blocks
        ):
            raise ValueError("Qwen4 prefix caching requires whole-page recurrent checkpoints")
        self.need_mamba_block_aligned_split = True
        self._step_has_work = False

    def schedule(self, *args, **kwargs):
        self._step_has_work = False
        return super().schedule(*args, **kwargs)

    def _avoid_small_page_tail(self, start, count, prompt_end):
        """Shorten only an intermediate offer, never a checkpoint or decode."""
        end = start + count
        if end >= prompt_end or end % self.block_size == 0:
            return count
        # A page larger than the step budget can otherwise be split into
        # e.g. 1024 + 128 at *every* recurrent checkpoint. The short MoE
        # path can change logits even on a cold request. Keep both chunks
        # on the long path when the next step can cover the remainder.
        stop = min(prompt_end, (end // self.block_size + 1) * self.block_size)
        if stop - end >= _MIN_PREFILL_ROWS or (stop == prompt_end and stop - end == 1):
            return count
        split = (stop - _MIN_PREFILL_ROWS) // 64 * 64
        limit = self.scheduler_config.long_prefill_token_threshold
        capacity = min(self.max_num_scheduled_tokens, limit) if limit > 0 else self.max_num_scheduled_tokens
        if split - start >= _MIN_PREFILL_ROWS and stop - split <= capacity:
            return split - start
        return count

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        # The pinned scheduler calls this for both waiting and running requests.
        if num_new_tokens <= 0:
            return num_new_tokens
        if request.num_computed_tokens == 0 and num_new_tokens > 1:
            # vLLM 0.34 pads a newly admitted one-token suffix with K
            # placeholder IDs for uniform graph replay. The 310P prefill
            # reader only owns the real tokens. Returning one here also
            # clears pad_spec_decode in the pinned scheduler. num_tokens
            # includes previous outputs on resumption after preemption.
            cached = num_new_local_computed_tokens + num_external_computed_tokens
            if getattr(request, "num_tokens", request.num_prompt_tokens) - cached == 1:
                num_new_tokens = 1
        if self._prefix:
            # vLLM may shorten a chunk to materialize a recurrent state or
            # defer a request entirely. Never expand that allocation again.
            num_new_tokens = super()._mamba_block_aligned_split(
                request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
            )
            if num_new_tokens <= 0:
                return num_new_tokens
            start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
            num_new_tokens = self._avoid_small_page_tail(start, num_new_tokens, request.num_prompt_tokens)
        if not self._align:
            return num_new_tokens
        first = not self._step_has_work
        self._step_has_work = True
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        end = start + num_new_tokens
        if end >= request.num_prompt_tokens or (self._prefix and end % self.block_size == 0):
            # Preserve the final prefill tail, decode and all MTP verification rows.
            return num_new_tokens
        aligned = end // 64 * 64
        # An existing one-token tail can use the model runner's decode path.
        # Never create a new one just to reach that path.
        if self._min_tail:
            # A 64-aligned split can leave up to 63 extra prompt tokens.
            # Respect both the step budget and a smaller per-request cap.
            limit = self.scheduler_config.long_prefill_token_threshold
            capacity = self.max_num_scheduled_tokens
            if limit > 0:
                capacity = min(capacity, limit)
            if capacity >= self._min_tail + 63 and request.num_prompt_tokens - aligned != 1:
                latest = (request.num_prompt_tokens - self._min_tail) // 64 * 64
                if latest > start:
                    aligned = min(aligned, latest)
                elif not first:
                    # This final fragment fits a fresh step. Don't split it
                    # across the leftover budget and another tiny tail.
                    return 0
        if aligned > start:
            # Do not admit a long prompt into a tiny leftover slot. A
            # 960 + 64 packed step otherwise uses the short shared gate
            # for the first 64 rows, unlike the same prompt in isolation.
            # Keep the first request and small configured budgets moving.
            if (self._min_tail and not first and request.num_computed_tokens == 0
                    and aligned - start < self._min_tail
                    and capacity >= self._min_tail + 63 and capacity - num_new_tokens >= self._min_tail):
                return 0
            return aligned - start
        # A preceding request can leave a few unused slots. Starting a long
        # prompt there creates a recurrent tail in precisely the case we want
        # to avoid. Returning zero defers this request until the next step.
        # Always allow the first request to advance, even with a tiny budget.
        return num_new_tokens if first or self.max_num_scheduled_tokens < 64 else 0


class AlignedPrefillScheduler(UnpaddedPrefillScheduler):
    """Align prefill within vLLM's mandatory cache checkpoints."""

    _align = True


class TailAlignedPrefillScheduler(AlignedPrefillScheduler):
    """Keep long prompt tails above the small-batch MoE region when feasible."""

    _min_tail = _MIN_PREFILL_ROWS

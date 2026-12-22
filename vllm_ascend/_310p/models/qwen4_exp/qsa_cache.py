# SPDX-License-Identifier: Apache-2.0
"""Page-compatible private QSA rings for generic 310P verification."""

from vllm.models.qwen4_exp.common.qsa_indexer import QSARawKeyCache
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import CircularBufferSpec


class Ascend310PQSARawKeyCache(QSARawKeyCache):
    def get_kv_cache_spec(self, vllm_config):
        # The ring must retain an open group across a complete draft
        # rejection. It also joins the scheduler's block-size LCM. TP changes
        # the GDN state size and hence the resolved attention page size.
        page = self.cache_config.block_size
        ratio = self.compress_ratio
        minimum = round_up(ratio + vllm_config.num_speculative_tokens, ratio)
        if page % minimum == 0:
            return super().get_kv_cache_spec(vllm_config)

        # Increase only the private ring. Keep the attention page, cache
        # hashes, GDN checkpoints and the kernel block alignment intact.
        for capacity in range(minimum + ratio, page + 1, ratio):
            if page % capacity == 0:
                return CircularBufferSpec(
                    block_size=capacity,
                    num_kv_heads=1,
                    head_size=self.head_size,
                    head_size_v=0,
                    dtype=self.dtype,
                )
        raise ValueError(f"No QSA ring of at least {minimum} rows divides a {page}-token page")

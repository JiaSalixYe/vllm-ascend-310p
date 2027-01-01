# SPDX-License-Identifier: Apache-2.0
"""Model-free 310P comparison against the deployed token-by-token recurrence."""
import sys
from unittest.mock import patch

import torch
import torch_npu


def equal(left, right):
    a, b = left.contiguous().cpu(), right.contiguous().cpu()
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float16
    assert torch.isfinite(a).all() and torch.equal(a.view(torch.int16), b.view(torch.int16))


def check(gdn, prefill, rank, heads):
    device = torch.device(f"npu:{rank}")
    gen = torch.Generator().manual_seed(903 + heads * 24 + rank)

    def rand(*dims):
        return torch.randn(*dims, generator=gen)

    data = {key: rand(1, 128, heads // 2, 128).half().to(device) for key in ("q", "k")}
    data["v"] = rand(1, 128, heads, 128).half().to(device)
    data["beta"] = rand(1, 128, heads).sigmoid().half().to(device)
    data["g"] = -torch.nn.functional.softplus(rand(1, 128, heads)).to(device)
    initial = (rand(1, heads, 128, 128) * 0.05).half().to(device)
    original = initial.clone()

    def part(start, stop, state, boundaries=None):
        return dict(**{key: x[:, start:stop] for key, x in data.items()}, initial_state=state,
                    output_final_state=True, use_qk_l2norm_in_kernel=True, head_first=False,
                    cu_seqlens=torch.tensor(boundaries or [0, stop - start], dtype=torch.int32, device=device))

    def checkpoint(**args):
        # Stand in for a complete WY block with a nonzero FP32 checkpoint.
        assert args["v"].size(1) == 64
        return args["v"], args["initial_state"].float()

    def run(args):
        return gdn._bounded_prefill(checkpoint, gdn.npu_recurrent_gated_delta_rule_310, **args)

    def compare(pair, reference):
        for actual, expected in zip(pair, reference, strict=True):
            equal(actual, expected)

    states = [initial]
    rows = []
    with patch.object(gdn, "FUSED_GDN_TAIL", False):
        for i in range(64, 128):
            y, end = run(part(i, i + 1, states[-1]))
            states.append(end)
            rows.append(y)
    rows = torch.cat(rows, dim=1)
    with patch.object(prefill, "_kernel", wraps=prefill._kernel) as kernel:
        for n in range(1, 64):
            kernel.reset_mock()
            y, end = run(part(0, 64 + n, initial))
            kernel.assert_called_once_with("steady")
            equal(y[:, :64], data["v"][:, :64])
            equal(y[:, 64:], rows[:, :n])
            equal(end, states[n])
            if n in (1, 7, 8, 9, 15, 16, 31, 32, 33, 62, 63):
                kernel.reset_mock()
                compare(run(part(64 + n, 128, end)), (rows[:, n:], states[-1]))
                kernel.assert_called_once_with("steady")

        # Non-aligned gate offsets, distinct states, an empty request and an
        # aligned total length. No request may inherit its neighbor's state.
        packed = torch.cat([initial, states[1], states[7], states[9]])
        saved = packed.clone()
        args = part(0, 128, packed, [0, 3, 3, 68, 128])
        with patch.object(gdn, "FUSED_GDN_TAIL", False):
            expected = run(args)
        kernel.reset_mock()
        compare(run(args), expected)
        assert kernel.call_count == 3
        equal(packed, saved)

        kernel.reset_mock()
        run(part(0, 64, initial))
        for obj, key, value in ((gdn, "FUSED_GDN_TAIL", False), (prefill, "GENERIC_HC", False)):
            with patch.object(obj, key, value):
                compare(run(part(64, 69, initial)), (rows[:, :5], states[5]))
        kernel.assert_not_called()
        if heads == 16:
            with patch.object(gdn, "OPTIMIZED", True), patch.object(prefill, "GENERIC_HC", False):
                compare(run(part(64, 69, initial)), (rows[:, :5], states[5]))
            kernel.assert_called_once_with("steady")
    equal(initial, original)
    print(f"device={rank} heads={heads} tails=63 continuations=11 packed=1 OK", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    torch.set_num_threads(1)
    torch.npu.config.allow_internal_format = True
    from vllm_ascend import utils

    utils.bootstrap_custom_op_env(include_vendor_lib=True)
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm_ascend._310p.attention import gdn_310 as gdn
    from vllm_ascend._310p.models.qwen4_exp import prefill
    sys.path.insert(0, "/hc")
    import runtime_hc

    assert gdn.FUSED_GDN_TAIL and not gdn.OPTIMIZED and prefill.GENERIC_HC
    # Workers normally own one device each. Do not reuse an ACL handle across devices.
    retained = []
    with torch.inference_mode():
        for rank in range(int(sys.argv[1])):
            torch.npu.set_device(rank)
            torch_npu.npu.set_compile_mode(jit_compile=False)
            for heads in (16, 8, 4):
                check(gdn, prefill, rank, heads)
            torch.npu.synchronize()
            retained.append(runtime_hc.handles.pop("steady"))
            torch.npu.empty_cache()
            print("PROBE_DONE", rank, flush=True)


if __name__ == "__main__":
    main()

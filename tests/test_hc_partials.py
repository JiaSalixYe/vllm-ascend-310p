# SPDX-License-Identifier: Apache-2.0
"""在主机上验证 HC 的残差、平方与分组均值输出，设备归约顺序仍需上板验证。"""
import ctypes
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from tests.ascendc_host import kernel, run_cpp


class HCPartialTests(unittest.TestCase):
    def test_decode_host_slots(self):
        # 执行真实的主机打包逻辑，检查标量 0 也会占用第六个槽，且 affine 不受影响。
        folder = Path(__file__).resolve().parents[1] / "csrc/hc"
        acl = Mock()
        acl.aclrtLaunchKernelWithHostArgs.return_value = 0
        torch = NS(npu=NS(current_stream=lambda: NS(npu_stream=1)))
        tensors = [NS(data_ptr=lambda i=i: i*32) for i in range(1, 6)]
        for flag in (0, 1):
            with patch.dict(os.environ, QWEN4_HC_PARTIAL=str(flag)), patch.dict(sys.modules, torch=torch), \
                    patch.object(sys, "path", [str(folder), *sys.path]), patch("ctypes.CDLL", return_value=acl):
                runtime = runpy.run_path(str(folder / "runtime_hc.py"))
                runtime["handles"].update(hc_square=(0, 5), hc_affine=(0, 6))
                self.assertEqual(runtime["HC_PARTIAL"], bool(flag))
                runtime["launch"]("hc_square", *tensors, scalar=flag)
                args = acl.aclrtLaunchKernelWithHostArgs.call_args.args
                self.assertEqual(args[5].value, 6*8)
                self.assertEqual(list(ctypes.cast(args[4], ctypes.POINTER(ctypes.c_uint64))[:6]),
                                 [32, 64, 96, 128, 160, flag])
                runtime["launch"]("hc_affine", *tensors[:4])
                self.assertEqual(acl.aclrtLaunchKernelWithHostArgs.call_args.args[5].value, 4*8)

    def test_decode_and_prefill(self):
        code = kernel("csrc/hc/decode/split.cpp") + "\n" + kernel("csrc/prefill/row.cpp")
        run_cpp(code + HARNESS)


HARNESS = r"""
// 参考值用双精度累加，容差只覆盖每组 64 项的 FP32 求和。
void check_mean(double value, double reference) {
    assert(std::abs(value - reference) <= 5e-6 * reference);
}

void check_case(int rows, bool partial) {
    constexpr int W = 2048, groups = 32, pad = 32;
    constexpr float guard = -512.f;
    const int lanes = rows * 4, width = partial ? groups : W;
    std::vector<half> x(lanes * W), b(rows * W);
    std::vector<float> scales(lanes);
    // 小输出也预留完整容量，以便捕获误用旧步长、覆盖紧凑输出末尾的写入。
    std::vector<half> residual(lanes * W + 2 * pad, half(guard));
    std::vector<float> squares(lanes * W + 2 * pad, guard);
    auto y = residual.data() + pad;
    auto q = squares.data() + pad;

    for (int i = 0; i < rows * W; ++i)
        b[i] = half(((i * 31) % 137 - 68) / 43.f);
    for (int lane = 0; lane < lanes; ++lane) {
        // 全零及非零常量流分别检验零值和均方的定义，其余流覆盖正负缩放与舍入。
        scales[lane] = lane < 2 ? 0.f : ((lane * 29) % 61 - 30) / 37.f;
        for (int j = 0; j < W; ++j)
            x[lane * W + j] = half(lane < 2 ? lane * 2.f : ((lane * 23 + j * 17) % 127 - 63) / 47.f);
    }

    int32_t control[8] = {rows, partial ? 3 : 1};
    for (core = 0; core < 8; ++core) {
        std::memset(ub, 0xff, sizeof(ub));
        if (rows == 2)
            hc_square(x.data(), b.data(), scales.data(), y, q, uint64_t(partial));
        else
            row80(x.data(), b.data(), scales.data(), control, y, q);
        verify_flags();
    }
    for (int i = 0; i < pad; ++i) {
        assert(float(residual[i]) == guard && float(y[lanes * W + i]) == guard);
        assert(squares[i] == guard);
    }
    for (int i = lanes * width; i < lanes * W + pad; ++i)
        assert(q[i] == guard);

    for (int lane = 0; lane < lanes; ++lane) {
        double sum = 0, actual = 0;
        for (int group = 0; group < groups; ++group) {
            double subtotal = 0;
            for (int j = group * 64; j < (group + 1) * 64; ++j) {
                int i = lane * W + j;
                float scaled = float(b[lane / 4 * W + j]) * scales[lane];
                float value = float(half(float(x[i]) + scaled));
                assert(float(y[i]) == value);
                float square = value * value;
                if (!partial) assert(q[i] == square);
                subtotal += square;
            }
            if (partial) check_mean(q[lane * groups + group], subtotal / 64);
            sum += subtotal;
        }
        // 对照主机端沿最后一维求均值的输入布局。
        for (int i = 0; i < width; ++i) actual += q[lane * width + i];
        check_mean(actual / width, sum / W);
    }
}

int main() {
    for (bool partial : {false, true}) {
        for (int rows : {2, 8, 128}) check_case(rows, partial);
        // 非法行数或超出核数时，只允许读取控制字。
        for (int rows : {0, 7, 9, 4104, 128}) {
            core = rows == 128 ? 8 : 0;
            int32_t control[8] = {rows, partial ? 3 : 1};
            row80(nullptr, nullptr, nullptr, control, nullptr, nullptr);
            verify_flags();
        }
    }
}
"""

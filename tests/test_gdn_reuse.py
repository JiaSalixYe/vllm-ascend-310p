# SPDX-License-Identifier: Apache-2.0
"""在主机验证 GDN 的地址选择和舍入边界，不模拟设备指令或流水同步。"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "csrc/moe/chunk_fwd_o_vllm/op_kernel/arch20/gemm/kernel/gdn_fwd_o_kernel.hpp"
STEADY = ROOT / "csrc/prefill/steady.cpp"
COMPILER = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")


class GdnReuseTests(unittest.TestCase):
    def test_mask_and_output_are_still_per_head(self):
        src = HEADER.read_text(encoding="utf-8")
        unified = src.split("void ProcessUnifiedCore() {", 1)[1].split("void ProcessSplitCore()", 1)[0]
        self.assertIn("RawQKOffset(cube1Offsets, needRun)", unified)
        self.assertRegex(unified, r"(?s)if \(rawOffset == cube1Offsets.attnWorkOffset\) \{[^}]*"
                                  r"auto attenLayout.*?blockMmadQK\.finalWaitFlags\(\);\s*\}")
        mask = unified.split("InitCausalMask();", 1)[1].split("PipeBarrier<PIPE_ALL>();", 1)[0]
        self.assertIn("gmG[cube1Offsets.gOffset]", mask)
        self.assertIn("gmAttnWorkspace[rawOffset]", mask)
        self.assertIn("gmAftermaskWorkspace[cube1Offsets.attnWorkOffset]", mask)
        self.assertIn("gmAftermaskWorkspace[prevOffsets.attnWorkOffset]", unified)

    @unittest.skipUnless(COMPILER, "需要主机 C++17 编译器")
    def test_compiled_selection_and_tail(self):
        # 直接编译内核的选择函数和状态回写片段。只用桩代替上游调度器与 Cast。
        header = HEADER.read_text(encoding="utf-8")
        selector = header[header.index("__aicore__ inline uint32_t RawQKOffset("):
                          header.index("__aicore__ inline void ProcessUnifiedCore()")]
        steady = STEADY.read_text(encoding="utf-8")
        tail = steady[steady.index("Cast(packed,s,"):steady.index("            }\n            fence<HardEvent::V_MTE3>")]
        code = HARNESS.replace("/*SELECTOR*/", selector).replace("/*TAIL*/", tail)
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "gdn_test.exe"
            subprocess.run([COMPILER, "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                           input=code, encoding="utf-8", cwd=folder, check=True, timeout=45)
            subprocess.run([str(exe)], cwd=folder, check=True, timeout=15)


HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#define __aicore__
using half = uint16_t;
constexpr uint32_t PING_PONG_STAGES = 2;
constexpr uint32_t tile = 64 * 64;
uint32_t core;
namespace AscendC { uint32_t GetBlockIdx() { return core; } }

// 不提供上游未赋值的 batchIdx，防止选择条件依赖它。
struct GDNFwdOOffsets {
    uint32_t qkOffset, attnWorkOffset, blockTokens, headIdx, chunkIdx;
};
struct Scheduler {
    bool ready = false;
    GDNFwdOOffsets prev{};
    const GDNFwdOOffsets& GetCube23Offsets() { assert(ready); return prev; }
};
template<class INPUT_TYPE = half, class WORKSPACE_TYPE = float>
struct Kernel {
    uint32_t shapeBatch = 1, tokenBatch = 1, kNumHead = 8, vNumHead = 16;
    uint32_t kHeadDim = 128, vHeadDim = 128, chunkSize = 64;
    Scheduler cubeBlockScheduler;
    /*SELECTOR*/
};

// 按固定版调度器的公式枚举每核相邻的两个头和下一次复用槽位的任务。
void checkSchedule(uint32_t tokens, uint32_t cores) {
    uint32_t computed = 0;
    for (core = 0; core < cores; ++core) {
        Kernel<> op;
        auto& scheduler = op.cubeBlockScheduler;
        uint32_t raw[2] = {UINT32_MAX, UINT32_MAX};
        for (uint32_t pair = core; pair < tokens / 64 * 8; pair += cores) {
            for (uint32_t stage = 0; stage < 2; ++stage) {
                const uint32_t head = pair % 8 * 2 + stage, chunk = pair / 8;
                const uint32_t addr = (head / 2 * tokens + chunk * 64) * 128;
                GDNFwdOOffsets task{addr, (2 * core + 1 - stage) * tile, 64, head, chunk};
                auto offset = op.RawQKOffset(task, scheduler.ready);
                assert(offset == (2 * core + 1) * tile);
                if (offset == task.attnWorkOffset) {
                    raw[1 - stage] = addr;
                    ++computed;
                }
                assert(raw[offset / tile % 2] == addr);
                scheduler.prev = task;
                scheduler.ready = true;
            }
        }
    }
    assert(computed == tokens / 64 * 8);
}

void checkFallbacks() {
    core = 3;
    Kernel<> op;
    GDNFwdOOffsets first{123, 7 * tile, 64, 4, 2}, second{123, 6 * tile, 64, 5, 2};
    assert(op.RawQKOffset(second, false) == second.attnWorkOffset);
    op.cubeBlockScheduler = {true, first};
    assert(op.RawQKOffset(second, true) == first.attnWorkOffset);
    auto miss = [](auto kernel, auto task) {
        assert(kernel.RawQKOffset(task, true) == task.attnWorkOffset);
    };
    for (auto member : {&GDNFwdOOffsets::qkOffset, &GDNFwdOOffsets::attnWorkOffset,
                        &GDNFwdOOffsets::blockTokens, &GDNFwdOOffsets::headIdx, &GDNFwdOOffsets::chunkIdx}) {
        auto badPrev = op;
        --(badPrev.cubeBlockScheduler.prev.*member);
        miss(badPrev, second);
        auto badNext = second;
        --(badNext.*member);
        miss(op, badNext);
    }
    for (auto member : {&Kernel<>::shapeBatch, &Kernel<>::tokenBatch, &Kernel<>::kNumHead,
                        &Kernel<>::vNumHead, &Kernel<>::kHeadDim, &Kernel<>::vHeadDim, &Kernel<>::chunkSize}) {
        auto other = op;
        ++(other.*member);
        miss(other, second);
    }
    Kernel<float> otherInput;
    otherInput.cubeBlockScheduler = op.cubeBlockScheduler;
    miss(otherInput, second);
    Kernel<half, half> otherWorkspace;
    otherWorkspace.cubeBlockScheduler = op.cubeBlockScheduler;
    miss(otherWorkspace, second);
    ++core;
    miss(op, second);
}

enum class RoundMode { CAST_NONE };
void syncv() {}
// 用丢掉最低位模拟有损回写，使漏掉任一步或多做最后一次回转都会失败。
void Cast(half& dst, int src, RoundMode, int) { dst = src / 2; }
void Cast(int& dst, half src, RoundMode, int) { dst = 2 * src; }
void checkTail(int n) {
    constexpr int W = 128 * 128;
    int s = 0;
    half packed = 0;
    for (int t = 0; t < n; t += 8) {
        for (int i = 0; i < 8 && t + i < n; ++i) {
            assert(s == 2 * (t + i));
            s += 3;
            /*TAIL*/
            assert(packed == t + i + 1);
        }
    }
    assert(s == 2 * n + 1);
}

int main() {
    for (uint32_t tokens : {64, 128, 3840, 4096})
        for (uint32_t cores : {1, 5, 8, 12}) checkSchedule(tokens, cores);
    checkFallbacks();
    for (int n = 1; n < 64; ++n) checkTail(n);
}
"""

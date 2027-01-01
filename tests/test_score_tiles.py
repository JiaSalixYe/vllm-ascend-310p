# SPDX-License-Identifier: Apache-2.0
"""核对 score83 两个 V 头共享 K 时的主机地址与调度，不模拟设备指令。"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "csrc/prefill/score.cpp"
COMPILER = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")


class ScoreTilesTests(unittest.TestCase):
    def test_full_tiles_and_partial_head(self):
        # 用旧的 job → K 映射对照新的 K → 两个 job，覆盖头交界和非整对末块。
        for chunks in (1, 7, 8, 9, 60, 64):
            for limit in (1, chunks, chunks + 1, 2 * chunks, 16 * chunks - 1, 16 * chunks):
                pairs = [(job, ki) for core in range(8) for ki in range(core, 8 * chunks, 8)
                         for job in (ki + (ki // chunks) * chunks, ki + (ki // chunks + 1) * chunks)
                         if job < limit]
                expected = [(j, j // (2 * chunks) * chunks + j % chunks) for j in range(limit)]
                self.assertEqual(sorted(pairs), expected)
                if limit == 16 * chunks:
                    for core in range(8):
                        self.assertEqual(sum(k % 8 == core for _, k in pairs), 2 * chunks)

    @unittest.skipUnless(COMPILER, "需要主机 C++17 编译器")
    def test_kernel_address_trace_all_limits(self):
        # 编译实际的控制流，记录两侧搬运、矩阵乘和最终同步，忽略向量算术。
        src = SOURCE.read_text(encoding="utf-8")
        loop = src[src.index("int chunks=info.GetValue"):src.rindex("}")]
        code = HARNESS.replace("/*SCORE_LOOP*/", loop)
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / "score_test.exe"
            subprocess.run([COMPILER, "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                           input=code, encoding="utf-8", cwd=folder, check=True, timeout=45)
            subprocess.run([str(exe)], cwd=folder, check=True, timeout=30)


HARNESS = r"""
#include <cassert>
#include <cstring>

struct Info {
    int chunks, limit;
    int GetValue(int i) const { return i == 0 ? chunks : limit; }
} info;
struct Slot {
    char id;
    int offset = 0;
    Slot operator[](int i) const { return {id, i}; }
};
Slot K{'K'}, B{'B'}, G{'G'}, S{'S'}, D{'D'}, k{'k'}, bet{'b'}, g{'g'}, score{'s'}, d{'d'};
Slot al{'L'}, bl{'R'}, halfkb{'h'}, a{'A'}, b{'Z'}, tri{}, T{}, acc{}, c{};
struct LoadData2DParams { int startIndex, repeatTimes, srcStride, dstGap; bool ifTranspose; };
struct MmadParams { int m, n, k; bool cmatrixInitVal; };
enum class BlockMode { BLOCK_MODE_MATRIX };
struct DataCopyEnhancedParams { BlockMode blockMode; };
enum class HardEvent { MTE2_V, V_MTE3, MTE3_MTE1, MTE1_M, M_V };
template<HardEvent> void fence83() {}
#define Cast(...) ((void)0)
#define Exp(...) ((void)0)
#define broadcast83(...) ((void)0)
#define Mul(...) ((void)0)
#define Muls(...) ((void)0)
#define Adds(...) ((void)0)
#define Sub(...) ((void)0)
#define vec83() ((void)0)
#define DataCopy(dst, src, ...) transfer(dst, src)

int core, key, rightKey, job, leftStripes, rightStripes, leftLoads, stage, completed;
bool jobs[1024], keys[512];
int GetBlockIdx() { return core; }

void transfer(Slot dst, Slot src) {
    if (src.id == 'K') {
        assert(job == -1 && dst.id == 'k' && src.offset % 8192 == 0);
        key = src.offset / 8192;
        assert(key >= 0 && key < 8 * info.chunks && key % 8 == core && !keys[key]);
        assert(key + (key / info.chunks) * info.chunks < info.limit);
        keys[key] = true;
        rightStripes = 0;
        rightKey = -1;
    } else if (src.id == 'B') {
        assert(job == -1 && dst.id == 'b' && src.offset % 64 == 0);
        job = src.offset / 64;
        assert(job >= 0 && job < info.limit && !jobs[job]);
        assert(key == job / (2 * info.chunks) * info.chunks + job % info.chunks);
        jobs[job] = true;
        stage = leftLoads = leftStripes = 0;
    } else if (src.id == 'G') {
        assert(dst.id == 'g' && src.offset == job * 64 && stage == 0);
        stage = 1;
    } else if (dst.id == 'R' || dst.id == 'L') {
        bool right = dst.id == 'R';
        int stripe = right ? rightStripes++ : leftStripes++;
        assert(stripe < 8 && src.id == (right ? 'k' : 'h'));
        assert(dst.offset == stripe * 1024 && src.offset == stripe * 16);
    } else if (dst.id == 'S') {
        assert(src.id == 's' && dst.offset == job * 4096 && stage == 2);
        stage = 3;
    } else if (dst.id == 'D') {
        assert(src.id == 'd' && dst.offset == job * 8192 && stage == 3);
        stage = 4;
    }
}
void LoadData(Slot dst, Slot src, LoadData2DParams ld) {
    if (dst.id == 'Z') {
        assert(src.id == 'R' && rightStripes == 8 && rightKey == -1);
        assert(ld.repeatTimes == 32 && ld.srcStride == 1);
        rightKey = key;
    } else {
        assert(dst.id == 'A' && src.id == 'L' && leftStripes == 8);
        assert(dst.offset == leftLoads * 2048 && src.offset == leftLoads * 256);
        assert(ld.repeatTimes == 8 && ld.srcStride == 4);
        ++leftLoads;
    }
}
void Mmad(Slot, Slot, Slot, MmadParams mm) {
    assert(stage == 1 && rightKey == key && leftLoads == 4 && mm.cmatrixInitVal);
    stage = 2;
}
enum { PIPE_ALL };
template<int> void PipeBarrier() {
    assert(job >= 0 && stage == 4);
    job = -1;
    ++completed;
}
void run() {
    /*SCORE_LOOP*/
}
int main() {
    for (int n = 0; n <= 65; ++n) {
        for (int limit = 0; limit <= 16 * n + 1; ++limit) {
            info = {n, limit};
            std::memset(jobs, 0, sizeof jobs);
            std::memset(keys, 0, sizeof keys);
            completed = 0;
            for (core = 0; core < 8; ++core) {
                key = rightKey = job = -1;
                run();
                assert(job == -1);
            }
            assert(completed == (n >= 1 && n <= 64 && limit <= 16 * n ? limit : 0));
        }
    }
}
"""

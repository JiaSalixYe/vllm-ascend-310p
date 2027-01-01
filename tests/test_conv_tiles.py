# SPDX-License-Identifier: Apache-2.0
"""在主机上逐行核对 conv66 滚动窗口和 hc_gate 的 DMA 地址。"""
import unittest

from tests.ascendc_host import kernel, run_cpp


class ConvTilesTests(unittest.TestCase):
    def test_ring_matches_dilated_windows(self):
        # 每个槽存输入行号，值不同即可发现读到前一轮数据或越过结尾。
        for n in (8, 16, 24, 32, 40, 1024, 3840, 4096):
            with self.subTest(rows=n):
                ring = [None] * 15 + list(range(9))
                reads = list(range(9))
                slot = 0
                for row in range(0, n, 8):
                    incoming = list(range(row + 9, row + 17))
                    ring[slot:slot + 8] = incoming
                    reads.extend(incoming)
                    for tap in range(4):
                        start = (slot - 9 + 3 * tap) % 24
                        count = min(8, 24 - start)
                        actual = ring[start:start + count] + ring[:8 - count]
                        first = row + 3 * tap
                        self.assertEqual(actual, list(range(first, first + 8)))
                    slot = (slot + 8) % 24
                self.assertEqual(reads, list(range(n + 9)))

    def test_hc_gate_strided_reads(self):
        # 32 字节块含 16 个 half。比较单次跨步 DMA 与原四次独立读的起止位置。
        for rows in (2, 128):
            for tile in range(rows * 4):
                first = (tile // 4) * 8192 + tile % 4 * 512
                for dst in (0, 2048):
                    before = [(first + i * 2048, dst + i * 512, 512) for i in range(4)]
                    after = [(first + i * (32 + 96) * 16, dst + i * 32 * 16, 32 * 16)
                             for i in range(4)]
                    self.assertEqual(after, before)
                    self.assertLessEqual(after[-1][0] + after[-1][2], rows * 8192)
                    self.assertLessEqual(after[-1][1] + after[-1][2], 4096)

    def test_kernel_bodies(self):
        gate = kernel("csrc/hc/hc.cpp")
        batch = gate.replace("hc_gate", "batch_gate")
        run_cpp(kernel("csrc/prefill/conv.cpp") + gate +
                "\n#define HC_BATCH\nnamespace batch {\n" + batch + "\n}\n" + r"""
int main(){
    constexpr int C=8192;
    std::vector<float> w(4*C);
    for(int i=0;i<4*C;i++)w[i]=float(i%127-63)/33.f;
    for(int n:{8,16,24,32,40,128}){
        std::vector<half> x((n+9)*C), y(n*C);
        for(int i=0;i<(n+9)*C;i++)x[i]=half(float(i%1999-999)/257.f);
        for(int mode=0;mode<3;mode++){
            int ctrl[8]={n,mode};
            readHalf=fullBars=0;
            std::fill(y.begin(),y.end(),half(-1000));
            for(core=0;core<8;core++){
                conv66(x.data(),w.data(),ctrl,y.data());
                verify_flags();
            }
            assert(readHalf==x.size() && fullBars==16);
            for(int i=0;i<n*C;i++){
                float p[4];
                for(int t=0;t<4;t++)p[t]=float(x[i+3*t*C])*w[t*C+i%C];
                float total=mode==0 ? p[0]+p[1]+p[2]+p[3] :
                            mode==1 ? (p[0]+p[1])+(p[2]+p[3]) : (p[0]+p[2])+(p[1]+p[3]);
                assert(y[i]==half(total));
            }
        }
    }
    for(int n:{2,128}){
        std::vector<half> x(n*C),g(n*C),y(n*2048,half(-1000));
        for(int i=0;i<n*C;i++){
            x[i]=half(float(i%1999-999)/257.f);
            g[i]=half(float(i%211-105)/33.f);
        }
        readHalf=inputCopies=0;
        for(core=0;core<8;core++){
            if(n==2)hc_gate(x.data(),g.data(),y.data());
            else batch::batch_gate(x.data(),g.data(),y.data());
            verify_flags();
        }
        assert(inputCopies==n*8 && readHalf==2*x.size());
        for(int i=0;i<n*2048;i++){
            float sum=0;
            for(int j=0;j<4;j++){
                int at=i/2048*C+j*2048+i%2048;
                sum+=float(x[at])*(1.f/(1.f+std::exp(-float(g[at]))));
            }
            assert(y[i]==half(sum*0.25f));
        }
    }
}
""")

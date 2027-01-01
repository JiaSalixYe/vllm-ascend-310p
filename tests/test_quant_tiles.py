# SPDX-License-Identifier: Apache-2.0
"""将实际 P101 量化片段的行因子和散布前的 INT8 数据与逐行参考比较。"""
import unittest

from tests.ascendc_host import kernel, run_cpp


class QuantTilesTests(unittest.TestCase):
    def test_grouped_scale_and_padding(self):
        run_cpp(r"""
struct Arena {
    template<class T> LocalTensor<T> Get(){return {(T*)ub,int(sizeof(ub)/sizeof(T))};}
} ubArena_;
// 取便于构造临界输入的测试常量，不依赖外部 CANN 头文件。
constexpr float FLOAT_RECIP_127=1.f/127.f, DQ_MAX_EPS=0x1p-20f;
void SetDeqScale(half scale){assert(scale==1);}
void Abs(LocalTensor<half> y,LocalTensor<half> x,int n){
    for(int i=0;i<n;i++)y.p[i]=half(std::fabs(float(x.p[i])));
}
template<class T> void ReduceMax(LocalTensor<T> d,LocalTensor<T> x,LocalTensor<T> scratch,int n,bool index){
    assert(!index && n==2048 && uintptr_t(d.p)%32==0 && d.p+16<=scratch.p);
    d.p[0]=*std::max_element(x.p,x.p+n);
}
// 截取传给原生 ScatterZZToL1 的输入，不模拟设备的 ZZ 排列。
void ScatterZZToL1(LocalTensor<int8_t> d,LocalTensor<int8_t> x,int rows,int off,int k,int len,int stride){
    assert(rows==16 && off==0 && k==2048 && len==16*k && stride==16);
    bounds(d,len); bounds(x,len);
    std::memcpy(d.p,x.p,len);
}
int main(){
    constexpr int width=2048, mStart=3;
    std::vector<half> x((mStart+64)*width,half(-999));
    for(int i=0;i<64;i++){
        // 同组包含全零、阈值下方、恰好阈值、负极值与半整数舍入。
        float factor=i%9==0 ? 0.f : i%9==1 ? DQ_MAX_EPS/2 : i%9==2 ? DQ_MAX_EPS : float(i+1);
        auto row=x.data()+(mStart+i)*width;
        for(int j=0;j<width;j++)row[j]=half((j%251-125)*0.5f*factor);
        row[width-1]=half(-127.f*factor);
    }
    GlobalTensor<half> xGm_{x.data()};
    for(uint32_t mCount=1;mCount<=64;mCount++){
        std::memset(ub,0x55,sizeof(ub));
        LocalTensor<float> pertokenLT_(TPosition::VECCALC,0,64);
        std::fill_n(pertokenLT_.p,64,-1.f);
        std::vector<int8_t> output(64*width,-128);
        LocalTensor<int8_t> xL1_(output.data(),int(output.size()));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
        SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
        """ + kernel("csrc/moe/prefill/quant.inc") + r"""
        verify_flags();
        for(uint32_t i=0;i<64;i++){
            auto row=x.data()+(mStart+i)*width;
            float high=0.f;
            for(int j=0;j<width;j++)high=std::max(high,std::fabs(float(row[j])));
            float pts=high*FLOAT_RECIP_127, scale=pts>DQ_MAX_EPS?1.f/pts:0.f;
            assert(pertokenLT_.GetValue(i)==(i<mCount?pts:-1.f));
            for(int j=0;j<width;j++){
                int expected=i<mCount ? int(std::nearbyint(float(row[j])*scale)) :
                             (i<(mCount+15)/16*16 ? 0 : -128);
                assert(output[i*width+j]==expected);
            }
        }
    }
}
""")

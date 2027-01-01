# SPDX-License-Identifier: Apache-2.0
"""用同步主机替身执行内核函数，覆盖地址、算术和事件配对。不能验证异步时序或设备舍入。"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


def kernel(path):
    src = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
    return src.replace('#include "kernel_operator.h"', '')


def run_cpp(code):
    compiler = shutil.which("g++")
    if not compiler:
        raise unittest.SkipTest("主机模拟需要支持 _Float16 的 g++")
    args = [compiler, "-std=c++17", "-x", "c++", "-"]
    macros = subprocess.check_output(args + ["-dM", "-E"], input=b"")
    if b"__FLT16_MANT_DIG__" not in macros:
        raise unittest.SkipTest("g++ 未提供 _Float16")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "ascendc_host.exe"
        proc = subprocess.run(args + ["-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-o", str(binary)],
                              input=(STUB + code).encode(), capture_output=True)
        if proc.returncode:
            raise AssertionError(proc.stderr.decode(errors="replace"))
        return subprocess.check_output([str(binary)], text=True)


STUB = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <vector>
#define __aicore__
#define __gm__
#define __global__
using GM_ADDR=void*;
namespace AscendC {
using half=_Float16;
enum class HardEvent {MTE2_V,MTE2_S,V_MTE2,V_MTE3,MTE3_V,V_S,S_V,MTE1_MTE3};
enum {EVENT_ID0=0,EVENT_ID1=1,EVENT_ID2=2,EVENT_ID5=5,EVENT_ID7=7,PIPE_V,PIPE_ALL};
enum class TPosition {VECCALC};
enum class RoundMode {CAST_NONE,CAST_RINT,CAST_ROUND,CAST_TRUNC};
alignas(64) unsigned char ub[262144];
int core;
int GetBlockIdx(){return core;}
bool events[8][8];
template<HardEvent E> void SetFlag(int id){bool &v=events[int(E)][id]; assert(!v); v=true;}
template<HardEvent E> void WaitFlag(int id){bool &v=events[int(E)][id]; assert(v); v=false;}
void verify_flags(){for(auto &e:events)for(bool v:e)assert(!v);}
size_t readHalf=0,inputCopies=0,fullBars=0;
template<int E> void PipeBarrier(){fullBars+=E==PIPE_ALL;}
struct DataCopyParams {int count,len,srcgap,dstgap;};
struct UnaryRepeatParams {int ds,ss,dr,sr;};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* ptr){p=ptr;}
    GlobalTensor operator[](int offset)const{return {p+offset};}
};
template<class T> struct LocalTensor {
    T* p;
    int n;
    LocalTensor(TPosition,int addr,int count):p((T*)(ub+addr)),n(count){
        assert(addr%32==0 && addr+count*sizeof(T)<=sizeof(ub));
    }
    LocalTensor(T* ptr,int count):p(ptr),n(count){}
    LocalTensor operator[](int off)const{assert(off>=0 && off<n); return {p+off,n-off};}
    T GetValue(int i)const{assert(i>=0 && i<n); return p[i];}
    void SetValue(int i,T value){assert(i>=0 && i<n); p[i]=value;}
    template<class U> LocalTensor<U> ReinterpretCast()const{return {(U*)p,int(n*sizeof(T)/sizeof(U))};}
};
template<class T> void bounds(LocalTensor<T> x,int n){assert(x.n>=n);}
template<class T> void bounds(GlobalTensor<T> x,int n){}
template<class D,class S> void DataCopy(D dst,S src,DataCopyParams op){
    constexpr int k=32/sizeof(*src.p);
    bounds(dst,((op.count-1)*(op.len+op.dstgap)+op.len)*k);
    bounds(src,((op.count-1)*(op.len+op.srcgap)+op.len)*k);
    if constexpr(std::is_same_v<S,GlobalTensor<half>>){readHalf+=k*op.len*op.count; ++inputCopies;}
    for(int i=0;i<op.count;i++)
        std::memcpy(dst.p+i*(op.len+op.dstgap)*k,src.p+i*(op.len+op.srcgap)*k,32*op.len);
}
template<class D,class S> void DataCopy(D dst,S src,int n){
    assert(n*sizeof(*src.p)%32==0);
    DataCopy(dst,src,DataCopyParams{1,int(n*sizeof(*src.p)/32),0,0});
}
template<class D,class S> void Cast(LocalTensor<D> dst,LocalTensor<S> src,RoundMode mode,int n){
    bounds(dst,n); bounds(src,n);
    for(int i=0;i<n;i++)dst.p[i]=mode==RoundMode::CAST_RINT ?
        D(std::nearbyint(float(src.p[i]))) : D(src.p[i]);
}
using F32=LocalTensor<float>;
void Adds(F32 d,F32 a,float c,int n,int repeat,UnaryRepeatParams op){
    assert(op.ds==1 && op.ss==1);
    for(int r=0;r<repeat;r++)for(int i=0;i<n;i++)d.p[i+r*op.dr*8]=a.p[i+r*op.sr*8]+c;
}
void Adds(F32 d,F32 a,float c,int n){for(int i=0;i<n;i++)d.p[i]=a.p[i]+c;}
template<class T> void Muls(LocalTensor<T> d,LocalTensor<T> a,T c,int n){
    bounds(d,n); bounds(a,n);
    for(int i=0;i<n;i++)d.p[i]=a.p[i]*c;
}
void Add(F32 d,F32 a,F32 b,int n){for(int i=0;i<n;i++)d.p[i]=a.p[i]+b.p[i];}
void Mul(F32 d,F32 a,F32 b,int n){for(int i=0;i<n;i++)d.p[i]=a.p[i]*b.p[i];}
void Div(F32 d,F32 a,F32 b,int n){for(int i=0;i<n;i++)d.p[i]=a.p[i]/b.p[i];}
void Exp(F32 d,F32 a,int n){for(int i=0;i<n;i++)d.p[i]=std::exp(a.p[i]);}
template<class T> void Duplicate(LocalTensor<T> d,T v,int n){bounds(d,n); std::fill_n(d.p,n,v);}
void WholeReduceSum(F32 d,F32 x,int width,int count,int ds,int ss,int stride){
    assert(width==64 && ds==1 && ss==1 && stride==8);
    bounds(d,count); bounds(x,count*width);
    for(int i=0;i<count;i++){
        float sum=0.f;
        for(int j=0;j<width;j++)sum+=x.p[i*width+j];
        d.p[i]=sum;
    }
}
}
using namespace AscendC;
"""

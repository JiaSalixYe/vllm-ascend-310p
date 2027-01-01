// SPDX-License-Identifier: Apache-2.0
// A 310P work item keeps the 128 value rows of one head in local storage.
// Match the 310P recurrent decode reduction tree and FP16 state checkpoints.
#include "kernel_operator.h"
using namespace AscendC;

template<HardEvent E> __aicore__ inline void fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void syncv() { PipeBarrier<PIPE_V>(); }

constexpr int R=128, D=128, W=R*D, T=8;
__aicore__ inline void dot(LocalTensor<float> s, LocalTensor<float> x,
                          LocalTensor<float> prod, LocalTensor<float> folded,
                          LocalTensor<float> out) {
    Mul(prod,s,x,64,R,BinaryRepeatParams{1,1,1,16,16,0});
    Mul(prod[64],s[64],x[64],64,R,BinaryRepeatParams{1,1,1,16,16,0});
    syncv();
    Add(folded,prod,prod[64],64,R,BinaryRepeatParams{1,1,1,8,16,16});
    syncv();
    WholeReduceSum(out,folded,64,R,1,1,8);
    syncv();
}
extern "C" __global__ __aicore__ void steady(GM_ADDR qp,GM_ADDR kp,GM_ADDR vp,GM_ADDR gp,GM_ADDR bp,
                                            GM_ADDR ip,GM_ADDR ctrl,GM_ADDR yp,GM_ADDR fp) {
    GlobalTensor<half> Q,K,V,B,I,Y,F;
    GlobalTensor<float> G;
    GlobalTensor<int32_t> C;
    Q.SetGlobalBuffer((__gm__ half*)qp);
    K.SetGlobalBuffer((__gm__ half*)kp);
    V.SetGlobalBuffer((__gm__ half*)vp);
    G.SetGlobalBuffer((__gm__ float*)gp);
    B.SetGlobalBuffer((__gm__ half*)bp);
    I.SetGlobalBuffer((__gm__ half*)ip);
    C.SetGlobalBuffer((__gm__ int32_t*)ctrl);
    Y.SetGlobalBuffer((__gm__ half*)yp);
    F.SetGlobalBuffer((__gm__ half*)fp);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    LocalTensor<float> s(TPosition::VECCALC,256,W);
    LocalTensor<float> tmp(TPosition::VECCALC,65792,W);
    LocalTensor<float> fold(TPosition::VECCALC,131328,W/2);
    LocalTensor<half> packed(TPosition::VECCALC,164096,W);
    LocalTensor<half> qh(TPosition::VECCALC,196864,T*D);
    LocalTensor<half> kh(TPosition::VECCALC,198912,T*D);
    LocalTensor<half> vh(TPosition::VECCALC,200960,T*R);
    LocalTensor<float> q(TPosition::VECCALC,203008,T*D);
    LocalTensor<float> k(TPosition::VECCALC,207104,T*D);
    LocalTensor<float> v(TPosition::VECCALC,211200,T*R);
    LocalTensor<float> g(TPosition::VECCALC,215296,T*16);
    LocalTensor<half> bh(TPosition::VECCALC,215808,T*16);
    LocalTensor<float> b(TPosition::VECCALC,216064,T*16);
    LocalTensor<float> delta(TPosition::VECCALC,216576,R);
    LocalTensor<float> repeat(TPosition::VECCALC,217088,R*8);
    LocalTensor<float> coeff(TPosition::VECCALC,221184,R*8);
    LocalTensor<half> out(TPosition::VECCALC,225280,T*R);
    DataCopy(info,C,8); fence<HardEvent::MTE2_S>();
    const int n=info.GetValue(0), h=info.GetValue(1);
    if(n<1 || n>=64 || (h!=4 && h!=8 && h!=16))return;
    for(int job=GetBlockIdx();job<h;job+=GetBlockNum()){
        int head=job, row=0;
        int offset=(head*D+row)*D;
        DataCopy(packed,I[offset],W);
        fence<HardEvent::MTE2_V>();
        Cast(s,packed,RoundMode::CAST_NONE,W);
        for(int t=0;t<n;t+=T){
            uint16_t count=(n-t<T ? n-t:T);
            int start=(t*h+head)*D+row;
            int first=(t*(h/2)+head/2)*D;
            DataCopyParams qk{count,D/16,static_cast<uint16_t>((h/2-1)*D/16),0};
            DataCopy(qh,Q[first],qk);
            DataCopy(kh,K[first],qk);
            DataCopy(vh,V[start],DataCopyParams{count,R/16,static_cast<uint16_t>((h*D-R)/16),0});
            int pad=(count*h+15)/16*16;
            DataCopy(g,G[t*h],pad);
            DataCopy(bh,B[t*h],pad);
            fence<HardEvent::MTE2_V>();
            Cast(q,qh,RoundMode::CAST_NONE,count*D);
            Cast(k,kh,RoundMode::CAST_NONE,count*D);
            Cast(v,vh,RoundMode::CAST_NONE,count*R);
            Cast(b,bh,RoundMode::CAST_NONE,pad);
            Exp(g,g,pad);
            syncv();
            Muls(q,q,0.08838834764831844f,count*D);
            fence<HardEvent::V_S>();
            for(int i=0;i<count;++i){
                float decay=g.GetValue(i*h+head);
                float beta=b.GetValue(i*h+head);
                Muls(s,s,decay,W); syncv();
                dot(s,k[i*D],tmp,fold,delta);
                Sub(delta,v[i*R],delta,R); syncv();
                Muls(delta,delta,beta,R); syncv();
                Adds(repeat,delta,0.f,64,8,UnaryRepeatParams{1,1,8,0});
                Adds(repeat[512],delta[64],0.f,64,8,UnaryRepeatParams{1,1,8,0}); syncv();
                v4dtrans((__ubuf__ uint32_t*)coeff.GetPhyAddr(),(__ubuf__ uint32_t*)repeat.GetPhyAddr(),64,8,false);
                v4dtrans((__ubuf__ uint32_t*)coeff[512].GetPhyAddr(),(__ubuf__ uint32_t*)repeat[512].GetPhyAddr(),64,8,false);
                syncv();
                MulAddDst(s,coeff,k[i*D],64,R,BinaryRepeatParams{1,0,1,16,1,0});
                MulAddDst(s[64],coeff,k[i*D+64],64,R,BinaryRepeatParams{1,0,1,16,1,0});
                syncv();
                dot(s,q[i*D],tmp,fold,delta);
                Cast(out[i*R],delta,RoundMode::CAST_NONE,R);
                Cast(packed,s,RoundMode::CAST_NONE,W); syncv();
                // 跨 8 行分段仍需按 FP16 状态续算。只有整条尾段的最后一步直接写出 packed。
                if(t+i+1<n){
                    Cast(s,packed,RoundMode::CAST_NONE,W); syncv();
                }
            }
            fence<HardEvent::V_MTE3>();
            DataCopy(Y[start],out,DataCopyParams{count,R/16,0,static_cast<uint16_t>((h*D-R)/16)});
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(F[offset],packed,W);
        PipeBarrier<PIPE_ALL>();
    }
}

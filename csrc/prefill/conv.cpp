#include "kernel_operator.h"
using namespace AscendC;

// dav-m200 上每核独占两个通道条带。X 为 [n+9,8192]，FP32 权重为 [4,8192]。
template<HardEvent E> __aicore__ inline void sync66(){
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void v66(){PipeBarrier<PIPE_V>();}

constexpr int ROWS66=8, WIDTH66=512, RING66=3*ROWS66;

// 每次转换 8 行。跨环尾的窗口分两次写入互不重叠的 FP32 区域。
template<int First>
__aicore__ inline void cast66(LocalTensor<float> dst,LocalTensor<half> x){
    constexpr int begin=First%RING66;
    constexpr int left=RING66-begin;
    if constexpr(left>=ROWS66){
        Cast(dst,x[begin*WIDTH66],RoundMode::CAST_NONE,ROWS66*WIDTH66);
    }else{
        Cast(dst,x[begin*WIDTH66],RoundMode::CAST_NONE,left*WIDTH66);
        Cast(dst[left*WIDTH66],x,RoundMode::CAST_NONE,(ROWS66-left)*WIDTH66);
    }
}

template<int Slot>
__aicore__ inline void taps66(LocalTensor<float> p,LocalTensor<half> x){
    constexpr int N=ROWS66*WIDTH66;
    // 新读入的 8 行位于 Slot，另外三个卷积窗口分别向前偏移 9、6、3 行。
    cast66<Slot+RING66-9>(p,x);
    cast66<Slot+RING66-6>(p[N],x);
    cast66<Slot+RING66-3>(p[2*N],x);
    cast66<Slot>(p[3*N],x);
}

extern "C" __global__ __aicore__ void conv66(GM_ADDR seq, GM_ADDR weights, GM_ADDR control, GM_ADDR out){
    constexpr int C=8192, S=WIDTH66, B=ROWS66, N=B*S;
    GlobalTensor<half> X,Y;
    GlobalTensor<float> W;
    GlobalTensor<int32_t> I;
    X.SetGlobalBuffer((__gm__ half*)seq);
    W.SetGlobalBuffer((__gm__ float*)weights);
    I.SetGlobalBuffer((__gm__ int32_t*)control);
    Y.SetGlobalBuffer((__gm__ half*)out);
    LocalTensor<int32_t> info(TPosition::VECCALC,0,8);
    LocalTensor<float> raw(TPosition::VECCALC,256,4*S);
    LocalTensor<float> w(TPosition::VECCALC,8448,4*N);
    // UB 偏移按字节计算。环形区、乘积区、输出区依次排列，末端为 172288。
    constexpr int xOff=73984, pOff=xOff+RING66*S*sizeof(half), yOff=pOff+4*N*sizeof(float);
    LocalTensor<half> x(TPosition::VECCALC,xOff,RING66*S);
    LocalTensor<float> p(TPosition::VECCALC,pOff,4*N);
    LocalTensor<half> y(TPosition::VECCALC,yOff,N);
    DataCopy(info,I,8);
    sync66<HardEvent::MTE2_S>();
    int n=info.GetValue(0);
    int order=info.GetValue(1);
    if(n<=0 || n>4096 || n%B!=0 || order<0 || order>2)return;
    for(int col=GetBlockIdx()*S;col<C;col+=8*S){
        DataCopy(raw,W[col],DataCopyParams{4,S/8,(C-S)/8,0});
        sync66<HardEvent::MTE2_V>();
        for(int t=0;t<4;t++){
            for(int z=0;z<S;z+=64){
                Adds(w[t*N+z],raw[t*S+z],0.f,64,B,UnaryRepeatParams{1,1,S/8,0});
            }
        }
        v66();
        // 历史只读一次，后续只搬新的 8 行。环内旧窗口最后 9 行原地保留。
        DataCopy(x[(RING66-9)*S],X[col],DataCopyParams{9,S/16,(C-S)/16,0});
        int slot=0;
        for(int row=0;row<n;row+=B){
            // 下一块将覆盖前一窗口最早的一行，须等该窗口的 Cast 全部读完。
            if(row)WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            DataCopy(x[slot*S],X[(row+9)*C+col],DataCopyParams{B,S/16,(C-S)/16,0});
            sync66<HardEvent::MTE2_V>();
            if(slot==0)taps66<0>(p,x);
            else if(slot==B)taps66<B>(p,x);
            else taps66<2*B>(p,x);
            if(row+B<n)SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            slot=(slot==2*B)?0:slot+B;
            v66();
            Mul(p,p,w,4*N);
            v66();
            if(order==0){
                Add(p,p,p[N],N); v66();
                Add(p,p,p[2*N],N); v66();
                Add(p,p,p[3*N],N);
            }else if(order==1){
                Add(p,p,p[N],N);
                Add(p[2*N],p[2*N],p[3*N],N); v66();
                Add(p,p,p[2*N],N);
            }else{
                Add(p,p,p[2*N],2*N); v66();
                Add(p,p,p[N],N);
            }
            v66();
            // 输出缓冲只有一份，上一轮写回完成前不能复用。
            if(row)WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            Cast(y,p,RoundMode::CAST_NONE,N);
            sync66<HardEvent::V_MTE3>();
            DataCopy(Y[row*C+col],y,DataCopyParams{B,S/16,0,(C-S)/16});
            if(row+B<n)SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

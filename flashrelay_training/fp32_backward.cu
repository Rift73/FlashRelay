// G4 and far attention backward, matching ATen's actual SM80 template on SM120.
// Each invocation accepts a variable number of windows.
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h>
#include <cstdint>
using B=PyTorchMemEffAttention::AttentionBackwardKernel<cutlass::arch::Sm80,float,true,false,false,64,64,32>;
static_assert(!B::kKernelComputesDelta && B::kNumThreads==128);
constexpr int SH=sizeof(B::SharedStorage);
constexpr int H=4,Q=1024,K=2304,D=32;
extern "C" __global__ void __launch_bounds__(B::kNumThreads,B::kMinBlocksPerSm)
fr6_fp32_backward(B::Params p){
    if (!p.advance_to_block()) return;
    B::attention_kernel(p);
}
static B::Params layout(int windows){
    B::Params p{};
    p.head_dim=D; p.head_dim_value=D;
    p.num_keys=K; p.num_queries=Q; p.num_heads=H; p.num_batches=windows;
    p.scale=0.1767766952966369f;
#ifdef SERIAL_TEST
    p.num_splits_key=1;
#else
    p.num_splits_key=36;
#endif
    p.gQ_strideB=Q*H*D; p.gK_strideB=K*H*D; p.gV_strideB=K*H*D;
    p.gQ_strideH=D; p.gK_strideH=D; p.gV_strideH=D;
    p.gB_strideB=H*Q*K; p.gB_strideH=Q*K; p.gB_strideM=K;
    p.delta_strideB=H*Q; p.delta_strideH=Q;
    return p;
}
extern "C" int fr6_init(int64_t* info){
    auto p=layout(1);
    cudaError_t err=cudaFuncSetAttribute(fr6_fp32_backward,cudaFuncAttributeMaxDynamicSharedMemorySize,SH);
    if(err!=cudaSuccess)return err;
    cudaFuncAttributes att;
    err=cudaFuncGetAttributes(&att,fr6_fp32_backward);
    if(err!=cudaSuccess)return err;
    int n=0;
    err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fr6_fp32_backward,B::kNumThreads,SH);
    if(err!=cudaSuccess)return err;
    info[0]=SH; info[1]=p.workspace_size(); info[2]=att.numRegs;
    info[3]=att.localSizeBytes; info[4]=n; info[5]=att.sharedSizeBytes;
    return 0;
}
// Array order q,k,v,bias,out,lse,dO,delta,dQ,dK,dV,dBias,workspace.
extern "C" int fr6_backward_windows(float*const*t,const int64_t*s,int windows,
                                    int64_t bytes,cudaStream_t stream){
    if (!t || !s || windows < 1 || windows > 65535) return -1;
    auto p=layout(windows);
    if (p.workspace_size()!=bytes || !t[3] || !t[11]) return -2;
    p.query_ptr=t[0]; p.key_ptr=t[1]; p.value_ptr=t[2]; p.bias_ptr=t[3];
    p.output_ptr=t[4]; p.logsumexp_ptr=t[5]; p.grad_output_ptr=t[6]; p.delta_ptr=t[7];
    p.grad_query_ptr=t[8]; p.grad_key_ptr=t[9]; p.grad_value_ptr=t[10]; p.grad_bias_ptr=t[11];
    p.workspace=t[12];
    p.q_strideB=s[0]; p.q_strideH=s[1]; p.q_strideM=s[2];
    p.k_strideB=s[3]; p.k_strideH=s[4]; p.k_strideM=s[5];
    p.v_strideB=s[6]; p.v_strideH=s[7]; p.v_strideM=s[8];
    p.bias_strideB=s[9]; p.bias_strideH=s[10]; p.bias_strideM=s[11];
    p.o_strideB=s[12]; p.o_strideH=s[13]; if(s[14]!=H*D)return -1;
    p.lse_strideB=s[15]; p.lse_strideH=s[16];
    p.gO_strideB=s[18]; p.gO_strideH=s[19]; p.gO_strideM=s[20];
    if(p.should_zero_workspace()){
        auto err=cudaMemsetAsync(t[12],0,p.workspace_size(),stream);
        if(err!=cudaSuccess)return err;
    }
    fr6_fp32_backward<<<p.getBlocksGrid(),p.getThreadsGrid(),SH,stream>>>(p);
    return cudaGetLastError();
}

// 4x32: extend the checked G4 kernel to the four FP32 far calls.
// No bias, no dropout. 24 content + 8 positional channels, scale 1/sqrt(24).

static_assert(sizeof(B::GradQTempStorage)==8208);
static_assert(SH==47360);
extern "C" int fr6_far_backward(float*const*t, const int64_t*s, int n, int h, int qn,
                      int serial, int64_t bytes, cudaStream_t stream){
    if (!t || !s || n < 1 || n > 65535 ||
        !((h == 2 && qn == 1024) || (h == 1 && qn == 256))) return -1;
    B::Params p{};
    p.head_dim=D; p.head_dim_value=D;
    p.num_keys=1024; p.num_queries=qn; p.num_heads=h; p.num_batches=n;
    p.scale=0.20412414523193154f; p.num_splits_key=serial ? 1:16;
    p.gQ_strideB=qn*h*D; p.gK_strideB=1024*h*D; p.gV_strideB=1024*h*D;
    p.gQ_strideH=D; p.gK_strideH=D; p.gV_strideH=D;
    p.delta_strideB=h*qn; p.delta_strideH=qn;
    if (p.workspace_size()!=bytes || t[3]!=nullptr || t[11]!=nullptr) return -2;
    p.query_ptr=t[0]; p.key_ptr=t[1]; p.value_ptr=t[2];
    p.output_ptr=t[4]; p.logsumexp_ptr=t[5]; p.grad_output_ptr=t[6]; p.delta_ptr=t[7];
    p.grad_query_ptr=t[8]; p.grad_key_ptr=t[9]; p.grad_value_ptr=t[10];
    p.workspace=t[12];
    p.q_strideB=s[0]; p.q_strideH=s[1]; p.q_strideM=s[2];
    p.k_strideB=s[3]; p.k_strideH=s[4]; p.k_strideM=s[5];
    p.v_strideB=s[6]; p.v_strideH=s[7]; p.v_strideM=s[8];
    p.o_strideB=s[12]; p.o_strideH=s[13]; if(s[14]!=h*D)return -3;
    p.lse_strideB=s[15]; p.lse_strideH=s[16];
    p.gO_strideB=s[18]; p.gO_strideH=s[19]; p.gO_strideM=s[20];
    if (p.should_zero_workspace()){
        auto err=cudaMemsetAsync(t[12],0,p.workspace_size(),stream);
        if(err!=cudaSuccess)return err;
    }
    fr6_fp32_backward<<<p.getBlocksGrid(),p.getThreadsGrid(),SH,stream>>>(p);
    return cudaGetLastError();
}

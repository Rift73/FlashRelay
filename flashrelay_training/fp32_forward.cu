// Forward kernel for our four FP32 v1 far calls plus G4 attention.
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#include <cstdint>
#ifndef MAX_HEAD_DIM
#define MAX_HEAD_DIM 32
#endif
#ifndef MIN_BLOCKS_PER_SM
#define MIN_BLOCKS_PER_SM 3
#endif
using F=PyTorchMemEffAttention::AttentionKernel<float,cutlass::arch::Sm80,true,64,64,MAX_HEAD_DIM,true,true>;
static_assert(F::kNumThreads==128 && F::kKeepOutputInRF);
constexpr int SH=sizeof(F::SharedStorage);
extern "C" __global__ void __launch_bounds__(F::kNumThreads,MIN_BLOCKS_PER_SM)
fr6_fp32_forward(F::Params p) {
  if (p.advance_to_block()) F::attention_kernel(p);
}
extern "C" int fr6_init(int64_t* info) {
  cudaError_t err=cudaFuncSetAttribute(fr6_fp32_forward,cudaFuncAttributeMaxDynamicSharedMemorySize,SH);
  if(err!=cudaSuccess)return err;
  cudaFuncAttributes att;
  err=cudaFuncGetAttributes(&att,fr6_fp32_forward);
  if(err!=cudaSuccess)return err;
  int n=0;
  err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fr6_fp32_forward,F::kNumThreads,SH);
  if(err!=cudaSuccess)return err;
  info[0]=SH; info[1]=att.numRegs; info[2]=att.localSizeBytes; info[3]=n;
  info[4]=att.sharedSizeBytes;
  return 0;
}
extern "C" int fr6_forward(float*const* t,const int64_t* s,int n,int h,int qn,int kn,cudaStream_t stream) {
  if (!t || !s || n < 1 || n > 65535) return -1;
  bool bias = h == 4 && qn == 1024 && kn == 2304;
  bool far = kn == 1024 && ((h == 2 && qn == 1024) || (h == 1 && qn == 256));
  if (!bias && !far) return -1;
  if (bias != bool(t[3]) || !t[4] || !t[5]) return -2;
  F::Params p{};
  p.num_queries=qn;p.num_keys=kn;p.num_keys_absolute=kn;
  p.head_dim=32;p.head_dim_value=32;p.num_heads=h;p.num_batches=n;
  p.scale=bias ? 0.1767766952966369f : 0.20412414523193154f;
  p.query_ptr=t[0];p.key_ptr=t[1];p.value_ptr=t[2];p.attn_bias_ptr=t[3];
  p.output_ptr=t[4];p.logsumexp_ptr=t[5];
  p.q_strideB=s[0];p.q_strideH=s[1];p.q_strideM=s[2];
  p.k_strideB=s[3];p.k_strideH=s[4];p.k_strideM=s[5];
  p.v_strideB=s[6];p.v_strideH=s[7];p.v_strideM=s[8];
  p.bias_strideB=s[9];p.bias_strideH=s[10];p.bias_strideM=s[11];
  p.o_strideM=32*h;
  fr6_fp32_forward<<<p.getBlocksGrid(),p.getThreadsGrid(),SH,stream>>>(p);
  return cudaGetLastError();
}

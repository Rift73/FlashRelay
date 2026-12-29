// FlashRelay Six BF16 OCAB, runtime window count, forward pass.
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#include <cstdint>
#if !defined(BF211) || !defined(SIX_BF16_NARROW201)
#error "Use -DBF211 and the pinned fr6_bf16_forward overlay before torch/include"
#endif
using BF=cutlass::bfloat16_t;
using F=PyTorchMemEffAttention::AttentionKernel<BF,cutlass::arch::Sm80,true,64,64,32,false,true>;
static_assert(F::kPreloadV && F::MM1::WarpCount::kM==4 && F::MM1::Mma::FragmentC::kElements==16);
static_assert(F::MM0::AccumulatorSharedStorage::ShapeAccum::kColumn==72);
static_assert(F::kNumThreads==128 && F::kKeepOutputInRF);
constexpr int SH=sizeof(F::SharedStorage);
static_assert(SH == 14848);
extern "C" __global__ void __launch_bounds__(F::kNumThreads,3)
fr6_bf16_forward(F::Params p) {
  if (p.advance_to_block()) F::attention_kernel(p);
}
extern "C" __attribute__((visibility("default"))) int fr6_init(int64_t* info) {
  if (!info) return -1;
  cudaError_t err=cudaFuncSetAttribute(fr6_bf16_forward,cudaFuncAttributeMaxDynamicSharedMemorySize,SH);
  if(err!=cudaSuccess)return err;
  cudaFuncAttributes att;
  err=cudaFuncGetAttributes(&att,fr6_bf16_forward);
  if(err!=cudaSuccess)return err;
  int n=0;
  err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fr6_bf16_forward,F::kNumThreads,SH);
  if(err!=cudaSuccess)return err;
  info[0]=SH; info[1]=att.numRegs; info[2]=att.localSizeBytes; info[3]=n;
  info[4]=att.sharedSizeBytes;
  return n ? 0 : -3;
}
// t = [q,k,v,bias,o,lse], s = first three element strides per input, in order.
extern "C" __attribute__((visibility("default"))) int fr6_forward(void*const* t,const int64_t* s,int n,int h,int qn,int kn,cudaStream_t stream) {
  if (!t || !s || n < 1 || n > 65535 || h != 4 || qn != 1024 || kn != 2304) return -1;
  for(int i=0;i<6;i++)if(!t[i]||(reinterpret_cast<uintptr_t>(t[i])&15))return -2;
  auto triple = [s](int i, int64_t b, int64_t heads, int64_t m) {
    return s[3*i] == b && s[3*i+1] == heads && s[3*i+2] == m;
  };
  const bool head = triple(1,294912,73728,32) && triple(2,294912,73728,32);
  const bool token = triple(1,294912,32,128) && triple(2,294912,32,128);
  if (!(head || token) || !triple(0,131072,32768,32) ||
      !triple(3,0,2359296,2304)) return -5;
  F::Params p{};
  p.num_queries=qn;p.num_keys=kn;p.num_keys_absolute=kn;
  p.head_dim=32;p.head_dim_value=32;p.num_heads=h;p.num_batches=n;
  p.scale=0.1767766952966369f;
  p.query_ptr=static_cast<BF*>(t[0]);p.key_ptr=static_cast<BF*>(t[1]);p.value_ptr=static_cast<BF*>(t[2]);p.attn_bias_ptr=static_cast<BF*>(t[3]);
  p.output_ptr=static_cast<BF*>(t[4]);p.logsumexp_ptr=static_cast<float*>(t[5]);
  p.q_strideB=s[0];p.q_strideH=s[1];p.q_strideM=s[2];
  p.k_strideB=s[3];p.k_strideH=s[4];p.k_strideM=s[5];
  p.v_strideB=s[6];p.v_strideH=s[7];p.v_strideM=s[8];
  p.bias_strideB=s[9];p.bias_strideH=s[10];p.bias_strideM=s[11];
  p.o_strideM=32*h;
  fr6_bf16_forward<<<p.getBlocksGrid(),p.getThreadsGrid(),SH,stream>>>(p);
  return cudaGetLastError();
}

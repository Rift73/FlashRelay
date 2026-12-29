// FlashRelay Six BF16 OCAB, variable window count. Requires the included D32 header patch.
// SERIAL_TEST changes the split count for comparison to *one-split* ATen only.
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h>
#include <cstdint>
#include <type_traits>

#ifndef SIX_BF16_NARROW201
#error "Expected the pinned narrow201 overlay before torch/include"
#endif

namespace {
using BF = cutlass::bfloat16_t;
using B = PyTorchMemEffAttention::AttentionBackwardKernel<
    cutlass::arch::Sm80, BF, true, false, true, 64, 64, 32, true>;
constexpr int H = 4, Q = 1024, K = 2304, D = 32;
constexpr int SH = sizeof(B::SharedStorage);
#ifdef SERIAL_TEST
constexpr int SPLITS = 1;
#else
constexpr int SPLITS = K / 64;
#endif
constexpr int WIDTH = 32;
static_assert(SH == 27904);
static_assert(B::kNumThreads == 128 && B::kMinBlocksPerSm == 3 &&
              B::kPreload && B::kKernelComputesDelta && B::kOutputInRF &&
              B::kNeedsAccumGradQ && !B::kNeedsAccumGradK && !B::kNeedsAccumGradV);
static_assert(B::MatmulGradK::DefaultMmaFromSmem::kIsTransposedA);
static_assert(B::MatmulQK::AccumulatorSharedStorage::ShapeAccum::kColumn == 72 &&
              B::MatmulDOIVJ::AccumulatorSharedStorage::ShapeAccum::kColumn == 72);
static_assert(sizeof(B::GradQTempStorage) == 16 + 64 * WIDTH * sizeof(float));

template <class G>
constexpr bool good_tile() {
    using M = typename G::Mma;
    using Op = typename M::Operator;
    return G::ThreadblockShape::kM == 64 && G::ThreadblockShape::kN == WIDTH &&
           G::ThreadblockShape::kK == 32 && G::WarpShape::kM == WIDTH/2 &&
           G::WarpShape::kN == 32 && G::WarpShape::kK == 32 &&
           G::WarpCount::kCount == 4 && G::WarpCount::kK == 1 &&
           G::InstructionShape::kM == 16 && G::InstructionShape::kN == 8 &&
           G::InstructionShape::kK == 8 && M::kSmemContainsEntireB &&
           M::kNumStagesConcurrentLoad == 2 && M::kWarpGemmIterations1 == 4 &&
           M::Detail::TBLoadIterationsB1 == WIDTH/32 &&
           Op::FragmentA::kElements == WIDTH/8 && Op::FragmentB::kElements == 8 &&
           std::is_same_v<typename Op::FragmentA, typename M::WarpIteratorA1::Fragment> &&
           std::is_same_v<typename Op::ElementC, float> &&
           M::FragmentC::kElements == WIDTH/2 && G::DefaultOutputOp::kCount == 8 &&
           G::AccumTileGmem::kElementsStored == 64 * WIDTH;
}
static_assert(good_tile<B::MatmulGradV>() && good_tile<B::MatmulGradQ>() &&
              good_tile<B::MatmulGradK>(), "unexpected CUTLASS gradient mapping");

__global__ void __launch_bounds__(B::kNumThreads, B::kMinBlocksPerSm)
fr6_bf16_backward(B::Params p) {
    if (p.advance_to_block()) B::attention_kernel(p);
}

B::Params layout(int windows) {
    B::Params p{};
    p.head_dim = p.head_dim_value = D;
    p.num_keys = K; p.num_queries = Q; p.num_heads = H; p.num_batches = windows;
    p.num_splits_key = SPLITS; p.scale = 0.1767766952966369f;
    p.gQ_strideB = Q*H*D;
    p.gK_strideB = p.gV_strideB = K*H*D;
    p.gQ_strideH = p.gK_strideH = p.gV_strideH = D;
    p.gB_strideB = H*Q*K; p.gB_strideH = Q*K; p.gB_strideM = K;
    p.delta_strideB = H*Q; p.delta_strideH = Q;
    return p;
}
} // namespace

// Host array, six int64s as in fr6_init. Call before graph capture.
extern "C" __attribute__((visibility("default"))) int fr6_init(int64_t* info) {
    if (!info) return -1;
    auto p = layout(1);
    if (p.workspace_size() != int64_t(H)*(Q/64)*sizeof(B::GradQTempStorage))
        return -2;
    cudaFuncAttributes attr{};
    int active = 0;
    auto err = cudaFuncGetAttributes(&attr, fr6_bf16_backward);
    if (err != cudaSuccess) return err;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, fr6_bf16_backward, B::kNumThreads, SH);
    if (err != cudaSuccess) return err;
    info[0] = SH; info[1] = p.workspace_size(); info[2] = attr.numRegs;
    info[3] = attr.localSizeBytes; info[4] = active; info[5] = attr.sharedSizeBytes;
    return active ? 0 : -3;
}

// Host arrays: device pointers q,k,v,bias,out,lse,dO,delta,dQ,dK,dV,dBias,ws;
// s = concatenated first three element strides of pointers 0..6.
// Caller owns shapes, types, disjoint spans, allocation sizes, device, stream.
extern "C" __attribute__((visibility("default"))) int fr6_backward_windows(
    void* const* t, const int64_t* s, int windows, int64_t bytes, cudaStream_t stream) {
    if (!t || !s || windows < 1 || windows > 65535) return -1;
    for (int i = 0; i < 13; ++i)
        if (!t[i] || (reinterpret_cast<uintptr_t>(t[i]) & 15)) return -4;
    auto triple = [s](int i, int64_t b, int64_t h, int64_t m) {
        return s[3*i] == b && s[3*i+1] == h && s[3*i+2] == m;
    };
    bool replay = triple(1,K*H*D,D,H*D) && triple(2,K*H*D,D,H*D);
    bool eager = triple(1,K*H*D,K*D,D) && triple(2,K*H*D,K*D,D);
    if (!(replay || eager) || !triple(0,Q*H*D,Q*D,D) ||
        !triple(3,0,Q*K,K) || !triple(4,Q*H*D,D,H*D) ||
        !triple(5,H*Q,Q,1) || !triple(6,Q*H*D,D,H*D)) return -5;

    auto p = layout(windows);
    if (p.workspace_size() != bytes) return -2;
    p.query_ptr = static_cast<BF*>(t[0]); p.key_ptr = static_cast<BF*>(t[1]);
    p.value_ptr = static_cast<BF*>(t[2]); p.bias_ptr = static_cast<BF*>(t[3]);
    p.output_ptr = static_cast<BF*>(t[4]); p.logsumexp_ptr = static_cast<float*>(t[5]);
    p.grad_output_ptr = static_cast<BF*>(t[6]); p.delta_ptr = static_cast<float*>(t[7]);
    p.grad_query_ptr = static_cast<BF*>(t[8]); p.grad_key_ptr = static_cast<BF*>(t[9]);
    p.grad_value_ptr = static_cast<BF*>(t[10]); p.grad_bias_ptr = static_cast<BF*>(t[11]);
    p.workspace = static_cast<float*>(t[12]);
    p.q_strideB = s[0]; p.q_strideH = s[1]; p.q_strideM = s[2];
    p.k_strideB = s[3]; p.k_strideH = s[4]; p.k_strideM = s[5];
    p.v_strideB = s[6]; p.v_strideH = s[7]; p.v_strideM = s[8];
    p.bias_strideB = s[9]; p.bias_strideH = s[10]; p.bias_strideM = s[11];
    p.o_strideB = s[12]; p.o_strideH = s[13];
    p.lse_strideB = s[15]; p.lse_strideH = s[16];
    p.gO_strideB = s[18]; p.gO_strideH = s[19]; p.gO_strideM = s[20];
    if (p.should_zero_workspace()) {
        auto err = cudaMemsetAsync(p.workspace, 0, p.workspace_size(), stream);
        if (err != cudaSuccess) return err;
    }
    fr6_bf16_backward<<<p.getBlocksGrid(), p.getThreadsGrid(), SH, stream>>>(p);
    return cudaGetLastError();
}

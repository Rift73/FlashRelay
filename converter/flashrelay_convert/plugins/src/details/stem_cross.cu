// G0 origin-1 stem + crossing; keep the rounded side activation in registers.
#include "fr_plugin_common.h"
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <new>

namespace stem138 {
using namespace nvinfer1;
using h = __half;

__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
    *reinterpret_cast<uint2*>(ptr) = v;
}
__device__ __forceinline__ uint2 ld_u2_cs(void const* ptr) {
    return __ldg(reinterpret_cast<uint2 const*>(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
__device__ __forceinline__ int jc_swz(int r, int c) { return c ^ ((r & 3) << 1) ^ ((r & 4) << 3); }

__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

struct __align__(16) Storage {
    union {
        struct { h patch[180][80]; h weights[2][128][32]; } main;
        h tiles[128][128];
        struct { h smY[153][128]; h smW[4][32][32]; } comp;
        h smJ[128][128];
    };
    uint4 bias[16];
};
static_assert(sizeof(Storage)==47616);
__global__ __launch_bounds__(256,2)
void stem_cross138(const h* __restrict__ src, const h* __restrict__ rgb,
    const h* __restrict__ w,const h* __restrict__ b,
    const h* __restrict__ X,const h* __restrict__ G, const h* __restrict__ OFF,
    const h* __restrict__ W2T_PH, const h* __restrict__ B2_PH,h* __restrict__ B_OUT){
    __shared__ Storage sm;
    constexpr int O=1;
    constexpr bool PACKED=false;
    const int x0=blockIdx.x*16, y0=blockIdx.y*8;
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    uint2 side[16];
    {
    int const t=tid;
    constexpr int WM=2,H=8;
    constexpr bool SW=true;
    int wm=warp/2,wn=warp%2;
    auto vec=[&](int r,int c){return &sm.main.patch[r][8*(c^((r>>2)&1))];};
    auto pos=[](int ty,int tx,int u){
        int y=2*ty+(u>>1)+O,x=2*tx+(u&1)+O;
        return (y==576?574:y)*576+(x==576?574:x);
    };
    auto put=[&](int r,int q,const h* p){
        *reinterpret_cast<uint2*>(vec(r,q/2)+4*(q&1))=*reinterpret_cast<const uint2*>(p);
    };
    auto gather=[&](int e){
        if(t>=180)return;
        int ty=y0+t/18-1,tx=x0+t%18-1;
        uint4 v[4]={};
        if((unsigned)ty<288u && (unsigned)tx<288u){
            #pragma unroll
            for(int j=0;j<4;j++)v[j]=__ldg(reinterpret_cast<const uint4*>(src+pos(ty,tx,j)*16)+e);
        }
        #pragma unroll
        for(int k=0;k<8;k++){
            __align__(8) h q[4];
            #pragma unroll
            for(int u=0;u<4;u++)q[u]=reinterpret_cast<h*>(&v[u])[k];
            put(t,3+8*e+k,q);
        }
        if(e){__align__(8) h q[4]={};put(t,19,q);}
    };
    auto wt=[&](int s){
        #pragma unroll
        for(int j=0;j<2;++j){
            int r=t/4+j*64,c=t&3;
            cp_async_16_cg(&sm.main.weights[s&1][r][(c^((r>>1)&3))*8],w+(s*128+r)*32+c*8);
        }
    };
    if(t<16)cp_async_16_cg(sm.bias+t,b+t*8);
    wt(0);
    if constexpr(PACKED){
        #pragma unroll
        for(int j=t;j<1800;j+=256){
            int r=j/10,c=j%10,ty=y0+r/18-1,tx=x0+r%18-1;
            bool valid=(unsigned)ty<288u && (unsigned)tx<288u;
            int p=valid?ty*288+tx:0;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(vec(r,c)));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(src+p*80+c*8),"r"(valid?16:0));
        }
        cp_async_commit();
    }else{
        cp_async_commit();
        gather(0);
        #pragma unroll
        for(int j=t;j<540;j+=256){
            int r=j/3,c=j%3,ty=y0+r/18-1,tx=x0+r%18-1;
            __align__(8) h q[4]={};
            if((unsigned)ty<288u && (unsigned)tx<288u){
                #pragma unroll
                for(int u=0;u<4;++u)q[u]=__ldg(rgb+c*576*576+pos(ty,tx,u));
            }
            put(r,c,q);
        }
    }
    unsigned z[WM][8][2]={};
    #pragma unroll
    for(int st=0;st<23;st++){
        cp_async_wait<0>(); __syncthreads();
        if(st<22){wt(st+1);cp_async_commit();}
        if(!PACKED && st==4)gather(1);
        #pragma unroll
        for(int k=0;k<2;k++){
            const int idx=2*(st-18)+k;
            if(st>=18 && idx==9)continue;
            int s=st<18?st%9:idx,c0=st<18?st/9*4+k*2:8;
            unsigned a[WM][4];
            #pragma unroll
            for(int m=0;m<WM;m++){
                int r=(wm*WM+m+s/3)*18+(lane&15)+s%3;
                ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],vec(r,c0+(lane>>4)));
            }
                #pragma unroll
                for(int n=0;n<4;n++){
                    unsigned v[4];
                    int r=wn*64+n*16+(lane&7)+((lane>>4)*8);
                    int c=(k*2+((lane>>3)&1))^((r>>1)&3);
                    ldmatrix_x4(v[0],v[1],v[2],v[3], &sm.main.weights[st&1][r][8*c]);
                    #pragma unroll
                    for(int m=0;m<WM;m++){
                        #pragma unroll
                        for(int i=0;i<2;i++){
                            auto &d=z[m][n*2+i];
                            mma_m16n8k16_f16(d[0],d[1],a[m][0],a[m][1],a[m][2],a[m][3],v[i*2],v[i*2+1],d[0],d[1]);
                        }
                    }
                }
            }
    }
    cp_async_wait<0>(); __syncthreads();
    #pragma unroll
    for(int m=0;m<WM;m++){
        #pragma unroll
        for(int n=0;n<4;n++){
            int r=(wm*WM+m)*16+(lane&15);
            int c=(wn*8+n*2+(lane>>4))^(r&7);
            if constexpr(SW){
                unsigned smp=static_cast<unsigned>(__cvta_generic_to_shared(&sm.tiles[r][c*8]));
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::
                        "r"(smp),"r"(z[m][n*2][0]),"r"(z[m][n*2][1]),"r"(z[m][n*2+1][0]),"r"(z[m][n*2+1][1]):"memory");
            }else{
                #pragma unroll
                for(int i=0;i<2;i++) {
                    #pragma unroll
                    for(int j=0;j<2;j++){
                        int u=(wm*WM+m)*16+(lane>>2)+j*8;
                        int v=(wn*8+n*2+i)^(u&7);
                        *reinterpret_cast<unsigned*>(&sm.tiles[u][v*8+2*(lane&3)])=z[m][n*2+i][j];
                    }
                }
            }
        }
    }
    __syncthreads();

    uint2 bs=reinterpret_cast<uint2 const*>(sm.bias)[lane];
    #pragma unroll
    for(int j=0;j<16;++j){
        int r=warp+8*j;
        uint2 v=reinterpret_cast<uint2 const*>(sm.tiles[r])[lane^((r&7)<<1)];
        #pragma unroll
        for(int u=0;u<2;u++){
            auto& a=reinterpret_cast<half2*>(&v)[u];
            a=__hadd2(a,reinterpret_cast<half2*>(&bs)[u]);
        }
        side[j]=v;
    }
    __syncthreads();
    }
    constexpr int H=288,W=288,HW9=153;
    // Step 1: Load 17x9 = 153 inputs and compute exact FP32 LN32 into sm.comp.smY[153][128]
    {
        uint2 const qg = reinterpret_cast<uint2 const*>(G)[lane];
        uint2 const qo = reinterpret_cast<uint2 const*>(OFF)[lane];
        float2 const g0 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.x));
        float2 const g1 = __half22float2(*reinterpret_cast<__half2 const*>(&qg.y));
        float2 const o0 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.x));
        float2 const o1 = __half22float2(*reinterpret_cast<__half2 const*>(&qo.y));
        #pragma unroll
        for (int idx = warp; idx < HW9; idx += 8) {
            int const hy = idx / 17, hx = idx - hy * 17;
            int const yy = min(y0 + hy, H - 1), xx = min(x0 + hx, W - 1);
            uint2 const qx = __ldg(reinterpret_cast<uint2 const*>(X + static_cast<size_t>(yy * W + xx) * 128) + lane);
            float2 const u = __half22float2(*reinterpret_cast<__half2 const*>(&qx.x));
            float2 const v = __half22float2(*reinterpret_cast<__half2 const*>(&qx.y));
            float s = u.x + u.y + v.x + v.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            float const mean = s * (1.0f / 128.0f);
            float const d0 = u.x - mean, d1 = u.y - mean, d2 = v.x - mean, d3 = v.y - mean;
            float sq = d0*d0 + d1*d1 + d2*d2 + d3*d3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            float const inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-5f);
            __half2 const lo = __floats2half2_rn(fmaf(d0 * inv, g0.x, o0.x), fmaf(d1 * inv, g0.y, o0.y));
            __half2 const hi = __floats2half2_rn(fmaf(d2 * inv, g1.x, o1.x), fmaf(d3 * inv, g1.y, o1.y));
            // Conflict-free smY XOR swizzle (8-way -> 1-way)
            reinterpret_cast<uint2*>(sm.comp.smY[idx])[lane ^ ((idx & 7) << 1)] =
                make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi));
        }
    }
    __syncthreads();

    // Step 2: 8 warps compute 4 phases x 64 rows x 32 cols:
    //   ph = warp >> 1 (0..3), rh = warp & 1 (0 -> rows 0..31, 1 -> rows 32..63)
    //   Phase mapping: ph=0 -> (dy=0,dx=0, w_idx=3), ph=1 -> (0,1, w_idx=2), ph=2 -> (1,0, w_idx=1), ph=3 -> (1,1, w_idx=0)
    int const ph = warp >> 1;
    int const rh = warp & 1;
    int const dy = (ph >> 1) & 1, dx = ph & 1;
    int const w_idx = 3 - ph;

    // Each warp holds 4 M-tiles (16 rows each) x 4 N-tiles (8 cols each) in FP16 acc (matching Triton out_dtype=fp16!)
    unsigned acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = 0u;

    // Precompute the 2x16 row indices in smY[153] for ldmatrix!
    int const lane_r = lane & 15;
    int const lane_kh = (lane >> 4) << 3; // 0 or 8 halfs
    int smy_row[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int const r = rh * 64 + mi * 16 + lane_r;
        int const oy = r >> 4, ox = r & 15;
        smy_row[mi] = (oy + dy) * 17 + (ox + dx);
    }

    // 4 K-slices of 32 (4 * 32 * 32 = 4096 halfs = 512 uint4s / 256 threads = 2 uint4s/thread!)
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int const k_off = ks * 32;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int const u4 = tid + it * 256; // 0..511
            int const p_ld = u4 >> 7;      // 0..3
            int const rem = u4 & 127;
            int const r_w = rem >> 2;      // 0..31
            int const c8 = rem & 3;        // 0..3 (8 halfs each = 32)
            reinterpret_cast<uint4*>(sm.comp.smW[p_ld][r_w])[c8 ^ ((r_w >> 1) & 3)] =
                __ldg(reinterpret_cast<uint4 const*>(W2T_PH + (static_cast<size_t>(p_ld) * 32 + r_w) * 128 + k_off + c8 * 8));
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int const kk = kh * 16;
            unsigned a_frag[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int const yr = smy_row[mi];
                int const yc = (k_off + kk + lane_kh) ^ ((yr & 7) << 3);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            &sm.comp.smY[yr][yc]);
            }
            #pragma unroll
            for (int nj2 = 0; nj2 < 2; ++nj2) {
                unsigned b0, b1, b2, b3;
                int const wr = nj2 * 16 + lane_r;
                int const wc = (kk + lane_kh) ^ (((wr >> 1) & 3) << 3);
                ldmatrix_x4(b0, b1, b2, b3,
                            &sm.comp.smW[w_idx][wr][wc]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_m16n8k16_f16(acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b0, b2, acc[mi][nj2*2+0][0], acc[mi][nj2*2+0][1]);
                    mma_m16n8k16_f16(acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1],
                                     a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                     b1, b3, acc[mi][nj2*2+1][0], acc[mi][nj2*2+1][1]);
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Add phase bias and scatter directly into interleaved sm.smJ[64][128] (4*col + ph)!
    int const g_row = lane >> 2;       // 0..7
    int const g_col = (lane & 3) * 2;  // 0,2,4,6
    float b_lo[4], b_hi[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int const c0 = ni * 8 + g_col;
        b_lo[ni] = __half2float(B2_PH[w_idx * 32 + c0]);
        b_hi[ni] = __half2float(B2_PH[w_idx * 32 + c0 + 1]);
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int const r0 = rh * 64 + mi * 16 + g_row;
        int const r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int const c0 = ni * 8 + g_col;
            float2 const f0 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][0]));
            float2 const f1 = __half22float2(*reinterpret_cast<__half2 const*>(&acc[mi][ni][1]));
            sm.smJ[r0][jc_swz(r0, (c0 + 0) * 4 + ph)] = __float2half_rn(f0.x + b_lo[ni]);
            sm.smJ[r0][jc_swz(r0, (c0 + 1) * 4 + ph)] = __float2half_rn(f0.y + b_hi[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 0) * 4 + ph)] = __float2half_rn(f1.x + b_lo[ni]);
            sm.smJ[r1][jc_swz(r1, (c0 + 1) * 4 + ph)] = __float2half_rn(f1.y + b_hi[ni]);
        }
    }
    __syncthreads();

    // Do not change the two independent rounding sites: scatter J, then S+J.
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int const r = warp + it * 8;
        int const oy = r >> 4, ox = r & 15;
        int const gy = y0 + oy, gx = x0 + ox;
        if (gy >= H || gx >= W) continue;
        size_t const p = static_cast<size_t>(gy) * W + gx;
        int const jlane = lane ^ ((r & 2) >> 1) ^ ((r & 4) << 1);
        uint2 const zj = reinterpret_cast<uint2 const*>(sm.smJ[r])[jlane];
        uint2 const qj = (r & 1) ? make_uint2(zj.y, zj.x) : zj;
        uint2 const qs = side[it];
        float2 const ju = __half22float2(*reinterpret_cast<__half2 const*>(&qj.x));
        float2 const jv = __half22float2(*reinterpret_cast<__half2 const*>(&qj.y));
        float2 const su = __half22float2(*reinterpret_cast<__half2 const*>(&qs.x));
        float2 const sv = __half22float2(*reinterpret_cast<__half2 const*>(&qs.y));
        __half2 const blo = __floats2half2_rn(su.x + ju.x, su.y + ju.y);
        __half2 const bhi = __floats2half2_rn(sv.x + jv.x, sv.y + jv.y);
        st_u2_cs(reinterpret_cast<uint2*>(B_OUT + p * 128) + lane, make_uint2(*reinterpret_cast<unsigned const*>(&blo), *reinterpret_cast<unsigned const*>(&bhi)));
    }
}

struct Shape117 {
    int rank, d[4];
    bool matches(PluginTensorDesc const& v) const noexcept {
        if (v.type != DataType::kHALF || v.format != TensorFormat::kLINEAR ||
            v.dims.nbDims != rank) return false;
        for (int i = 0; i < rank; ++i) if (v.dims.d[i] != d[i]) return false;
        return true;
    }
};
constexpr Shape117 image{4,{1,288,288,128}}, vec{1,{128}};
constexpr Shape117 cross_in[] = {{4,{1,576,576,16}}, {4,{1,3,576,576}}, {3,{23,128,32}}, vec, image, vec, vec, {3,{4,32,128}}, {2,{4,32}}};

struct Contract {
    static constexpr int count = 9;
    static constexpr char const* name = "Six_StemCrossB";
    static bool input(int i, PluginTensorDesc const& d) noexcept {
        return cross_in[i].matches(d);
    }
};

// One scratch plugin, fixed graph and no aliasing.
class Op final : public IPluginV3, public IPluginV3OneCore,
                 public IPluginV3OneBuild, public IPluginV3OneRuntime {
    using C = Contract;
    PluginFieldCollection fields_{0, nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return C::name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (!out || !in || no != 1 || ni != C::count) return 1;
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
                            DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || ns != 0) return 1;
        out[0] = in[4];
        return 0;
    }
    bool supportsFormatCombination(int32_t p, DynamicPluginTensorDesc const* io,
                                   int32_t ni, int32_t no) noexcept override {
        return io && ni == C::count && no == 1 && p >= 0 && p <= ni &&
               io[p].desc.type == DataType::kHALF && io[p].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni,
                            DynamicPluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || !image.matches(out[0].desc)) return 1;
        for (int i = 0; i < ni; ++i) if (!C::input(i, in[i].desc)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t,
                            DynamicPluginTensorDesc const*, int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
                          PluginTensorDesc const* out, int32_t no) noexcept override {
        if (!in || !out || ni != C::count || no != 1 || !image.matches(out[0])) return 1;
        for (int i = 0; i < ni; ++i) if (!C::input(i, in[i])) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* d, PluginTensorDesc const* od,
                    void const* const* in, void* const* out, void*, cudaStream_t stream) noexcept override {
        if (!in || !out || !out[0] || onShapeChange(d, C::count, od, 1)) return 1;
        for (int i = 0; i < C::count; ++i) if (!in[i] || in[i] == out[0]) return 1;
        auto arg = [&](int i) { return static_cast<h const*>(in[i]); };
        h* y = static_cast<h*>(out[0]);
        {
            stem_cross138<<<dim3(18,36),256,0,stream>>>(arg(0),arg(1),arg(2),arg(3),arg(4),arg(5),arg(6),arg(7),arg(8),y);
            return cudaGetLastError()==cudaSuccess?0:1;
        }
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &fields_; }
};

class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields_{0, nullptr};
public:
    char const* getPluginName() const noexcept override { return Contract::name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* f, TensorRTPhase) noexcept override {
        if (f && f->nbFields) return nullptr;
        return new (std::nothrow) Op;
    }
};
} // namespace stem138

nvinfer1::IPluginCreatorInterface* const* six_group_stem_cross(int32_t& n) noexcept {
    static stem138::Creator cross;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&cross};
    n = 1;
    return creators;
}

// Shared channel kernels. Keep each translation unit in its own namespace.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <new>
#include <cstdint>
#include <type_traits>

namespace SIX_CHANNEL_NAMESPACE {
using namespace nvinfer1;
constexpr int N = 288 * 288;
constexpr int C = 128;
constexpr int P = N / 128;

// Four adjacent channels per thread. No lane reads down the image stride
// during global pooling. Keep the large intermediate in its native layout.
__global__ __launch_bounds__(256, 4)
void pool128(half const* __restrict__ z, float* __restrict__ sums) {
    int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float4 acc = make_float4(0,0,0,0);
    auto base = reinterpret_cast<uint2 const*>(z + blockIdx.x * 128 * C);
    #pragma unroll
    for (int i=0;i<16;++i) {
        uint2 u = base[i*256+t];
        float2 a = __half22float2(*reinterpret_cast<half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<half2*>(&u.y));
        acc.x+=a.x; acc.y+=a.y; acc.z+=b.x; acc.w+=b.y;
    }
    __shared__ float4 tile[8][32];
    tile[warp][lane]=acc;
    __syncthreads();
    if(warp==0) {
        #pragma unroll
        for(int j=1;j<8;j++) {
            float4 r=tile[j][lane];
            acc.x+=r.x; acc.y+=r.y; acc.z+=r.z; acc.w+=r.w;
        }
        reinterpret_cast<float4*>(sums)[blockIdx.x*32+lane]=acc;
    }
}

__global__ __launch_bounds__(256)
void reduce128(float const* __restrict__ sums, float* __restrict__ pooled) {
    int const t=threadIdx.x, lane=t&31, warp=t>>5;
    float4 acc=make_float4(0,0,0,0);
    #pragma unroll
    for(int i=0;i<3;++i) {
        float4 a=reinterpret_cast<float4 const*>(sums)[blockIdx.x*24*32+i*256+t];
        acc.x+=a.x; acc.y+=a.y; acc.z+=a.z; acc.w+=a.w;
    }
    __shared__ float4 tile[8][32];
    tile[warp][lane]=acc;
    __syncthreads();
    if(warp==0) {
        #pragma unroll
        for(int i=1;i<8;i++){
            float4 a=tile[i][lane];
            acc.x+=a.x; acc.y+=a.y; acc.z+=a.z; acc.w+=a.w;
        }
        reinterpret_cast<float4*>(pooled)[blockIdx.x*32+lane]=acc;
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

template<bool Cab=false>
__global__ __launch_bounds__(Cab?256:512)
void channel128(float const* pooled, float const* w0, float const* b0,
                float const* w1, float const* b1, half* gate){
    int t=threadIdx.x, lane=t%32, warp=t/32;
    __shared__ float means[128], hidden[16];
    if(t<128) {
        float x=0;
        #pragma unroll
        for(int i=0;i<27;++i) x+=pooled[i*C+t];
        means[t]=x*(1.f/N);
    }
    __syncthreads();
    float a=0;
    #pragma unroll
    for(int i=0;i<4;++i) a=fmaf(means[i*32+lane],w0[warp*C+i*32+lane],a);
    #pragma unroll
    for(int i=16;i>0;i>>=1) a+=__shfl_xor_sync(0xffffffffu,a,i);
    if(lane==0) hidden[warp]=a+b0[warp];
    __syncthreads();
    if(t<8) {
        if constexpr(Cab) hidden[t]=fmaxf(hidden[t],0.f);
        else hidden[t]=hidden[t]*sigmoid(hidden[t])*hidden[t+8];
    }
    __syncthreads();
    if(t<128) {
        a=b1[t];
        #pragma unroll
        for(int i=0;i<8;++i) a=fmaf(w1[t*8+i],hidden[i],a);
        gate[t]=__float2half_rn(sigmoid(a)*0.01f);
    }
}

__global__ __launch_bounds__(256,4)
void merge128(half const* __restrict__ x,half const* __restrict__ z,half const* __restrict__ gate,half* __restrict__ y) {
    int i=blockIdx.x*256+threadIdx.x;
    uint4 a=reinterpret_cast<uint4 const*>(x)[i], b=reinterpret_cast<uint4 const*>(z)[i];
    uint4 g=reinterpret_cast<uint4 const*>(gate)[i&15];
    #pragma unroll
    for(int j=0;j<4;j++) reinterpret_cast<half2*>(&a)[j]=__hfma2(
        reinterpret_cast<half2*>(&b)[j],reinterpret_cast<half2*>(&g)[j],reinterpret_cast<half2*>(&a)[j]);
    reinterpret_cast<uint4*>(y)[i]=a;
}

template<bool Cab> struct ChannelOp {
    static constexpr char const* name=Cab?"HAT_CAB":"DRFT_ChannelMerge";
    static constexpr int inputs=6, outChannels=128;
    static constexpr size_t bytes=(P+27)*C*sizeof(float)+C*sizeof(half);
    static DataType dtype(int idx){ return (idx>=2 && idx<inputs) ? DataType::kFLOAT : DataType::kHALF; }
    static bool shape(int j, Dims const& d) {
        if (j<2) return d.nbDims==4 && d.d[0]==1 && d.d[1]==288 && d.d[2]==288 && d.d[3]==128;
        if (j==2 || j==4) return d.nbDims==2 && d.d[0]==(j==2?(Cab?8:16):128) && d.d[1]==(j==2?128:8);
        return d.nbDims==1 && d.d[0]==(j==3?(Cab?8:16):128);
    }
    static int run(void const* const* p,void* out,void* temp,cudaStream_t s) {
        float *buf=static_cast<float*>(temp), *pooled=buf+P*C;
        half* gate=reinterpret_cast<half*>(pooled+27*C);
        auto x=static_cast<half const*>(p[0]), z=static_cast<half const*>(p[1]);
        pool128<<<P,256,0,s>>>(z,buf);
        reduce128<<<27,256,0,s>>>(buf,pooled);
        channel128<Cab><<<1,Cab?256:512,0,s>>>(pooled,static_cast<float const*>(p[2]),static_cast<float const*>(p[3]),
                                 static_cast<float const*>(p[4]),static_cast<float const*>(p[5]),gate);
        merge128<<<N/16,256,0,s>>>(x,z,gate,static_cast<half*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};
using ChannelMerge = ChannelOp<false>;


// W8/W16 overlap attention.  One CTA owns one head of one window. K and V
// are fetched directly, including zero padding; padded keys remain in softmax.
namespace oc {
using u32 = unsigned;
struct Frag { float x,y,z,w; };
__device__ __forceinline__ uint4 load4(const half* src) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"((u32)__cvta_generic_to_shared(src)));
    return a;
}
__device__ __forceinline__ uint4 trans4(const half* src) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"((u32)__cvta_generic_to_shared(src)));
    return a;
}
__device__ __forceinline__ void mma(uint4 a,u32 b0,u32 b1,Frag& v){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},"
                 "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ float2 f2(u32 i){return __half22float2(*reinterpret_cast<half2*>(&i));}
__device__ __forceinline__ u32 h2(float a,float b){
    half2 h=__floats2half2_rn(a,b);
    return *reinterpret_cast<u32*>(&h);
}
__device__ __forceinline__ float max4(float x){
    x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
}
__device__ __forceinline__ float sum4(float x){
    x+=__shfl_xor_sync(0xffffffff,x,2);
    return x+__shfl_xor_sync(0xffffffff,x,1);
}

__device__ __forceinline__ void fetch(half* dst,half const* src,int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src), "r"(n));
}

__global__ __launch_bounds__(128,2)
void overlap(half const* __restrict__ input, uint2 const* __restrict__ bias,half* __restrict__ dst){
    constexpr int S=40;
    __shared__ __align__(16) half mem[(64+256*2)*S];
    half* q=mem; half* k=q+64*S; half* v=k+256*S;
    int const tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    int const head=blockIdx.x&3, win=blockIdx.x>>2;
    int const y0=(win/36)*8,x0=(win%36)*8;
    int const j=(tid&3)*8;
    #pragma unroll
    for(int i=0;i<2;++i){
        int r=i*32+(tid>>2);
        int idx=((y0+r/8)*288+x0+r%8)*384+head*32+j;
        fetch(q+r*S+j,input+idx,16);
    }
    #pragma unroll
    for(int i=0;i<8;++i){
        int r=i*32+(tid>>2);
        int y=y0-4+r/16,x=x0-4+r%16;
        bool ok=(unsigned)y<288u && (unsigned)x<288u;
        int idx=ok?(y*288+x)*384+128+head*32+j:0;
        fetch(k+r*S+j,input+idx,ok?16:0);
        fetch(v+r*S+j,input+idx+128,ok?16:0);
        if(i==3) asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    const int off=(lane&15)*S+(lane>>4)*8;
    const uint4 q0=load4(q+warp*16*S+off),q1=load4(q+warp*16*S+off+16);
    const uint2* b=bias+(head*4+warp)*32*32+lane;
    Frag acc[4]={};
    float m0=-1.e30f,m1=-1.e30f,s0=0,s1=0;
    constexpr float scale=0.1767766952966369f;
    #pragma unroll 1
    for(int step=0;step<256;step+=64){
        Frag scores[8]={};
        #pragma unroll
        for(int t=0;t<4;++t){
            auto keys=k+(step+16*t)*S+off;
            uint4 a=load4(keys),d=load4(keys+16);
            mma(q0,a.x,a.z,scores[2*t]); mma(q0,a.y,a.w,scores[2*t+1]);
            mma(q1,d.x,d.z,scores[2*t]); mma(q1,d.y,d.w,scores[2*t+1]);
        }
        float a0=m0,a1=m1;
        #pragma unroll
        for(int u=0;u<8;++u){
            uint2 val=b[(step/8+u)*32];
            float2 t=f2(val.x),d=f2(val.y);
            auto& z=scores[u];
            z.x=fmaf(z.x,scale,t.x);z.y=fmaf(z.y,scale,t.y);
            z.z=fmaf(z.z,scale,d.x);z.w=fmaf(z.w,scale,d.y);
            a0=fmaxf(a0,fmaxf(z.x,z.y)); a1=fmaxf(a1,fmaxf(z.z,z.w));
        }
        a0=max4(a0);a1=max4(a1);
        float r0=__expf(m0-a0),r1=__expf(m1-a1);
        m0=a0;m1=a1;
        s0*=r0; s1*=r1;
        #pragma unroll
        for(auto& z:acc){
            z.x*=r0;z.y*=r0;z.z*=r1;z.w*=r1;
        }
        #pragma unroll
        for(int u=0;u<8;u+=2){
            auto& a=scores[u];auto& d=scores[u+1];
            a.x=__expf(a.x-m0);a.y=__expf(a.y-m0);a.z=__expf(a.z-m1);a.w=__expf(a.w-m1);
            d.x=__expf(d.x-m0);d.y=__expf(d.y-m0);d.z=__expf(d.z-m1);d.w=__expf(d.w-m1);
            s0+=(a.x+a.y)+(d.x+d.y);s1+=(a.z+a.w)+(d.z+d.w);
            uint4 pr=make_uint4(h2(a.x,a.y),h2(a.z,a.w),h2(d.x,d.y),h2(d.z,d.w));
            #pragma unroll
            for(int j=0;j<2;j++){
                auto w=trans4(v+(step+8*u)*S+off+16*j);
                mma(pr,w.x,w.y,acc[2*j]);
                mma(pr,w.z,w.w,acc[2*j+1]);
            }
        }
    }
    float s=1.f/sum4(s0), t=1.f/sum4(s1);
    int row=(y0+warp*2)*288+x0+lane/4;
    #pragma unroll
    for(int i=0;i<4;++i){
        auto p=reinterpret_cast<u32*>(dst+row*128+head*32+i*8)+(lane%4);
        p[0]=h2(acc[i].x*s,acc[i].y*s);
        p[288*128/2]=h2(acc[i].z*t,acc[i].w*t);
    }
}
}
struct Overlap {
    static constexpr char const* name="DRFT_Overlap";
    static constexpr int inputs=2, outChannels=128;
    static constexpr size_t bytes=0;
    static DataType dtype(int){return DataType::kHALF;}
    static bool shape(int j,Dims const& d){
        return d.nbDims==4 && (j==0 ?
            (d.d[0]==1 && d.d[1]==288 && d.d[2]==288 && d.d[3]==384) :
            (d.d[0]==4 && d.d[1]==4 && d.d[2]==32 && d.d[3]==128));
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
        oc::overlap<<<36*36*4,128,0,s>>>(static_cast<half const*>(p[0]),
                     static_cast<uint2 const*>(p[1]),static_cast<half*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};


// Dense aggregation: read every tap exactly once; group sum and RMS stay
// in the CTA. Prepermute the output rows for contiguous 8-half stores.
namespace dense {
template<int D> struct Taps { half const* x[D]; };
constexpr int S=32;
struct __align__(16) Stage { half a[128][S],b[128][S]; };

enum ModeKind { Normalize, Gated, Add, Raw, Joint };
template <int D, ModeKind Mode=Normalize>
__global__ __launch_bounds__(256,2)
void projection(const __grid_constant__ Taps<D> taps, half const* residual,half const* weight,half const* bias,half* output){
    __shared__ Stage sm[3];
    int t=threadIdx.x, lane=t%32,warp=t/32;
    int start=blockIdx.x*128;
    auto stage=[&](int k){
        auto& s=sm[k%3];
        int stride=Mode==Add?D*128:128;
        auto x=Mode==Add ? taps.x[0]+start*stride+k*32 : taps.x[k>>2]+start*128+(k&3)*32;
        if constexpr(Mode==Joint){
            if(k>=4*(D-2)){
                stride=256;
                x=taps.x[D-2]+start*stride+(k-4*(D-2))*32;
            }
        }
        auto w=weight+(k+(Mode==Gated?4*blockIdx.y:0))*128*32;
        #pragma unroll
        for(int j=0;j<2;++j){
            int r=t/4+j*64,c=t%4;
            int off=(c^((r>>1)&3))*8;
            oc::fetch(&s.a[r][off],x+stride*r+8*c,16);
            oc::fetch(&s.b[r][off],w+32*r+8*c,16);
        }
        asm volatile("cp.async.commit_group;");
    };
    stage(0);
    stage(1);
    oc::Frag acc[16]={};
    #pragma unroll 1
    for(int k=0;k<D*4;++k){
        if(k+2<D*4) stage(k+2);
        if(k+2<D*4) asm volatile("cp.async.wait_group 2;");
        else if(k+1<D*4) asm volatile("cp.async.wait_group 1;");
        else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        auto& s=sm[k%3];
        #pragma unroll
        for(int h=0;h<2;h++){
            int cc=((h*2+lane/16)^((lane>>1)&3))*8, r=lane%16;
            auto a=oc::load4(&s.a[warp*16+r][cc]);
            #pragma unroll
            for(int n=0;n<8;++n){
                uint4 b=oc::load4(&s.b[16*n+r][cc]);
                oc::mma(a,b.x,b.z,acc[n*2]);
                oc::mma(a,b.y,b.w,acc[n*2+1]);
            }
        }
        __syncthreads();
    }
    int row=start+warp*16+lane/4, c=lane%4;
    if constexpr (Mode == Gated) {
        // 128x128 WMMA output tile, grouped [gate0:64, value0:64].
        // Emit just 64 channels. No 512-channel gate/value tensor in DRAM.
        int base=blockIdx.y*16;
        #pragma unroll
        for(int j=0;j<2;++j) {
            int col=j*4+c;
            uint4 bg=reinterpret_cast<uint4 const*>(bias)[base+col];
            uint4 bv=reinterpret_cast<uint4 const*>(bias)[base+col+8];
            uint4 y0, y1;
            #pragma unroll
            for(int k=0;k<4;++k) {
                auto const& g=acc[j*4+k];
                auto const& v=acc[j*4+8+k];
                auto a=oc::f2(reinterpret_cast<unsigned*>(&bg)[k]);
                auto b=oc::f2(reinterpret_cast<unsigned*>(&bv)[k]);
                auto sw=[](float x,float z){return x*z/(1.f+__expf(-x));};
                reinterpret_cast<unsigned*>(&y0)[k]=oc::h2(sw(g.x+a.x,v.x+b.x),sw(g.y+a.y,v.y+b.y));
                reinterpret_cast<unsigned*>(&y1)[k]=oc::h2(sw(g.z+a.x,v.z+b.x),sw(g.w+a.y,v.w+b.y));
            }
            int dest=row*32+blockIdx.y*8+col;
            reinterpret_cast<uint4*>(output)[dest]=y0;
            reinterpret_cast<uint4*>(output)[dest+8*32]=y1;
        }
        return;
    }
    float a0=0,a1=0;
    #pragma unroll
    for(int j=0;j<4;++j){
        int off=j*4+c;
        uint4 b=reinterpret_cast<uint4 const*>(bias)[off];
        uint4 s0=reinterpret_cast<uint4 const*>(residual)[row*16+off];
        uint4 s1=reinterpret_cast<uint4 const*>(residual)[(row+8)*16+off];
        #pragma unroll
        for(int k=0;k<4;++k){
            auto& z=acc[j*4+k];
            float2 f=oc::f2(reinterpret_cast<unsigned*>(&b)[k]);
            float2 p=oc::f2(reinterpret_cast<unsigned*>(&s0)[k]),r=oc::f2(reinterpret_cast<unsigned*>(&s1)[k]);
            z.x+=(f.x+p.x); z.y+=(f.y+p.y); z.z+=(f.x+r.x); z.w+=(f.y+r.y);
            a0=fmaf(z.x,z.x,a0)+z.y*z.y;
            a1=fmaf(z.z,z.z,a1)+z.w*z.w;
        }
    }
    if constexpr (Mode == Normalize) {
        a0=rsqrtf(fmaf(oc::sum4(a0),1.f/128.f,1.f));
        a1=rsqrtf(fmaf(oc::sum4(a1),1.f/128.f,1.f));
    } else {
        a0=a1=1.f;
    }
    #pragma unroll
    for(int j=0;j<4;++j) {
        uint4 s0,s1;
        #pragma unroll
        for(int k=0;k<4;++k) {
            auto z=acc[j*4+k];
            reinterpret_cast<unsigned*>(&s0)[k]=oc::h2(z.x*a0,z.y*a0);
            reinterpret_cast<unsigned*>(&s1)[k]=oc::h2(z.z*a1,z.w*a1);
        }
        int col=j*4+c;
        reinterpret_cast<uint4*>(output)[row*16+col]=s0;
        reinterpret_cast<uint4*>(output)[(row+8)*16+col]=s1;
    }
}
}
template<int D> struct Fusion {
    static constexpr char const* name=D==6?"Six_Dense6":"Six_Dense7";
    static constexpr int inputs=D+3, outChannels=128;
    static constexpr size_t bytes=0;
    static DataType dtype(int){return DataType::kHALF;}
    static bool shape(int j, Dims const& d){
        if(j<D+1)return d.nbDims==4 && d.d[0]==1 && d.d[1]==288 && d.d[2]==288 && d.d[3]==128;
        if(j==D+1)return d.nbDims==3 && d.d[0]==4*D && d.d[1]==128 && d.d[2]==32;
        return d.nbDims==1 && d.d[0]==128;
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
        dense::Taps<D> taps;
        for(int i=0;i<D;++i) taps.x[i]=static_cast<half const*>(p[i]);
        dense::projection<D,dense::Raw><<<N/128,256,0,s>>>(taps,static_cast<half const*>(p[D]),
            static_cast<half const*>(p[D+1]),static_cast<half const*>(p[D+2]),static_cast<half*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};

template<int D,bool Gate=false> struct Projection {
    static constexpr char const* name=Gate?"DRFT_SwiGLU":(D==1?"Light_Add128":"Light_Add256");
    static constexpr int inputs=Gate?3:4, outChannels=Gate?256:128;
    static constexpr size_t bytes=0;
    static DataType dtype(int){return DataType::kHALF;}
    static bool shape(int j,Dims const& d){
        if(j==0) return d.nbDims==4 && d.d[0]==1 && d.d[1]==288 && d.d[2]==288 && d.d[3]==128*D;
        if(j==1) return d.nbDims==3 && d.d[0]==(Gate?16:4*D) && d.d[1]==128 && d.d[2]==32;
        if(j==2) return d.nbDims==1 && d.d[0]==(Gate?512:128);
        return ChannelMerge::shape(0,d);
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
        auto h=[=](int j){return static_cast<half const*>(p[j]);};
        dense::Taps<D> taps{{h(0)}};
        dense::projection<D,Gate?dense::Gated:dense::Add><<<dim3(N/128,Gate?4:1),256,0,s>>>(
            taps,Gate?nullptr:h(3),h(1),h(2),static_cast<half*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};

#include "edge.cuh"

__global__ __launch_bounds__(256,4)
void merge_rms128(half const* __restrict__ x,half const* __restrict__ z,half const* __restrict__ gate,half* __restrict__ y,half* __restrict__ normalized) {
    int i=blockIdx.x*256+threadIdx.x;
    uint4 a=reinterpret_cast<uint4 const*>(x)[i], b=reinterpret_cast<uint4 const*>(z)[i];
    uint4 g=reinterpret_cast<uint4 const*>(gate)[i&15];
    #pragma unroll
    for(int j=0;j<4;j++) reinterpret_cast<half2*>(&a)[j]=__hfma2(
        reinterpret_cast<half2*>(&b)[j],reinterpret_cast<half2*>(&g)[j],reinterpret_cast<half2*>(&a)[j]);
    reinterpret_cast<uint4*>(y)[i]=a;
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<4;++j) {
        float2 v=__half22float2(reinterpret_cast<half2*>(&a)[j]);
        sum=fmaf(v.x,v.x,sum);
        sum=fmaf(v.y,v.y,sum);
    }
    #pragma unroll
    for(int j=8;j;j>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,j,16);
    float r=rsqrtf(1.f+sum*(1.f/128));
    #pragma unroll
    for(int j=0;j<4;++j) {
        float2 v=__half22float2(reinterpret_cast<half2*>(&a)[j]);
        reinterpret_cast<half2*>(&a)[j]=__floats2half2_rn(v.x*r,v.y*r);
    }
    reinterpret_cast<uint4*>(normalized)[i]=a;
}

template<bool Pool,bool Carry=false> struct EdgeEpilogue {
    static constexpr char const* name=Carry?"DRFT_EdgeCarry":Pool?"DRFT_EdgePool":"DRFT_EdgeGelu";
    static constexpr int inputs=Pool?8:3, outChannels=128;
    static constexpr size_t bytes=Pool?(N*C*sizeof(half)+ChannelMerge::bytes):0;
    static DataType dtype(int j){return Pool && j>=4 && j<inputs ? DataType::kFLOAT:DataType::kHALF;}
    static bool shape(int j,Dims const& d) {
        if (j<=(int)Pool) return ChannelMerge::shape(0,d);
        if (j==1+(int)Pool) return d.nbDims==3 && d.d[0]==36 && d.d[1]==128 && d.d[2]==32;
        if (j==2+(int)Pool) return d.nbDims==1 && d.d[0]==128;
        return ChannelMerge::shape(j-2,d);
    }
    static int run(void const* const* p,void* out,void* temp,cudaStream_t s,void* next=nullptr) {
        half* z=static_cast<half*>(Pool?temp:out);
        float* buf=Pool?reinterpret_cast<float*>(z+N*C):nullptr;
        edge::truck<8,3,true,Pool><<<dim3(18,36),256,sizeof(edge::Tile128<8,3>),s>>>(
            static_cast<half const*>(p[Pool]),buf,static_cast<half const*>(p[1+Pool]),
            static_cast<half const*>(p[2+Pool]),z);
        if constexpr(Pool){
            float* pooled=buf+P*C;
            half* gate=reinterpret_cast<half*>(pooled+27*C);
            reduce128<<<27,256,0,s>>>(buf,pooled);
            channel128<<<1,512,0,s>>>(pooled,static_cast<float const*>(p[4]),static_cast<float const*>(p[5]),
                                     static_cast<float const*>(p[6]),static_cast<float const*>(p[7]),gate);
            if constexpr(Carry)
                merge_rms128<<<N/16,256,0,s>>>(static_cast<half const*>(p[0]),z,gate,static_cast<half*>(out),static_cast<half*>(next));
            else
                merge128<<<N/16,256,0,s>>>(static_cast<half const*>(p[0]),z,gate,static_cast<half*>(out));
        }
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};

template<class Op> inline int initialize(){return 0;}
struct PaOrigins;

template <class Op>
class Plugin final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    static constexpr int outputs=(std::is_same_v<Op,EdgeEpilogue<true,true>> || std::is_same_v<Op,PaOrigins>)?2:1;
    PluginFieldCollection fields{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new(std::nothrow) Plugin; }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override {return Op::name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    int32_t getNbOutputs() const noexcept override {return outputs;}
    int32_t getOutputDataTypes(DataType* o,int no,DataType const* in,int ni) const noexcept override {
        if(!o||!in||no!=outputs||ni!=Op::inputs) return 1;
        for(int j=0;j<outputs;++j) o[j]=Op::dtype(ni);
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int ni,DimsExprs const*,int ns,
                            DimsExprs* out,int no,IExprBuilder& builder) noexcept override {
        if(!in||!out||ni!=Op::inputs||no!=outputs||ns||in[0].nbDims!=4) return 1;
        out[0]=in[0];
        out[0].d[3]=builder.constant(Op::outChannels);
        if constexpr(outputs==2) out[1]=out[0];
        return 0;
    }
    bool supportsFormatCombination(int p,DynamicPluginTensorDesc const* io,int ni,int no) noexcept override {
        if(!io||ni!=Op::inputs||no!=outputs||p<0||p>=ni+outputs) return false;
        return io[p].desc.type==Op::dtype(p) && io[p].desc.format==TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int ni,
                            DynamicPluginTensorDesc const*,int no) noexcept override {
        if(!in||ni!=Op::inputs||no!=outputs) return 1;
        for(int i=0;i<ni;++i) if(!Op::shape(i,in[i].desc.dims)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int,DynamicPluginTensorDesc const*,int) const noexcept override {
        return Op::bytes;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int ni,PluginTensorDesc const*,int no) noexcept override {
        if(!in||ni!=Op::inputs||no!=outputs) return 1;
        for(int i=0;i<ni;++i) if(!Op::shape(i,in[i].dims)) return 1;
        return initialize<Op>();
    }
    int32_t enqueue(PluginTensorDesc const*,PluginTensorDesc const*,void const* const* p,
                    void* const* y,void* w,cudaStream_t s) noexcept override {
        if constexpr(outputs==2) return Op::run(p,y[0],w,s,y[1]);
        else return Op::run(p,y[0],w,s);
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fields;}
};
template <class Op> class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fields{0,nullptr};
public:
    char const* getPluginName() const noexcept override {return Op::name;}
    char const* getPluginVersion() const noexcept override {return "1";}
    char const* getPluginNamespace() const noexcept override {return "";}
    PluginFieldCollection const* getFieldNames() noexcept override {return &fields;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const*,TensorRTPhase) noexcept override {
        return new(std::nothrow) Plugin<Op>;
    }
};
} // namespace SIX_CHANNEL_NAMESPACE

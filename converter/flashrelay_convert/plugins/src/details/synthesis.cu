#define FR_IET_PAIR_V 0
// Native 2x FlashRelay Spindle (research, 576x576 only). Explicit static NCHW RGB and NHWC features.
#include "fr_plugin_common.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <new>

// Generated from flashrelay_arch.transport_frame(); omit center row because
// the differences are taken before projection.
__device__ __constant__ float fl30_basis[16][16] = {
    {-4.0824830532e-1f, -4.0824830532e-1f, 3.3333334327e-1f, -1.0892545917e-16f, 5.0000000000e-1f, -2.8867512941e-1f, -2.8867512941e-1f, 1.6666667163e-1f, 3.8729834557e-1f, 3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {-4.0824830532e-1f, 5.7053518819e-17f, -1.6666667163e-1f, 5.0000000000e-1f, 1.4227503889e-16f, -6.4560152438e-16f, 5.7735025883e-1f, -3.3333334327e-1f, 3.8729834557e-1f, -3.4694469520e-16f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {-4.0824830532e-1f, 4.0824830532e-1f, 3.3333334327e-1f, -1.6087170019e-16f, -5.0000000000e-1f, 2.8867512941e-1f, -2.8867512941e-1f, 1.6666667163e-1f, 3.8729834557e-1f, -3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {1.6363295149e-17f, -4.0824830532e-1f, -1.6666667163e-1f, -5.0000000000e-1f, 1.5333337165e-16f, 5.7735025883e-1f, 2.5442611863e-16f, -3.3333334327e-1f, 6.6686390424e-16f, 3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {2.9680217113e-16f, 4.0824830532e-1f, -1.6666667163e-1f, -5.0000000000e-1f, 4.0114080131e-16f, -5.7735025883e-1f, 3.2381503782e-17f, -3.3333334327e-1f, -9.7265121558e-16f, -3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {4.0824830532e-1f, -4.0824830532e-1f, 3.3333334327e-1f, 1.5967386656e-17f, -5.0000000000e-1f, -2.8867512941e-1f, 2.8867512941e-1f, 1.6666667163e-1f, -3.8729834557e-1f, 3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {4.0824830532e-1f, 2.2152121797e-16f, -1.6666667163e-1f, 5.0000000000e-1f, 4.1219913407e-16f, -2.3785550721e-16f, -5.7735025883e-1f, -3.3333334327e-1f, -3.8729834557e-1f, 1.1102230246e-16f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {4.0824830532e-1f, 4.0824830532e-1f, 3.3333334327e-1f, -4.1010407748e-16f, 5.0000000000e-1f, 2.8867512941e-1f, 2.8867512941e-1f, 1.6666667163e-1f, -3.8729834557e-1f, -3.8729834557e-1f, -1.2306912988e-1f, -2.8878694400e-2f, -1.2248987705e-1f, -2.8299435973e-2f, -7.5105026364e-2f, -1.2191061676e-1f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, -1.2909944355e-1f, -1.2909944355e-1f, -3.4367462993e-1f, -8.7827965617e-2f, 6.3091270626e-2f, 3.1893795729e-1f, 3.9439755678e-1f, 4.6985718608e-1f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, -1.2909944355e-1f, -1.1102230246e-16f, 3.6379164457e-1f, -4.5354068279e-1f, 2.7398520708e-1f, -5.4334712029e-1f, -1.7958417535e-1f, 1.8417876959e-1f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, -1.2909944355e-1f, 1.2909944355e-1f, 5.5109685659e-1f, 2.0962178707e-1f, -2.5627815723e-1f, 4.0224674344e-1f, 1.6929677129e-1f, -6.3653215766e-2f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, -1.1257138014e-16f, -1.2909944355e-1f, 2.0629008114e-1f, 7.8606343269e-1f, 1.4056375623e-1f, -2.7966290712e-1f, -1.0241272300e-1f, 7.4837446213e-2f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, -1.0765134956e-16f, 1.2909944355e-1f, -2.4109567702e-1f, 1.3733853400e-1f, 8.0024850368e-1f, 1.7868269980e-1f, 1.0137673467e-2f, -1.5840736032e-1f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 1.2909944355e-1f, -1.2909944355e-1f, 4.1409751773e-1f, -2.8621983528e-1f, 1.9709041715e-1f, 4.9677306414e-1f, -2.6157182455e-1f, -1.9916689023e-2f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 1.2909944355e-1f, -5.5511151231e-17f, 1.9040463865e-1f, -1.1058228463e-1f, 2.6932772249e-2f, -2.7405413985e-1f, 7.9470336437e-1f, -1.3653908670e-1f},
    {0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 0.0000000000e+0f, 1.2909944355e-1f, 1.2909944355e-1f, -3.3288244158e-2f, 6.5055280924e-2f, -1.4322486520e-1f, -4.4881343842e-2f, -1.4902141690e-1f, 7.4683851004e-1f},
};
__device__ __constant__ int fl30_offsets[16][2] = {
    {-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
    {0, 1},   {1, -1}, {1, 0},  {1, 1},
    {-3, -3}, {-3, 0}, {-3, 3}, {0, -3},
    {0, 3},   {3, -3}, {3, 0},  {3, 3},
};

namespace fl30 {
constexpr int N=576, T=N*N, E=N+2;
using h=__half;
__device__ __forceinline__ int bound(int x,int n) {
    return min(max(x,0),n-1);
}
__device__ __forceinline__ float3 axes(float r,float g,float b){
    return make_float3(.299f*r+.587f*g+.114f*b,r-g,b-g);
}
__device__ __forceinline__ float3 rgbfloat(const float* x,int y,int i){
    int t=bound(y,N)*N+bound(i,N);
    return axes(x[t],x[t+T],x[t+T*2]);
}

__device__ __forceinline__ int source(int p){
    return bound(p/E-1,N)*N+bound(p%E-1,N);
}

// Each block of eight lanes assembles the complete feature for a single
// (replicate-padded) output pixel. Only the primary tail steers colour.
__global__ void weave(const float* __restrict__ rgb,const h* __restrict__ raw,
                      const h* __restrict__ full,const float* __restrict__ bias,
                      h* __restrict__ y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=E*E*8) return;
    int p=i>>3,v=i&7, offset=source(p);
    int row=offset/N,col=offset%N;
    int4 value;
    h* dst=reinterpret_cast<h*>(&value);
    if(v<4){
        int4 packed=reinterpret_cast<const int4*>(raw)[offset*4+v];
        const h* src=reinterpret_cast<const h*>(&packed);
        #pragma unroll
        for(int k=0;k<8;++k){
            float x=__half2float(src[k])+bias[8*v+k];
            dst[k]=__float2half_rn(x*(.625f+.375f*erff(.7071067811865475f*x)));
        }
    }else if(v<6){
        value=reinterpret_cast<const int4*>(full)[offset*2+v-4];
    }else{
        float a[8]={};
        float3 c=rgbfloat(rgb,row,col);
        #pragma unroll
        for(int j=0;j<8;++j){
            float3 z=rgbfloat(rgb,row+fl30_offsets[j][0],col+fl30_offsets[j][1]);
            #pragma unroll
            for(int k=0;k<8;++k){
                float d=(v==6)? z.x-c.x : (k<4 ? z.y-c.y : z.z-c.z);
                a[k]+=d*(v==6 ? fl30_basis[j][k] : fl30_basis[j][(k&3)==3 ? 7 : (k&3)]);
            }
        }
        if (v==6) {
            #pragma unroll
            for(int k=0;k<8;++k) dst[k]=__float2half_rn(fabsf(a[k]));
        } else {
            // The 7 distinct entries in the last two rows of the local
            // Gram matrix, plus a slope norm in the duplicate slot.
            constexpr float eps = 2.0f / 255.0f;
            const float inv = rsqrtf(a[2]*a[2]+a[6]*a[6]+a[3]*a[3]+a[7]*a[7]+eps*eps);
            #pragma unroll
            for (int k=0;k<4;++k){
                dst[k]=__float2half_rn((a[k]*a[2]+a[k+4]*a[6])*inv);
                if (k!=2) dst[k+4]=__float2half_rn((a[k]*a[3]+a[k+4]*a[7])*inv);
            }
            const float q = (a[0]*a[0]+a[4]*a[4]) + (a[1]*a[1]+a[5]*a[5]);
            dst[6]=__float2half_rn((0.5f*q)/(sqrtf(q+eps*eps)+eps));
        }
    }
    reinterpret_cast<int4*>(y)[i]=value;
}
constexpr int TW=16,TH=8,NT=TW*TH;
constexpr int H=TH+6,W=TW+6;
struct __align__(16) Tile { float x[3][H][W]; h q[NT][72]; };
__device__ __forceinline__ float3 read(const Tile& s,int y,int x){
    return axes(s.x[0][y][x],s.x[1][y][x],s.x[2][y][x]);
}
__device__ __forceinline__ float hsum(const float* x,int flip){
    constexpr float a=-9.f,b=67.f,c=225.f,d=-27.f;
    return (!flip?(a*x[0]+b*x[1]+c*x[2]+d*x[3]):
                  (d*x[1]+c*x[2]+b*x[3]+a*x[4]))*(1.f/256.f);
}
__device__ __forceinline__ float sigmoid(float x){
    return 1.f/(1.f+__expf(-x));
}
__device__ __forceinline__ float ramp(float dy,float dx,int p){
    return -.019136638615493578f*((p>=2?dy:-dy)+(p&1?dx:-dx));
}
__global__ __launch_bounds__(NT, 2) void render(const float* __restrict__ rgb,
                        const h* __restrict__ luma, const int4* __restrict__ x,float* __restrict__ out){
    __shared__ Tile tile;
    const int tid=threadIdx.x;
    const int by=blockIdx.y*TH,bx=blockIdx.x*TW;
    const int y=tid/TW+3,u=tid%TW+3;
    for(int i=tid;i<H*W;i+=NT){
        int row=i/W,col=i%W;
        int pos=bound(by+row-3,N)*N+bound(bx+col-3,N);
        #pragma unroll
        for(int d=0;d<3;++d) tile.x[d][row][col]=rgb[pos+T*d];
    }
    #pragma unroll
    for(int i=tid;i<NT*9;i+=NT){
        int p=i/9,k=i%9;
        reinterpret_cast<int4*>(tile.q[p])[k]=x[((by+p/TW)*N+bx+p%TW)*9+k];
    }
    __syncthreads();

    const h* q=tile.q[tid];
    float Y[16]={},R[16]={},B[16]={};
    const float3 c=read(tile,y,u);
    #pragma unroll
    for(int j=0;j<16;++j){
        float3 a=read(tile,y+fl30_offsets[j][0],u+fl30_offsets[j][1]);
        #pragma unroll
        for(int k=0;k<16;++k){
            float b=fl30_basis[j][k];
            Y[k]+=(a.x-c.x)*b;
            R[k]+=(a.y-c.y)*b;
            B[k]+=(a.z-c.z)*b;
        }
    }
    float sy=__half2float(q[0]),sx=__half2float(q[1]);
    float scale=rsqrtf(1+24.f*(sy*sy+sx*sx));
    float dr=(sy*R[0]+sx*R[1])*scale;
    float db=(sy*B[0]+sx*B[1])*scale;
    float ac=sigmoid(__half2float(q[2]));
    float tint=c.y*c.y+c.z*c.z, xx=0.f, xy=0.f, yy=0.f;
    #pragma unroll
    for(int i=8;i<16;++i) {
        xx+=R[i]*R[i];
        xy+=R[i]*B[i];
        yy+=B[i]*B[i];
    }
    constexpr float eps=1.e-12f;
    float tau=12.f*ac*ac;
    xx*=tau;
    xy*=tau;
    yy*=tau;
    float e=xx+yy, residual=0.f;
    // adj(A) W: sum of squares, no cancellation of two large products.
    #pragma unroll
    for(int i=8;i<16;++i) {
        float a=yy*R[i]-xy*B[i], b=xx*B[i]-xy*R[i];
        residual+=a*a+b*b;
    }
    float det=tau*residual/(e+eps);
    float confidence=det/(det+(16.f*e+eps)/65025.f);
    float boost=confidence/(1.01f*e+.25f*tint+eps);
    float radial=e*rsqrtf((e+eps)*(tint+e+eps));
    float regul=1.f/(e+.32f*tint+eps);
    float pr=(xx*c.y+xy*c.z)*regul;
    float ps=(xy*c.y+yy*c.z)*regul;
    float tangent=2.f*radial*(c.y*ps-c.z*pr)/(tint+eps);
    // Raw (pre-aperture) energy conditions all four phase commands.
    float ey=0,ec=0;
    #pragma unroll
    for(int k=2;k<16;++k) ey+=Y[k]*Y[k];
    #pragma unroll
    for(int k=2;k<16;++k) ec+=R[k]*R[k]+B[k]*B[k];
    float strength=ey/(ey+(1.f/65025.f));
    int pixel=(by+y-3)*N+bx+u-3;
    half2 dy01=reinterpret_cast<const half2*>(luma)[pixel*4];
    half2 dy23=reinterpret_cast<const half2*>(luma)[pixel*4+1];
    float2 y01=__half22float2(dy01),y23=__half22float2(dy23);
    float direct[4]={y01.x,y01.y,y23.x,y23.y};
    float base_c=sqrtf(1.f+16.f*ec*ec);
    float delta[3][4];
    #pragma unroll
    for(int p=0;p<4;++p){
        float mm=0,rr=0,bb=0,wr=0,wb=0;
        #pragma unroll
        for(int k=0;k<14;++k){
            float b=__half2float(q[8+14*p+k]);
            mm+=b*b;
            if(k<6){
                rr+=b*R[2+k];
                bb+=b*B[2+k];
            } else {
                wr+=b*R[2+k];
                wb+=b*B[2+k];
            }
        }
        float v=rsqrtf(base_c+mm*(1.f/12.f));
        float t=ramp(Y[0],Y[1],p);
        float dy=strength*(direct[p]-t)+t;
        rr+=ac*(wr+boost*(yy*wr-xy*wb));
        bb+=ac*(wb+boost*(xx*wb-xy*wr));
        rr=rr*v+ramp(R[0],R[1],p)+dr;
        bb=bb*v+ramp(B[0],B[1],p)+db;
        float a=__half2float(q[64+2*p]), k=__half2float(q[65+2*p]);
        float radius=rsqrtf(1.f+a*a+k*k);
        a=(radius*a)*radial;
        k=(radius*k)*tangent;
        rr+=a*c.y-k*c.z;
        bb+=a*c.z+k*c.y;
        float g=dy-.299f*rr-.114f*bb;
        delta[0][p]=g+rr;
        delta[1][p]=g;
        delta[2][p]=g+bb;
    }
    #pragma unroll
    for(int d=0;d<3;++d){
        float a[5],b[5];
        #pragma unroll
        for(int j=0;j<5;++j){
            const float *row=&tile.x[d][y+j-2][u-2];
            a[j]=hsum(row,0);
            b[j]=hsum(row,1);
        }
        #pragma unroll
        for(int j=0;j<2;++j){
            int idx=d*4*T+((by+y-3)*2+j)*2*N+(bx+u-3)*2;
            *reinterpret_cast<float2*>(out+idx)=make_float2(hsum(a,j)+delta[d][2*j],
                                                             hsum(b,j)+delta[d][2*j+1]);
        }
    }
}

namespace spmx {
using h=__half;
__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned& d0, unsigned& d1,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned c0, unsigned c1) {

    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, void const* ptr) {
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sm));
}
__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<uint4 const*>(gmem_ptr);
#endif
}
__device__ __forceinline__ void cp_async_16_ca(void* smem_ptr, void const* gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(gmem_ptr));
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

// FP16 projection and phase-indexed chart injection. D[k,n] is staged as [8,128,16].
// DY and E*F are separately rounded to half before their final add.
struct __align__(16) ChartTile {
    union {
        struct { h a[3][128][16], w[3][128][16]; } in;
        h tiles[128][128];
    };
    h f[16][32][16];
};
static_assert(sizeof(ChartTile)==49152);
__global__ __launch_bounds__(256,2) void chart_gemm(
    const h* __restrict__ x,const h* __restrict__ full,const h* __restrict__ w,
    const h* __restrict__ e,h* __restrict__ out){
    extern __shared__ char pool[];
    auto& sm=*reinterpret_cast<ChartTile*>(pool);
    int t=threadIdx.x,lane=t&31,wm=(t>>5)/2,wn=(t>>5)%2;
    int x0=blockIdx.x*16,y0=blockIdx.y*8;
    auto load=[&](int k){
        int r=t>>1,c=t&1,s=(c^((r>>2)&1))*8,p=(y0+r/16)*288+x0+r%16;
        cp_async_16_cg(&sm.in.a[k%3][r][s],x+p*128+k*16+c*8);
        cp_async_16_cg(&sm.in.w[k%3][r][s],w+(k*128+r)*16+c*8);
        if(k==2){
            #pragma unroll
            for(int i=0;i<4;i++){
                int u=t+i*256,q=u>>1,b=(u&1)*8;
                cp_async_16_cg(&sm.f[q/32][q%32][b],full+((2*y0+q/32)*576+2*x0+q%32)*16+b);
            }
        }
        cp_async_commit();
    };
    load(0);load(1);load(2);
    unsigned z[2][8][2]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        if(k==0)cp_async_wait<2>();else if(k<7)cp_async_wait<1>();else cp_async_wait<0>();
        __syncthreads();
        if(k>=1&&k<6)load(k+2);
        unsigned a[2][4];
        #pragma unroll
        for(int m=0;m<2;m++){
            int r=(wm*2+m)*16+(lane&15);
            ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.in.a[k%3][r][((lane>>4)^((r>>2)&1))*8]);
        }
    #pragma unroll
    for(int n=0;n<4;n++){ unsigned v[4];
      int r=wn*64+n*16+(lane&7)+(lane>>4)*8;
      ldmatrix_x4(v[0],v[1],v[2],v[3],
                  &sm.in.w[k%3][r][(((lane>>3)&1)^((r>>2)&1))*8]);
      #pragma unroll
      for(int m=0;m<2;m++)
        #pragma unroll
        for(int i=0;i<2;i++){ auto& d=z[m][n*2+i];
          mma_m16n8k16_f16(d[0],d[1],a[m][0],a[m][1],a[m][2],a[m][3],
                           v[2*i],v[2*i+1],d[0],d[1]); }
    }
  }

  auto spill=[&]{
    #pragma unroll
    for(int m=0;m<2;m++)
      #pragma unroll
      for(int n=0;n<4;n++){
        int r=(wm*2+m)*16+(lane&15),c=(wn*8+n*2+(lane>>4))^(r&7);
        unsigned p=(unsigned)__cvta_generic_to_shared(&sm.tiles[r][c*8]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
          ::"r"(p),"r"(z[m][n*2][0]),"r"(z[m][n*2][1]),
            "r"(z[m][n*2+1][0]),"r"(z[m][n*2+1][1]):"memory");
      }};

    __syncthreads(); spill(); __syncthreads();
    int c=t&15,tx=t>>4;
    float E[2][16];
    #pragma unroll
    for(int k=0;k<4;k++){
        uint4 w4=__ldg(reinterpret_cast<const uint4*>(e)+4*c+k);
        #pragma unroll
        for(int m=0;m<8;m++)E[k/2][(k%2)*8+m]=__half2float(reinterpret_cast<h*>(&w4)[m]);
    }
    #pragma unroll 1
    for(int j=0;j<8;j++){
        int r=j*16+tx;
        uint4 q=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]);
        h* v=reinterpret_cast<h*>(&q);
        #pragma unroll
        for(int p=0;p<4;p++){
            const h* F=sm.f[2*j+(p>>1)][2*tx+(p&1)];
            float s0=0,s1=0;
            #pragma unroll
            for(int m=0;m<16;m++){
                float g=__half2float(F[m]);
                s0=fmaf(g,E[0][m],s0);
                s1=fmaf(g,E[1][m],s1);
            }
            v[p]=__float2half_rn(__half2float(v[p])+__half2float(__float2half_rn(s0)));
            v[4+p]=__float2half_rn(__half2float(v[4+p])+__half2float(__float2half_rn(s1)));
        }
        reinterpret_cast<uint4*>(out)[((y0+j)*288+x0+tx)*16+c]=q;
    }
}

struct __align__(16) Staging96 {
    h patch[180][64];
    union {
       h weights[2][2][96][32];
       h tiles[128][96];
    };
    uint4 bias[12];
};
static_assert(sizeof(Staging96)==47808);
template<bool PACK,bool SW>
__global__ __launch_bounds__(256,2) void detail96(
   const h* __restrict__ img, const h* __restrict__ dv,
   const h* __restrict__ full,const h* __restrict__ pbar,
   const h* __restrict__ w, const h* __restrict__ bias,
   h* __restrict__ y,float scale) {
    __shared__ Staging96 sm;
    int t=threadIdx.x, warp=t/32, lane=t%32;
    int x0=blockIdx.x*16, y0=blockIdx.y*8;
    auto weight=[&](int s) {
        #pragma unroll
        for(int i=0;i<3;i++){
            int u=t+i*256, r=(u>>2)%96, c=u&3, f=(u>>2)/96;
            cp_async_16_cg(sm.weights[s&1][f][r]+(c^((r>>1)&3))*8,w+s*6144+u*8);
        }
        cp_async_commit();
    };
    if(t<12)cp_async_16_cg(&sm.bias[t],bias+t*8);

    #pragma unroll
    for(int j=0;j<3;j++){
        int r=t/4+64*j, c=t%4;
        if(r>=180)continue;
        int const ix=x0+r%18-1, iy=y0+r/18-1, p=iy*576+ix;
        bool valid=(unsigned)ix<576 && (unsigned)iy<576;
        int pv=valid?p:0;
        if constexpr(PACK) {
            unsigned smx=static_cast<unsigned>(__cvta_generic_to_shared(&sm.patch[r][8*((c+4)^(r&7))]));
            auto ptr=(c<2?full:pbar)+pv*16+(c&1)*8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smx),"l"(ptr),"r"(valid?16:0));
        }
        else {
            uint4 v=valid ? __ldg(reinterpret_cast<uint4 const*>(img+p*64)+c+4):make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(sm.patch[r]+((c+4)^(r&7))*8)=v;
        }
    }
    weight(0);
    weight(1);
    #pragma unroll
    for(int j=0;j<3;j++){
        int r=t/4+64*j, c=t%4;
        if(r>=180)continue;
        int const ix=x0+r%18-1, iy=y0+r/18-1, p=iy*576+ix;
        uint4 v=make_uint4(0,0,0,0);
        if((unsigned)ix<576 && (unsigned)iy<576){
            if constexpr (PACK){

                    int tile=(iy>>1)*288+(ix>>1), phase=2*(iy&1)+(ix&1);
                    uint4 a=__ldg(reinterpret_cast<uint4 const*>(img+p*32)+c);
                    uint4 b=__ldg(reinterpret_cast<uint4 const*>(dv+tile*128+phase*32)+c);
                    #pragma unroll
                    for(int k=0;k<4;k++){
                        float2 ax=__half22float2(reinterpret_cast<half2*>(&a)[k]);
                        float2 bx=__half22float2(reinterpret_cast<half2*>(&b)[k]);
                        reinterpret_cast<half2*>(&v)[k]=__floats2half2_rn(fmaf(scale,bx.x,ax.x),fmaf(scale,bx.y,ax.y));
                    }

            } else v=__ldg(reinterpret_cast<uint4 const*>(img+p*64)+c);
        }
        *reinterpret_cast<uint4*>(sm.patch[r]+(c^(r&7))*8)=v;
    }
    unsigned z[2][6][2]={};
    int wn=warp&1, wm=warp>>1;
    #pragma unroll 9
    for(int s=0;s<9;s++){
        if(s<8)cp_async_wait<1>();else cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for(int f=0;f<2;f++){
            int wtap=s*2+f;
            int hi=wtap>=9, tap=wtap-9*hi, y=tap/3, x=tap%3;
            #pragma unroll
            for(int k=0;k<2;k++){
                unsigned a[2][4];
                #pragma unroll
                for(int m=0;m<2;m++){
                    int row=(wm*2+m+y)*18+(lane&15)+x;
                    int col=hi*4+k*2+(lane>>4);
                    ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.patch[row][8*(col^(row&7))]);
                }
                #pragma unroll
                for(int n=0;n<3;n++){
                    unsigned b[4];
                    int row=wn*48+n*16+(lane&7)+((lane>>4)*8);
                    int col=(k*2+((lane>>3)&1))^((row>>1)&3);
                    ldmatrix_x4(b[0],b[1],b[2],b[3],&sm.weights[s&1][f][row][8*col]);
                    #pragma unroll
                    for(int m=0;m<2;m++){
                        #pragma unroll
                        for(int i=0;i<2;i++){
                            auto &q=z[m][n*2+i];
                            mma_m16n8k16_f16(q[0],q[1],a[m][0],a[m][1],a[m][2],a[m][3],b[2*i],b[2*i+1],q[0],q[1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if(s<7)weight(s+2);
    }

    #pragma unroll
    for(int n=0;n<6;n++){
        int c=wn*6+n;
        unsigned bias2=reinterpret_cast<unsigned*>(&sm.bias[c])[lane&3];
        #pragma unroll
        for(int m=0;m<2;m++){
            #pragma unroll
            for(int j=0;j<2;j++){
                int r=(wm*2+m)*16+j*8+(lane>>2);
                unsigned v=z[m][n][j];
                asm("add.rn.f16x2 %0,%1,%2;":"=r"(v):"r"(v),"r"(bias2));
                int col=c*8+2*(lane&3);
                if constexpr (SW) *reinterpret_cast<unsigned*>(&sm.tiles[r][col])=v;
                else *reinterpret_cast<unsigned*>(y+((y0+(r>>4))*576+x0+(r&15))*96+col)=v;
            }
        }
    }
    if constexpr (SW) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<6;j++){
            int t0=t+256*j,r=t0/12,c=t0%12;
            reinterpret_cast<uint4*>(y+((y0+(r>>4))*576+x0+(r&15))*96)[c]=reinterpret_cast<uint4*>(sm.tiles[r])[c];
        }
    }
}
__device__ __forceinline__ int4 features(const float* __restrict__ rgb,const h* __restrict__ raw,
                      const h* __restrict__ full,const float* __restrict__ bias,int offset,int v){
    int row=offset/N,col=offset%N;
    int4 value;
    h* dst=reinterpret_cast<h*>(&value);
    if(v<4){
        int4 packed=reinterpret_cast<const int4*>(raw)[offset*4+v];
        const h* src=reinterpret_cast<const h*>(&packed);
        #pragma unroll
        for(int k=0;k<8;++k){
            float x=__half2float(src[k])+bias[8*v+k];
            dst[k]=__float2half_rn(x*(.625f+.375f*erff(.7071067811865475f*x)));
        }
    }else if(v<6){
        value=reinterpret_cast<const int4*>(full)[offset*2+v-4];
    }else{
        float a[8]={};
        float3 c=rgbfloat(rgb,row,col);
        #pragma unroll
        for(int j=0;j<8;++j){
            float3 z=rgbfloat(rgb,row+fl30_offsets[j][0],col+fl30_offsets[j][1]);
            #pragma unroll
            for(int k=0;k<8;++k){
                float d=(v==6)? z.x-c.x : (k<4 ? z.y-c.y : z.z-c.z);
                a[k]+=d*(v==6 ? fl30_basis[j][k] : fl30_basis[j][(k&3)==3 ? 7 : (k&3)]);
            }
        }
        if (v==6) {
            #pragma unroll
            for(int k=0;k<8;++k) dst[k]=__float2half_rn(fabsf(a[k]));
        } else {
            // The 7 distinct entries in the last two rows of the local
            // Gram matrix, plus a slope norm in the duplicate slot.
            constexpr float eps = 2.0f / 255.0f;
            const float inv = rsqrtf(a[2]*a[2]+a[6]*a[6]+a[3]*a[3]+a[7]*a[7]+eps*eps);
            #pragma unroll
            for (int k=0;k<4;++k){
                dst[k]=__float2half_rn((a[k]*a[2]+a[k+4]*a[6])*inv);
                if (k!=2) dst[k+4]=__float2half_rn((a[k]*a[3]+a[k+4]*a[7])*inv);
            }
            const float q = (a[0]*a[0]+a[4]*a[4]) + (a[1]*a[1]+a[5]*a[5]);
            dst[6]=__float2half_rn((0.5f*q)/(sqrtf(q+eps*eps)+eps));
        }
    }
    return value;
}
struct __align__(16) Staging72 {
    h patch[180][64];
    union {
       h weights[2][2][72][32];
       h tiles[128][72];
    };
    uint4 bias[9];
};
static_assert(sizeof(Staging72)<=48512);
template<bool PACK,bool SW>
__global__ __launch_bounds__(256,2) void detail72(
   const h* __restrict__ img, const h* __restrict__ dv,
   const h* __restrict__ full,const h* __restrict__ pbar,
   const h* __restrict__ w, const h* __restrict__ bias,
   h* __restrict__ y,float scale) {
    __shared__ Staging72 sm;
    int t=threadIdx.x, warp=t/32, lane=t%32;
    int x0=blockIdx.x*16, y0=blockIdx.y*8;
    auto weight=[&](int s) {
        #pragma unroll
        for(int i=0;i<3;i++){
            int u=t+i*256, r=(u>>2)%72, c=u&3, f=(u>>2)/72;
            if(u<576)cp_async_16_cg(sm.weights[s&1][f][r]+(c^((r>>1)&3))*8,w+s*4608+u*8);
        }
        cp_async_commit();
    };
    if(t<9)cp_async_16_cg(&sm.bias[t],bias+t*8);
    weight(0);
    weight(1);

    #pragma unroll
    for (int j=0;j<3;++j){
        int r=t/4+j*64, v=t%4;
        if(r>=180)continue;
        int p=source((y0+r/18)*578+x0+r%18);
        int4 val=features((float const*)img,dv,full,(float const*)pbar,p,v);
        *reinterpret_cast<int4*>(&sm.patch[r][8*(v^(r&7))])=val;
    }
    #pragma unroll
    for (int j=0;j<2;++j){
        int r=t/2+j*128, v=4+(t%2);
        if(r>=180) continue;
        int p=source((y0+r/18)*578+x0+r%18);
        int4 val=features((float const*)img,dv,full,(float const*)pbar,p,v);
        *reinterpret_cast<int4*>(&sm.patch[r][8*(v^(r&7))])=val;
    }
    if(t<180){
        int p=source((y0+t/18)*578+x0+t%18);
        #pragma unroll
        for (int v=6;v<8;++v){
            int4 val=features((float const*)img,dv,full,(float const*)pbar,p,v);
            *reinterpret_cast<int4*>(&sm.patch[t][8*(v^(t&7))])=val;
        }
    }
    unsigned z[1][9][2]={};
    int wn=0, wm=warp;
    #pragma unroll 9
    for(int s=0;s<9;s++){
        if(s<8)cp_async_wait<1>();else cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for(int f=0;f<2;f++){
            int wtap=s*2+f;
            int hi=wtap>=9, tap=wtap-9*hi, y=tap/3, x=tap%3;
            #pragma unroll
            for(int k=0;k<2;k++){
                unsigned a[1][4];
                #pragma unroll
                for(int m=0;m<1;m++){
                    int row=(wm+m+y)*18+(lane&15)+x;
                    int col=hi*4+k*2+(lane>>4);
                    ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.patch[row][8*(col^(row&7))]);
                }
                #pragma unroll
                for(int n=0;n<5;n++){
                    unsigned b[4];
                    int row=wn*48+n*16+(lane&7)+(n==4?0:(lane>>4)*8);
                    int col=(k*2+((lane>>3)&1))^((row>>1)&3);
                    if(n==4){unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(&sm.weights[s&1][f][row][8*col]));asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b[0]),"=r"(b[1]):"r"(addr));}
                    else ldmatrix_x4(b[0],b[1],b[2],b[3],&sm.weights[s&1][f][row][8*col]);
                    #pragma unroll
                    for(int m=0;m<1;m++){
                        #pragma unroll
                        for(int i=0;i<2;i++){
                            if(n==4 && i==1)continue;
                            auto &q=z[m][n*2+i];
                            mma_m16n8k16_f16(q[0],q[1],a[m][0],a[m][1],a[m][2],a[m][3],b[2*i],b[2*i+1],q[0],q[1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if(s<7)weight(s+2);
    }

    #pragma unroll
    for(int n=0;n<9;n++){
        int c=wn*6+n;
        unsigned bias2=reinterpret_cast<unsigned*>(&sm.bias[c])[lane&3];
        #pragma unroll
        for(int m=0;m<1;m++){
            #pragma unroll
            for(int j=0;j<2;j++){
                int r=(wm+m)*16+j*8+(lane>>2);
                unsigned v=z[m][n][j];
                asm("add.rn.f16x2 %0,%1,%2;":"=r"(v):"r"(v),"r"(bias2));
                int col=c*8+2*(lane&3);
                if constexpr (SW) *reinterpret_cast<unsigned*>(&sm.tiles[r][col])=v;
                else *reinterpret_cast<unsigned*>(y+((y0+(r>>4))*576+x0+(r&15))*72+col)=v;
            }
        }
    }
    if constexpr (SW) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<5;j++){
            int t0=t+256*j,r=t0/9,c=t0%9;
            if(t0>=1152)continue;
            reinterpret_cast<uint4*>(y+((y0+(r>>4))*576+x0+(r&15))*72)[c]=reinterpret_cast<uint4*>(sm.tiles[r])[c];
        }
    }
}
// Aligned input patches staged once per group of 32 input channels.
// Weights: G,KY,KX,N,C32. Reference XMMA accumulation and D+B order.
template<int H,int ST>
struct __align__(16) Tile128 {
    static constexpr int M=H*16, A=(H+2)*18;
    union { struct { h patch[2][A][32]; h weights[ST][128][32]; } main;
            h tiles[M][128]; };
    uint4 bias[16];
};
template<int H,int ST,bool SW,int EXIT=0,bool SCALE=false>
__global__ __launch_bounds__(256,2) void truck(const h * __restrict__ x,const h* __restrict__ sk,
                       const h* __restrict__ w,const h* __restrict__ b,h * __restrict__ y){
    extern __shared__ char pool[];
    auto &sm=*reinterpret_cast<Tile128<H,ST>*>(pool);
    constexpr int WM=H/4, A=(H+2)*18;
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int x0=blockIdx.x*16, y0=blockIdx.y*H;
    int wm=warp/2,wn=warp%2;
    auto input=[&](int g){
        #pragma unroll
        for(int j=0;j<(A+63)/64;j++){
            int r=t/4+j*64, c=t&3;
            if (r<A){
                int ix=x0+r%18-1,iy=y0+r/18-1;
                bool in=(unsigned)ix<288 && (unsigned)iy<288;
                int p=in?iy*288+ix:0;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(sm.main.patch[g&1][r]+(c^((r>>1)&3))*8));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"((SCALE?sk:x)+p*128+g*32+c*8),"r"(in?16:0));
            }
        }
    };
    auto wt=[&](int g, int tap){
        #pragma unroll
        for(int j=0;j<2;j++){
            int r=t/4+j*64,c=t&3;
            cp_async_16_cg(&sm.main.weights[tap%ST][r][(c^((r>>1)&3))*8],w+((g*9+tap)*128+r)*32+c*8);
        }
    };
    if(t<16)cp_async_16_cg(sm.bias+t,b+t*8);
    float* iv=reinterpret_cast<float*>(pool+sizeof(Tile128<H,ST>));
    if constexpr(SCALE) if(t<A){
        int ix=x0+t%18-1,iy=y0+t/18-1;
        bool in=(unsigned)ix<288&&(unsigned)iy<288;
        iv[t]=in?__ldg(reinterpret_cast<const float*>(x)+iy*288+ix):0.f;
    }
    auto scale=[&](int g){
        #pragma unroll
        for(int j=0;j<3;j++){
            int r=t/4+j*64,c=t&3;
            if(r>=A)continue;
            uint4& cell=*reinterpret_cast<uint4*>(&sm.main.patch[g&1][r][c*8]);
            uint4 q=cell;
            #pragma unroll
            for(int i=0;i<4;i++){
                half2& e=((half2*)&q)[i]; float2 a=__half22float2(e);
                e=__floats2half2_rn(a.x*iv[r],a.y*iv[r]);
            }
            cell=q;
        }
    };
    input(0);
    #pragma unroll
    for(int i=0;i<ST-1;i++){ wt(0,i);cp_async_commit(); }
    unsigned z[WM][8][2]={};
    #pragma unroll 1
    for(int g=0;g<4;g++){
        #pragma unroll
        for(int s=0;s<9;s++){
            cp_async_wait<ST-2>();
            __syncthreads();
            constexpr int lead=ST-1;
            if(s+lead<9)wt(g,s+lead);
            else if(g<3)wt(g+1,s+lead-9);
            if(s==4 && g<3)input(g+1);
            cp_async_commit();
            if constexpr(SCALE){
                if(g==0&&s==0){scale(0);__syncthreads();}
                if(s==6&&g<3)scale(g+1);
            }
            #pragma unroll
            for(int k=0;k<2;k++){
                unsigned a[WM][4];
                #pragma unroll
                for(int m=0;m<WM;m++){
                    int r=(wm*WM+m+s/3)*18+(lane&15)+s%3;
                    int c=(k*2+(lane>>4))^((r>>1)&3);
                    ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.main.patch[g&1][r][c*8]);
                }

                #pragma unroll
                for(int n=0;n<4;n++){
                    unsigned v[4];
                    int r=wn*64+n*16+(lane&7)+((lane>>4)*8);
                    int c=(k*2+((lane>>3)&1))^((r>>1)&3);
                    ldmatrix_x4(v[0],v[1],v[2],v[3], &sm.main.weights[s%ST][r][8*c]);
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
    if constexpr(EXIT==1) {
  #pragma unroll
  for(int j=0;j<8;j++){
    int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
    uint4& cell=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]);
    uint4 q=cell,a=__ldg(reinterpret_cast<const uint4*>(sk)+p),bb=sm.bias[c];
    half2 *v=(half2*)&q,*va=(half2*)&a,*vb=(half2*)&bb; float2 f[4]; float s[4];
    #pragma unroll
    for(int i=0;i<4;i++){
      v[i]=__hadd2(__hadd2(v[i],va[i]),vb[i]);
      f[i]=__half22float2(v[i]); s[i]=fmaf(f[i].x,f[i].x,f[i].y*f[i].y); }
    float sq=((s[0]+s[1])+s[2])+s[3];
    unsigned mask=(t&16)?0xffff0000u:0x0000ffffu;
    #pragma unroll
    for(int o=8;o;o>>=1) sq+=__shfl_xor_sync(mask,sq,o,16);
    float inv=rsqrtf(fmaf(sq,1.f/128.f,1.f));
    #pragma unroll
    for(int i=0;i<4;i++) v[i]=__floats2half2_rn(f[i].x*inv,f[i].y*inv);
    reinterpret_cast<uint4*>(y)[p]=q;
  }

    } else if constexpr(EXIT==2){
    #pragma unroll
for(int j=0;j<8;j++){
  int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
  uint4 q=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]),e=sm.bias[c];
  for(int k=0;k<4;k++) ((half2*)&q)[k]=__hadd2(((half2*)&q)[k],((half2*)&e)[k]);
  reinterpret_cast<uint4*>(y)[p]=q;
}

    } else {
    #pragma unroll
    for(int j=0;j<H;j++){
        int r=t/16+j*16,c=t%16;
        int p=((y0+j)*288+x0+t/16)*16+c;
        uint4 add=__ldg(reinterpret_cast<const uint4*>(sk)+p);
        uint4 bias=sm.bias[c];
        uint4 result=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]);
        #pragma unroll
        for(int k=0;k<4;k++){
            auto &v=reinterpret_cast<half2*>(&result)[k];
            v=__hadd2(__hadd2(v,reinterpret_cast<half2*>(&add)[k]),reinterpret_cast<half2*>(&bias)[k]);
        }
        reinterpret_cast<uint4*>(y)[p]=result;
    }
    }
}
struct __align__(16) Loom {
    union {
        struct {
            h a[2][180][32];
            h full[180][16];
        } in;
        h raw[2][128][32];
    };
    h w[2][7][32][16];
    uint4 bias[4];
};
static_assert(sizeof(Loom)==43200);
__device__ __forceinline__ float v1_gelu(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
template<bool SM,bool V1=false>
__global__ __launch_bounds__(256,2) void mix48(
    const h* __restrict__ b, const h* __restrict__ s,const h* __restrict__ full,
    const h* __restrict__ pw,const h* __restrict__ pb,const float* __restrict__ origin,h* __restrict__ first,h* __restrict__ combined) {
    __shared__ Loom sm;
    int t=threadIdx.x,l=t&31,warp=t/32;
    int x0=blockIdx.x*16,y0=blockIdx.y*8;
    auto weight=[&](int st){
        #pragma unroll
        for(int i=0;i<2;i++){
            int u=t+i*256,r=(u/2)%32,c=u&1;
            if(u<448) cp_async_16_cg(&sm.w[st&1][u/64][r][(c^((r>>2)&1))*8], pw+st*3584+u*8);
        }
        cp_async_commit();
    };
    #pragma unroll
    for(int j=0;j<3;j++){
        int r=t/4+j*64,k=t%4;
        if(r>=180) continue;
        int y=y0+r/18-1,x=x0+r%18-1;
        bool valid=(unsigned)x<576 && (unsigned)y<576;
        if(!valid) y=x=0;
        #pragma unroll
        for(int o=0;o<2;o++) {
            int d=o && x && y;
            int i=y-d, a=x-d;
            auto p=(d?s:b)+((i>>1)*288+(a>>1))*128+((i&1)*2+(a&1))*32+k*8;
            unsigned adr=static_cast<unsigned>(__cvta_generic_to_shared(&sm.in.a[o][r][8*(k^((r>>1)&3))]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(adr),"l"(p),"r"(valid?16:0));
        }
    }
    if(t<4)cp_async_16_cg(sm.bias+t,pb+t*8);
    weight(0);weight(1);
    if(t<180){
        int iy=y0+t/18-1, ix=x0+t%18-1, r=(t>>2)&1;
        uint4 a=make_uint4(0,0,0,0),d=a;
        if((unsigned)ix<576 && (unsigned)iy<576) {
            auto p=reinterpret_cast<const uint4*>(full+(iy*576+ix)*16);
            a=__ldg(p);d=__ldg(p+1);
        }
        reinterpret_cast<uint4*>(sm.in.full[t])[r]=make_uint4(a.x,a.y,d.x,d.y);
        reinterpret_cast<uint4*>(sm.in.full[t])[r^1]=make_uint4(a.z,a.w,d.z,d.w);
    }
    unsigned z[2][4][2]={};
    #pragma unroll
    for(int st=0;st<4;st++){
        if(st<3)cp_async_wait<1>();else cp_async_wait<0>();
        __syncthreads();
        #pragma unroll
        for(int sub=0;sub<7;sub++){
            int k=st*7+sub;
            int sel=min(26,(k&~1)+(l>>4));
            int tap=sel/3, c=sel%3, side=k%2;
            int r=(warp+tap/3)*18+(l&15)+tap%3;
            unsigned x[2][4];
            #pragma unroll
            for(int o=0;o<2;o++){
                auto p=c==2 ? &sm.in.full[r][(side^((r>>2)&1))*8]
                            : &sm.in.a[o][r][((c*2+side)^((r>>1)&3))*8];
                ldmatrix_x4(x[o][0],x[o][1],x[o][2],x[o][3],p);
            }
            #pragma unroll
            for(int n=0;n<2;n++){
                int u=n*16+(l&7)+(l>>4)*8,v=((l>>3)&1)^((u>>2)&1);
                unsigned w[4];
                ldmatrix_x4(w[0],w[1],w[2],w[3],&sm.w[st&1][sub][u][v*8]);
                #pragma unroll
                for(int o=0;o<2;o++){
                    #pragma unroll
                    for(int j=0;j<2;j++){
                        auto &q=z[o][n*2+j];
                        mma_m16n8k16_f16(q[0],q[1],x[o][0],x[o][1],x[o][2],x[o][3],w[2*j],w[2*j+1],q[0],q[1]);
                    }
                }
            }
        }
        __syncthreads();
        if(st<2)weight(st+2);
    }
    #pragma unroll
    for(int o=0;o<2;++o){
        #pragma unroll
        for(int n=0;n<2;++n){
            int r=warp*16+(l&15), c=(2*n+(l>>4))^((r>>1)&3);
            unsigned adr=static_cast<unsigned>(__cvta_generic_to_shared(&sm.raw[o][r][c*8]));
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"::
                    "r"(adr),"r"(z[o][n*2][0]),"r"(z[o][n*2][1]),"r"(z[o][n*2+1][0]),"r"(z[o][n*2+1][1]):"memory");
        }
    }
    __syncthreads();
    // Write the primary raw plane to InkRead. The detail path sees the two-origin mean
    // after both half convolutions, each half bias, and both FP32 activations.
    #pragma unroll
    for(int j=0;j<2;j++){
        int r=t/4+j*64,c=t%4;
        uint4 a=reinterpret_cast<uint4*>(sm.raw[0][r])[c^((r>>1)&3)];
        uint4 d=reinterpret_cast<uint4*>(sm.raw[1][r])[c^((r>>1)&3)];
        uint4 bias=sm.bias[c], avg;
        #pragma unroll
        for(int k=0;k<4;k++){
            auto &v=reinterpret_cast<half2*>(&a)[k];
            auto &w=reinterpret_cast<half2*>(&d)[k];
            v=__hadd2(v,reinterpret_cast<half2*>(&bias)[k]);
            w=__hadd2(w,reinterpret_cast<half2*>(&bias)[k]);
        }
        int p=((y0+r/16)*576+x0+(r&15))*4+c;
        if constexpr (!V1) reinterpret_cast<uint4*>(first)[p]=a;
        auto activation=[](float x) {
            float g=0.5f*x*(1.f+erff(x*0.7071067811865475f));
            return fmaf(.75f,g,.25f*x);
        };
        #pragma unroll
        for(int k=0;k<8;k++){
            float v=__half2float(reinterpret_cast<h*>(&a)[k]);
            float u=__half2float(reinterpret_cast<h*>(&d)[k]);
            if constexpr(V1)
                reinterpret_cast<h*>(&avg)[k]=__float2half_rn(.5f*__fadd_rn(v1_gelu(v),v1_gelu(u)));
            else
                reinterpret_cast<h*>(&avg)[k]=__float2half_rn(.5f*(activation(v+origin[c*8+k])+activation(u+origin[c*8+k+32])));
        }
        reinterpret_cast<uint4*>(combined)[p]=avg;
    }
}
// Each warp forms exactly one 128-channel normalized Haar vector.
__global__ __launch_bounds__(256,4)
void haar32(const h* __restrict__ act,const h* __restrict__ full,const h* __restrict__ pbar,
            const h* __restrict__ G,h* __restrict__ src_out) {
    __shared__ float sm_h[8][128];
    int const warp=threadIdx.x>>5, lane=threadIdx.x&31;
    int const tile=blockIdx.x*8+warp;
    int const pix0=(tile/288)*1152+(tile%288)*2;
    auto read=[&](int p) {
        const h* ptr = lane<16 ? act+p*32+lane :
                       (lane<24 ? pbar+p*16+(lane-16) : full+p*16+(lane-24));
        return __half2float(__ldg(ptr));
    };
    float const k00=read(pix0), k01=read(pix0+1), k10=read(pix0+576), k11=read(pix0+577);
    float const h0 = 0.5f * (k00 + k01 + k10 + k11), h1 = 0.5f * (k00 - k01 + k10 - k11);
    float const h2 = 0.5f * (k00 + k01 - k10 - k11), h3 = 0.5f * (k00 - k01 - k10 + k11);
    float hs = h0 + h1 + h2 + h3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hs += __shfl_xor_sync(0xffffffffu, hs, off);
    float const hmean = hs * (1.0f / 128.0f);
    float const d0 = h0 - hmean, d1 = h1 - hmean, d2 = h2 - hmean, d3 = h3 - hmean;
    float hsq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) hsq += __shfl_xor_sync(0xffffffffu, hsq, off);
    float const hinv = rsqrtf(hsq * (1.0f / 128.0f) + 1e-5f);
    sm_h[warp][lane + 0] = d0 * hinv; sm_h[warp][lane + 32] = d1 * hinv;
    sm_h[warp][lane + 64] = d2 * hinv; sm_h[warp][lane + 96] = d3 * hinv;
    __syncwarp();

    uint2 const gq = __ldg(reinterpret_cast<uint2 const*>(G + tile * 128) + lane);
    float2 const ga = __half22float2(*reinterpret_cast<__half2 const*>(&gq.x));
    float2 const gb = __half22float2(*reinterpret_cast<__half2 const*>(&gq.y));
    float gs = ga.x + ga.y + gb.x + gb.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xffffffffu, gs, off);
    float const gmean = gs * (1.0f / 128.0f);
    float const ev[4] = {ga.x - gmean, ga.y - gmean, gb.x - gmean, gb.y - gmean};
    float gsq = ev[0]*ev[0] + ev[1]*ev[1] + ev[2]*ev[2] + ev[3]*ev[3];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_xor_sync(0xffffffffu, gsq, off);
    float const ginv = rsqrtf(gsq * (1.0f / 128.0f) + 1e-5f);
    constexpr float C_G = 0.9354143466934853f, C_H = 0.3535533905932738f;
    float out4[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int const c = lane * 4 + k, pidx = (73 * c + 19) & 127;
        float const psgn = (__popc(c & 85) & 1) ? -1.0f : 1.0f;
        out4[k] = C_G * (ev[k] * ginv) + C_H * (sm_h[warp][pidx] * psgn);
    }
    __half2 const lo = __floats2half2_rn(out4[0], out4[1]), hi = __floats2half2_rn(out4[2], out4[3]);
    reinterpret_cast<uint2*>(src_out + tile * 128)[lane]=make_uint2(*reinterpret_cast<unsigned const*>(&lo), *reinterpret_cast<unsigned const*>(&hi));
}
struct __align__(16) TapTile {
    union { h p0[2][324][32]; h bar[4][256][16]; };   // 41,472; bar after the last HMMA
    h p1[2][361][32];                                 // 46,208
    h w[3][64][32];                                   // 12,288
    uint4 bias[8];
};
static_assert(sizeof(TapTile)==100096);               // limit 101,376: one block per SM

__global__ __launch_bounds__(256,1) void taps(        // grid (18,18), dynamic 100096
    const h* __restrict__ x0,const h* __restrict__ x1, // ReverseProj output, Add_6 (NHWC)
    const h* __restrict__ w,const h* __restrict__ b,h* __restrict__ out){
    extern __shared__ char pool[];
    auto& sm=*reinterpret_cast<TapTile*>(pool);
    const int t=threadIdx.x,lane=t&31,hi=lane>>4,wr=(t>>5)*2;
    const int X=blockIdx.x*16,Y=blockIdx.y*16;
    auto fill=[&](h* d,int n,int wd,int lead,const h* src,int g){
        #pragma unroll
        for(int i=t;i<n*4;i+=256){
            int r=i>>2,c=i&3,x=X+r%wd-lead,y=Y+r/wd-lead;
            bool in=(unsigned)x<288u && (unsigned)y<288u; int p=in?y*288+x:0;
            unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(d+r*32+(c^((r>>1)&3))*8));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         ::"r"(a),"l"(src+p*128+g*32+c*8),"r"(in?16:0));
        }
    };
    auto input=[&](int g){ fill(sm.p0[g&1][0],324,18,1,x0,g); fill(sm.p1[g&1][0],361,19,2,x1,g); };
    auto wt=[&](int g,int s){ int r=t>>2,c=t&3;
        cp_async_16_cg(&sm.w[s%3][r][(c^((r>>1)&3))*8],w+((g*9+s)*64+r)*32+c*8); };
    if(t<8) cp_async_16_cg(sm.bias+t,b+t*8);
    input(0); wt(0,0); cp_async_commit(); wt(0,1); cp_async_commit();
    unsigned z0[2][8][2]={},z1[2][8][2]={};
    #pragma unroll 1
    for(int g=0;g<4;++g){
        #pragma unroll
        for(int s=0;s<9;++s){
            cp_async_wait<1>(); __syncthreads();
            if(s+2<9) wt(g,s+2); else if(g<3) wt(g+1,s-7);
            if(s==1 && g<3) fill(sm.p0[(g+1)&1][0],324,18,1,x0,g+1);
            if(s==4 && g<3) fill(sm.p1[(g+1)&1][0],361,19,2,x1,g+1);
            cp_async_commit();
            #pragma unroll
            for(int k=0;k<2;++k){
                unsigned a0[2][4],a1[3][2][4];
                #pragma unroll
                for(int m=0;m<2;++m){ int r=(wr+m+s/3)*18+s%3+(lane&15);
                    ldmatrix_x4(a0[m][0],a0[m][1],a0[m][2],a0[m][3],
                                &sm.p0[g&1][r][((k*2+hi)^((r>>1)&3))*8]); }
                #pragma unroll
                for(int m=0;m<3;++m) for(int d=0;d<2;++d){
                    int r=(wr+m+s/3)*19+s%3+1-d+(lane&15);
                    ldmatrix_x4(a1[m][d][0],a1[m][d][1],a1[m][d][2],a1[m][d][3],
                                &sm.p1[g&1][r][((k*2+hi)^((r>>1)&3))*8]); }
                #pragma unroll
                for(int v=0;v<4;++v){
                    unsigned B[4]; int r=v*16+(lane&7)+hi*8;
                    ldmatrix_x4(B[0],B[1],B[2],B[3],
                                &sm.w[s%3][r][((k*2+((lane>>3)&1))^((r>>1)&3))*8]);
                    #pragma unroll
                    for(int m=0;m<2;++m) for(int i=0;i<2;++i){
                        auto& p=z0[m][v*2+i]; auto& A=a0[m];
                        mma_m16n8k16_f16(p[0],p[1],A[0],A[1],A[2],A[3],B[2*i],B[2*i+1],p[0],p[1]);
                        auto& q=z1[m][v*2+i]; auto& C=a1[m+1-(v>>1)][v&1];
                        mma_m16n8k16_f16(q[0],q[1],C[0],C[1],C[2],C[3],B[2*i],B[2*i+1],q[0],q[1]);
                    }
                }
            }
        }
    }
    cp_async_wait<0>(); __syncthreads();
    #pragma unroll
    for(int m=0;m<2;++m) for(int u=0;u<4;++u) for(int i=0;i<2;++i) for(int j=0;j<2;++j){
        const int v=3-u,rx=j*8+(lane>>2),r=(wr+m)*16+rx;
        auto fin=[&](unsigned a,int phase){
            unsigned c=reinterpret_cast<unsigned*>(sm.bias)[phase*8+i*4+(lane&3)];
            asm("add.rn.f16x2 %0,%1,%2;":"=r"(a):"r"(a),"r"(c));
            return *reinterpret_cast<half2*>(&a); };
        half2 a=fin(z0[m][u*2+i][j],u),c=fin(z1[m][v*2+i][j],v);
        if(Y+wr+m>=(v>>1) && X+rx>=(v&1)){            // otherwise keep tap 0, as haar does
            float2 p=__half22float2(a),q=__half22float2(c);
            a=__floats2half2_rn(.5f*(p.x+q.x),.5f*(p.y+q.y)); }
        *reinterpret_cast<half2*>(&sm.bar[u][r][(i^((r>>2)&1))*8+2*(lane&3)])=a;
    }
    __syncthreads();
    #pragma unroll
    for(int i=t;i<2048;i+=256){
        int row=i>>6,px=(i&63)>>1,c=i&1,u=(row&1)*2+(px&1),r=(row>>1)*16+(px>>1);
        reinterpret_cast<uint4*>(out+((2*Y+row)*576+2*X+px)*16)[c]=
            *reinterpret_cast<uint4*>(&sm.bar[u][r][(c^((r>>2)&1))*8]);
    }
}
__global__ __launch_bounds__(256,2)
void stem_gelu(const h* __restrict__ x,h* __restrict__ y){
    int t=blockIdx.x*256+threadIdx.x;
    uint4 u=__ldg(reinterpret_cast<const uint4*>(x)+t);
    h* a=reinterpret_cast<h*>(&u);
    #pragma unroll
    for(int c=0;c<8;c++){
        float e=__half2float(a[c]);
        a[c]=__float2half_rn(0.5f*e*(1.0f+erff(e*0.7071067811865475f)));
    }
    reinterpret_cast<uint4*>(y)[t]=u;
}
// The TensorRT filters are grouped by 32 input channels. The last group has
// only 16 channels, paired across adjacent taps into a shared-memory stage.
struct __align__(16) StemTile {
    union { struct { h patch[180][80]; h weights[2][128][32]; } main; h tiles[128][128]; };
    uint4 bias[16];
};
static_assert(sizeof(StemTile)==45440);
template<int O,bool PACKED>
__global__ __launch_bounds__(256,2)
void stem128(const h* __restrict__ src, const h* __restrict__ rgb,
             const h* __restrict__ w,const h* __restrict__ b,h* __restrict__ y){
    __shared__ StemTile sm;
    constexpr int WM=2,H=8;
    constexpr bool SW=true;
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int x0=blockIdx.x*16, y0=blockIdx.y*8;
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
    #pragma unroll
    for(int j=0;j<H;j++){
        int r=t/16+j*16,c=t%16;
        int p=((y0+j)*288+x0+t/16)*16+c;
        uint4 bias=sm.bias[c];
        uint4 result=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]);
        #pragma unroll
        for(int k=0;k<4;k++){
            auto &v=reinterpret_cast<half2*>(&result)[k];
            v=__hadd2(v,reinterpret_cast<half2*>(&bias)[k]);
        }
        reinterpret_cast<uint4*>(y)[p]=result;
    }
}
struct __align__(16) UnpackTile {
  union {
    struct { h patch[2][180][32]; h weights[3][128][32]; } main; // 47,616
    struct { h tiles[128][128]; h ring[3][128][16]; } out;       // 45,056
  };
  uint4 bias[16];       // @47,616
  uint4 side_bias[16];  // @47,872
};
static_assert(sizeof(UnpackTile)==48128); // <49,152: no attribute; 2 blocks/SM
__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
__device__ __forceinline__ uint2 gelu4(uint2 u) {
    __half2 const blo = *reinterpret_cast<__half2 const*>(&u.x);
    __half2 const bhi = *reinterpret_cast<__half2 const*>(&u.y);
    float2 const bu = __half22float2(blo), bv = __half22float2(bhi);
    float g0 = exact_gelu(bu.x), g1 = exact_gelu(bu.y);
    float g2 = exact_gelu(bv.x), g3 = exact_gelu(bv.y);
    __half2 const glo = __floats2half2_rn(g0, g1);
    __half2 const ghi = __floats2half2_rn(g2, g3);
    return make_uint2(*reinterpret_cast<unsigned const*>(&glo), *reinterpret_cast<unsigned const*>(&ghi));
}
// Each lane owns a disjoint 8-byte range of the already-swizzled patch.
// Pointwise GELU commutes with that permutation. No address-taken register
// array or variable indexing of a uint4: five full passes and five warps.
__device__ __forceinline__ void activate(UnpackTile& sm, int g) {
    uint2* cells = reinterpret_cast<uint2*>(&sm.main.patch[g&1][0][0]);
    #pragma unroll 1
    for (int i = threadIdx.x; i < 180 * 8; i += 256)
        cells[i] = gelu4(cells[i]);
}
template<bool RMS, bool GELU=false>
__global__ __launch_bounds__(256,2) void conv_rms_unpack(
    const h* __restrict__ x,const h* __restrict__ sk,const h* __restrict__ w,
    const h* __restrict__ b,const h* __restrict__ sw,const h* __restrict__ sb,
    h* __restrict__ y){
  constexpr int H=8,ST=3;
  extern __shared__ char pool[]; auto& sm=*reinterpret_cast<UnpackTile*>(pool);
    constexpr int WM=H/4, A=(H+2)*18;
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    int x0=blockIdx.x*16, y0=blockIdx.y*H;
    int wm=warp/2,wn=warp%2;
    auto input=[&](int g){
        #pragma unroll
        for(int j=0;j<(A+63)/64;j++){
            int r=t/4+j*64, c=t&3;
            if (r<A){
                int ix=x0+r%18-1,iy=y0+r/18-1;
                bool in=(unsigned)ix<288 && (unsigned)iy<288;
                int p=in?iy*288+ix:0;
                unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(sm.main.patch[g&1][r]+(c^((r>>1)&3))*8));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"::"r"(dst),"l"(x+p*128+g*32+c*8),"r"(in?16:0));
            }
        }
    };
    auto wt=[&](int g, int tap){
        #pragma unroll
        for(int j=0;j<2;j++){
            int r=t/4+j*64,c=t&3;
            cp_async_16_cg(&sm.main.weights[tap%ST][r][(c^((r>>1)&3))*8],w+((g*9+tap)*128+r)*32+c*8);
        }
    };
    if(t<16)cp_async_16_cg(sm.bias+t,b+t*8);
    if(t<16)cp_async_16_cg(sm.side_bias+t,sb+t*8);
    input(0);
    #pragma unroll
    for(int i=0;i<ST-1;i++){ wt(0,i);cp_async_commit(); }
    unsigned z[WM][8][2]={};
    #pragma unroll 1
    for(int g=0;g<4;g++){
        #pragma unroll
        for(int s=0;s<9;s++){
            cp_async_wait<ST-2>();
            __syncthreads();
            constexpr int lead=ST-1;
            if(s+lead<9)wt(g,s+lead);
            else if(g<3)wt(g+1,s+lead-9);
            if(s==4 && g<3)input(g+1);
            cp_async_commit();
            if constexpr(GELU) {
            // Initial patch was committed with wt(0,0). No warp may read it
            // until every warp has finished the in-place transform.
            if (g == 0 && s == 0) { activate(sm, 0); __syncthreads(); }
            // Next patch was committed at tap 4. wait_group 1 + CTA barrier
            // at tap 6 retires it. Tap 7's barrier publishes the transform;
            // all current-group reads below use the opposite slot.
            if (s == 6 && g < 3) activate(sm, g + 1);
            }
            #pragma unroll
            for(int k=0;k<2;k++){
                unsigned a[WM][4];
                #pragma unroll
                for(int m=0;m<WM;m++){
                    int r=(wm*WM+m+s/3)*18+(lane&15)+s%3;
                    int c=(k*2+(lane>>4))^((r>>1)&3);
                    ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],&sm.main.patch[g&1][r][c*8]);
                }

                #pragma unroll
                for(int n=0;n<4;n++){
                    unsigned v[4];
                    int r=wn*64+n*16+(lane&7)+((lane>>4)*8);
                    int c=(k*2+((lane>>3)&1))^((r>>1)&3);
                    ldmatrix_x4(v[0],v[1],v[2],v[3], &sm.main.weights[s%ST][r][8*c]);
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
    }
    cp_async_wait<0>(); __syncthreads();
  auto load=[&](int k){ int r=t>>1,c=t&1;
    cp_async_16_cg(&sm.out.ring[k%3][r][(c^((r>>2)&1))*8],sw+(k*128+r)*16+c*8);
    cp_async_commit(); };
  load(0); load(1); load(2);                    // hidden under the RMS pass
  auto spill=[&]{                               // same as read5.cu:686-697
    #pragma unroll
    for(int m=0;m<2;m++)
      #pragma unroll
      for(int n=0;n<4;n++){
        int r=(wm*2+m)*16+(lane&15),c=(wn*8+n*2+(lane>>4))^(r&7);
        unsigned p=(unsigned)__cvta_generic_to_shared(&sm.out.tiles[r][c*8]);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
          ::"r"(p),"r"(z[m][n*2][0]),"r"(z[m][n*2][1]),
            "r"(z[m][n*2+1][0]),"r"(z[m][n*2+1][1]):"memory");
      }};
  spill(); __syncthreads();
  #pragma unroll
  for(int j=0;j<8;j++){
    int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
    uint4& cell=*reinterpret_cast<uint4*>(&sm.out.tiles[r][(c^(r&7))*8]);
    uint4 q=cell,a=__ldg(reinterpret_cast<const uint4*>(sk)+p),bb=sm.bias[c];
    half2 *v=(half2*)&q,*va=(half2*)&a,*vb=(half2*)&bb; float2 f[4]; float s[4];
    #pragma unroll
    for(int i=0;i<4;i++){
      v[i]=__hadd2(__hadd2(v[i],va[i]),vb[i]);
      if constexpr(RMS) {f[i]=__half22float2(v[i]); s[i]=fmaf(f[i].x,f[i].x,f[i].y*f[i].y); }
    }
    if constexpr(RMS){
    float sq=((s[0]+s[1])+s[2])+s[3];
    unsigned mask=(t&16)?0xffff0000u:0x0000ffffu;
    #pragma unroll
    for(int o=8;o;o>>=1) sq+=__shfl_xor_sync(mask,sq,o,16);
    float inv=rsqrtf(fmaf(sq,1.f/128.f,1.f));
    #pragma unroll
    for(int i=0;i<4;i++) v[i]=__floats2half2_rn(f[i].x*inv,f[i].y*inv);
    }
    cell=q;                                     // each thread owns this cell
  }
  #pragma unroll
  for(int m=0;m<2;m++)
    #pragma unroll
    for(int n=0;n<8;n++) z[m][n][0]=z[m][n][1]=0u;
  #pragma unroll
  for(int k=0;k<8;k++){
    if(k==0||k==7) cp_async_wait<0>(); else cp_async_wait<1>();
    __syncthreads();
    if(k>=1&&k<6) load(k+2);                    // reuses slot of step k-1
    unsigned a[2][4];
    #pragma unroll
    for(int m=0;m<2;m++){ int r=(wm*2+m)*16+(lane&15);
      ldmatrix_x4(a[m][0],a[m][1],a[m][2],a[m][3],
                  &sm.out.tiles[r][((2*k+(lane>>4))^(r&7))*8]); }
    #pragma unroll
    for(int n=0;n<4;n++){ unsigned v[4];
      int r=wn*64+n*16+(lane&7)+(lane>>4)*8;
      ldmatrix_x4(v[0],v[1],v[2],v[3],
                  &sm.out.ring[k%3][r][(((lane>>3)&1)^((r>>2)&1))*8]);
      #pragma unroll
      for(int m=0;m<2;m++)
        #pragma unroll
        for(int i=0;i<2;i++){ auto& d=z[m][n*2+i];
          mma_m16n8k16_f16(d[0],d[1],a[m][0],a[m][1],a[m][2],a[m][3],
                           v[2*i],v[2*i+1],d[0],d[1]); }
    }
  }
  __syncthreads(); spill(); __syncthreads();
  #pragma unroll
  for(int j=0;j<8;j++){
    int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
    uint4 q=*reinterpret_cast<uint4*>(&sm.out.tiles[r][(c^(r&7))*8]),e=sm.side_bias[c];
    #pragma unroll
    for(int i=0;i<4;i++) ((half2*)&q)[i]=__hadd2(((half2*)&q)[i],((half2*)&e)[i]);
    reinterpret_cast<uint4*>(y)[p]=q;
  }
}

// d[y][x]: one channel pair. f = 4*i(height) + j(width)
__device__ __forceinline__ void wfwd(const half2 (&d)[4][4], half2 (&V)[16]) {
  half2 t[4][4];
  for (int c=0;c<4;c++) {
    t[0][c]=__hsub2(d[0][c],d[2][c]);  t[1][c]=__hadd2(d[1][c],d[2][c]);
    t[2][c]=__hsub2(d[2][c],d[1][c]);  t[3][c]=__hsub2(d[1][c],d[3][c]);
  }
  for (int i=0;i<4;i++) {
    V[4*i+0]=__hsub2(t[i][0],t[i][2]); V[4*i+1]=__hadd2(t[i][1],t[i][2]);
    V[4*i+2]=__hsub2(t[i][2],t[i][1]); V[4*i+3]=__hsub2(t[i][1],t[i][3]);
  }
}

// p[f]: one output pair. Only pairs 0 and 1 need computing.
__device__ __forceinline__ void winv(const half2 (&p)[16], half2 (&y)[2][2], half2 zero) {
  half2 s[2][4];
  for (int j=0;j<4;j++) {
    s[0][j]=__hadd2(__hadd2(p[j],p[4+j]),p[8+j]);
    s[1][j]=__hsub2(__hsub2(p[4+j],p[8+j]),p[12+j]);
  }
  for (int r=0;r<2;r++) {
    y[r][0]=__hadd2(__hadd2(__hadd2(s[r][0],s[r][1]),s[r][2]),zero);
    y[r][1]=__hadd2(__hsub2(__hsub2(s[r][1],s[r][2]),s[r][3]),zero);
  }
}

__device__ __forceinline__ unsigned word(half2 v){
    return __half_as_ushort(v.x)|(unsigned(__half_as_ushort(v.y))<<16);
}
__device__ __forceinline__ half2 unpack(unsigned v){
    return __halves2half2(__ushort_as_half(v&65535),__ushort_as_half(v>>16));
}

// One warp handles two rows of eight adjacent 2x2 tiles, in descending groups of 16 input channels.
__global__ __launch_bounds__(128,2) void wfinal(const half2* __restrict__ x,const half2* __restrict__ act,
 const half2* __restrict__ w, half2* __restrict__ o) {
    int t=threadIdx.x,l=t&31, row=l>>2,q=l&3;
    int tile=(blockIdx.x*4+(t>>5))*8+row;
    int y0=(tile/288)*4,x0=(tile%288)*2;
    unsigned C[2][16]={};
    #pragma unroll 1
    for(int st=0;st<5;st++){
        int k=(4-st)*8;
        half2 a[4][16];
        #pragma unroll
        for(int p=0;p<4;p++){
            half2 d[4][4];
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    int y=y0+i+2*(p&1)-1,xx=x0+j-1;
                    d[i][j]=((unsigned)y<576&&(unsigned)xx<576)? (k<16 ? act[(y*576+xx)*16+k+q+(p>>1)*4] : x[(y*576+xx)*24+k-16+q+(p>>1)*4]) : __float2half2_rn(0);
                }
            }
            wfwd(d,a[p]);
        }
        #pragma unroll
        for(int f=0;f<16;f++){
            int idx=(8*f+row)*40+k+q;
            mma_m16n8k16_f16(C[0][f],C[1][f],word(a[0][f]),word(a[1][f]),word(a[2][f]),word(a[3][f]),
                                word(w[idx]),word(w[idx+4]),C[0][f],C[1][f]);
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        half2 p[16],y[2][2];
        #pragma unroll
        for(int f=0;f<16;f++)p[f]=unpack(C[r][f]);
        winv(p,y,__float2half2_rn(0));
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++)o[((y0+2*r+i)*576+x0+j)*4+q]=y[i][j];
        }
    }
}
__global__ __launch_bounds__(128,2) void final16(const half2* __restrict__ x,const half2* __restrict__ bias,
 const half2* __restrict__ w, half2* __restrict__ o) {
    int t=threadIdx.x,l=t&31, row=l>>2,q=l&3;
    int tile=(blockIdx.x*4+(t>>5))*8+row;
    int y0=(tile/288)*4,x0=(tile%288)*2;
    unsigned C[2][2][16]={};
    #pragma unroll 1
    for(int st=0;st<5;st++){
        int k=(4-st)*8;
        half2 a[4][16];
        #pragma unroll
        for(int p=0;p<4;p++){
            half2 d[4][4];
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    int y=y0+i+2*(p&1)-1,xx=x0+j-1;
                    d[i][j]=((unsigned)y<576&&(unsigned)xx<576)? x[(y*576+xx)*40+k+q+(p>>1)*4] : __float2half2_rn(0);
                }
            }
            wfwd(d,a[p]);
        }
        #pragma unroll
        for(int n=0;n<2;n++)
        #pragma unroll
        for(int f=0;f<16;f++){
            int idx=(16*f+8*n+row)*40+k+q;
            mma_m16n8k16_f16(C[n][0][f],C[n][1][f],word(a[0][f]),word(a[1][f]),word(a[2][f]),word(a[3][f]),
                                word(w[idx]),word(w[idx+4]),C[n][0][f],C[n][1][f]);
        }
    }
    #pragma unroll
    for(int n=0;n<2;n++)
    #pragma unroll
    for(int r=0;r<2;r++){
        half2 p[16],y[2][2];
        #pragma unroll
        for(int f=0;f<16;f++)p[f]=unpack(C[n][r][f]);
        winv(p,y,bias[n*4+q]);
        #pragma unroll
        for(int i=0;i<2;i++){
            #pragma unroll
            for(int j=0;j<2;j++)o[((y0+2*r+i)*576+x0+j)*8+n*4+q]=y[i][j];
        }
    }
}
} // namespace spmx
int run(int op,void const* const* in,void* out,cudaStream_t s,void* second=nullptr) noexcept {
    if(!in || !out) return 1;
    switch(op){
    case 0:
        weave<<<(E*E*8+255)/256,256,0,s>>>(
            (const float*)in[0],(const h*)in[1],(const h*)in[2],(const float*)in[3],(h*)out);
        break;
    case 1:
        render<<<dim3(N/TW,N/TH),NT,0,s>>>(
            (const float*)in[0],(const h*)in[1],(const int4*)in[2],(float*)out);
        break;
    case 2:
        spmx::detail96<true,true><<<dim3(36,72),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],
            (const h*)in[4],(const h*)in[5],(h*)out,0.125f);
        break;
    case 3:
        spmx::detail72<true,true><<<dim3(36,72),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],
            (const h*)in[4],(const h*)in[5],(h*)out,0.f);
        break;
    case 4:
        spmx::truck<8,3,true><<<dim3(18,36),256,sizeof(spmx::Tile128<8,3>),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 5:
        if(!second)return 1;
        spmx::mix48<true><<<dim3(36,72),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(const h*)in[4],
            (const float*)in[5],(h*)out,(h*)second);
        break;
    case 6:
        spmx::taps<<<dim3(18,18),256,sizeof(spmx::TapTile),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 7:
        spmx::haar32<<<10368,256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 8:
        spmx::stem_gelu<<<2592,256,0,s>>>((const h*)in[0],(h*)out);
        break;
    case 9:
        spmx::stem128<0,false><<<dim3(18,36),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 10:
        spmx::stem128<1,false><<<dim3(18,36),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 11:
        spmx::conv_rms_unpack<true><<<dim3(18,36),256,sizeof(spmx::UnpackTile),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],
            (const h*)in[4],(const h*)in[5],(h*)out);
        break;
    case 12:
        spmx::wfinal<<<1296,128,0,s>>>((const half2*)in[0],(const half2*)in[1],(const half2*)in[2],(half2*)out);
        break;
    case 13:
        spmx::truck<8,3,true,1><<<dim3(18,36),256,sizeof(spmx::Tile128<8,3>),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 14:
        spmx::truck<8,3,true,2><<<dim3(18,36),256,sizeof(spmx::Tile128<8,3>),s>>>(
            (const h*)in[0],nullptr,(const h*)in[1],(const h*)in[2],(h*)out);
        break;
    case 15:
        spmx::truck<8,3,true,0,true><<<dim3(18,36),256,sizeof(spmx::Tile128<8,3>)+180*sizeof(float),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 18:
        spmx::final16<<<1296,128,0,s>>>((const half2*)in[0],(const half2*)in[2],(const half2*)in[1],(half2*)out);
        break;
    case 17:
        spmx::mix48<true,true><<<dim3(36,72),256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(const h*)in[4],
            nullptr,nullptr,(h*)out);
        break;
    case 16:
        spmx::chart_gemm<<<dim3(18,36),256,sizeof(spmx::ChartTile),s>>>(
            (const h*)in[0],(const h*)in[1],(const h*)in[2],(const h*)in[3],(h*)out);
        break;
    case 19:
        spmx::conv_rms_unpack<false,true><<<dim3(18,36),256,sizeof(spmx::UnpackTile),s>>>(
            (const h*)in[0],(const h*)in[0],(const h*)in[1],(const h*)in[2],
            (const h*)in[3],(const h*)in[4],(h*)out);
        break;
    default: return 1;
    }
    return cudaPeekAtLastError()==cudaSuccess?0:1;
}

using namespace nvinfer1;
struct Shape {
    int d[4]{};
    DataType t=DataType::kFLOAT;
    int rank=4;
    bool match(const PluginTensorDesc& v) const noexcept {
        if(v.dims.nbDims!=rank || v.type!=t || v.format!=TensorFormat::kLINEAR) return false;
        for(int i=0;i<rank;i++) if(v.dims.d[i]!=d[i]) return false;
        return true;
    }
};
constexpr Shape
    raw{{2,N,N,32},DataType::kHALF},
    bias{{2,32,0,0},DataType::kFLOAT,2},
    native{{1,N,N,16},DataType::kHALF},
    padded{{1,E,E,64},DataType::kHALF},
    luma{{1,N,N,8},DataType::kHALF},
    commands{{1,N,N,72},DataType::kHALF},
    lr{{1,3,N,N},DataType::kFLOAT},
    sr{{1,3,N*2,N*2},DataType::kFLOAT};
constexpr Shape
    tail32{{1,N,N,32},DataType::kHALF},
    delta128{{1,N/2,N/2,128},DataType::kHALF},
    filter96{{18,96,32,0},DataType::kHALF,3},
    filter72{{18,72,32,0},DataType::kHALF,3},
    bias96{{96,0,0,0},DataType::kHALF,1},
    bias72{{72,0,0,0},DataType::kHALF,1},
    features96{{1,N,N,96},DataType::kHALF};
constexpr Shape
    tile128{{1,288,288,128},DataType::kHALF},
    wx128{{36,128,32,0},DataType::kHALF,3},
    bias128{{128,0,0,0},DataType::kHALF,1};
constexpr Shape wx48{{28,32,16,0},DataType::kHALF,3}, b32{{32,0,0,0},DataType::kHALF,1};
constexpr Shape phasew{{36,64,32,0},DataType::kHALF,3},phaseb{{64,0,0,0},DataType::kHALF,1};
constexpr Shape rgbh{{1,3,N,N},DataType::kHALF},sw80{{23,128,32,0},DataType::kHALF,3};
constexpr Shape chart_e{{32,16,0,0},DataType::kHALF,2};
constexpr Shape wside{{8,128,16,0},DataType::kHALF,3};
constexpr Shape g48{{1,N,N,48},DataType::kHALF}, wwin{{4,4,8,80},DataType::kHALF};
constexpr Shape g80{{1,N,N,80},DataType::kHALF}, w16{{4,4,16,80},DataType::kHALF}, b16{{16,0,0,0},DataType::kHALF,1};
constexpr Shape inv{{1,288,288,1},DataType::kFLOAT};
struct Contract { const char* name; int count; Shape slots[8]; };
constexpr Contract spec[]{
    {"FR312_SpindleSource",4,{lr,raw,native,bias,padded}},
    {"FR312_SpindleOutput",3,{lr,luma,commands,sr}},
    {"FR312_DetailRead",6,{tail32,delta128,native,native,filter96,bias96,features96}},
    {"FR312_InkPrimary",6,{lr,tail32,native,bias,filter72,bias72,commands}},
    {"FR312_Residual128",4,{tile128,tile128,wx128,bias128,tile128}},
    {"FR312_MixAct",6,{tile128,tile128,native,wx48,b32,bias,tail32,tail32}},
    {"FR312_PhaseBar",4,{tile128,tile128,phasew,phaseb,native}},
    {"FR312_Haar32",4,{tail32,native,native,tile128,tile128}},
    {"FR312_StemGelu",1,{native,native}},
    {"FR312_StemRead0",4,{native,rgbh,sw80,bias128,tile128}},
    {"FR312_StemRead1",4,{native,rgbh,sw80,bias128,tile128}},
    {"FR312_SideUnpack",6,{tile128,tile128,wx128,bias128,wside,bias128,tile128}},
    {"FR315_Luma48",3,{g48,tail32,wwin,luma}},
    {"FR312_ResidualRms",4,{tile128,tile128,wx128,bias128,tile128}},
    {"FR312_TailConv",3,{tile128,wx128,bias128,tile128}},
    {"FR316_ScaleConv",4,{inv,tile128,wx128,bias128,tile128}},
    {"FR318_ChartGemm",4,{tile128,native,wside,chart_e,tile128}},
    {"Six_MixAct",5,{tile128,tile128,native,wx48,b32,tail32}},
    {"Six_Final16",3,{g80,w16,b16,native}},
    {"Six_GeluUnpack",5,{tile128,wx128,bias128,wside,bias128,tile128}},
};
class Op final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                 public IPluginV3OneRuntime {
    int id;
    PluginFieldCollection fc_{0,nullptr};
public:
    explicit Op(int op):id(op){}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op(id); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { if(id==6 && cudaFuncSetAttribute(spmx::taps,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(spmx::TapTile))!=cudaSuccess) return nullptr;
        return clone();
    }
    char const* getPluginName() const noexcept override { return spec[id].name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return id==5 ? 2 : 1; }

    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(!in|| !out || no!=getNbOutputs() || ni!=spec[id].count) return 1;
        for(int k=0;k<no;k++)out[k]=spec[id].slots[ni+k].t;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                            DimsExprs* out,int32_t no,IExprBuilder& b) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=getNbOutputs() || ns!=0) return 1;
        for(int j=0;j<no;++j){
            out[j].nbDims=4;
            for(int k=0;k<4;k++)out[j].d[k]=b.constant(spec[id].slots[ni+j].d[k]);
        }
        return 0;
    }
    bool supportsFormatCombination(int32_t p,DynamicPluginTensorDesc const* io,
                                   int32_t ni,int32_t no) noexcept override {
        return io && ni==spec[id].count && no==getNbOutputs() && p>=0 && p<ni+no
            && io[p].desc.type==spec[id].slots[p].t && io[p].desc.format==TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,
                            DynamicPluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=getNbOutputs()) return 1;
        for(int p=0; p<ni; ++p) if(!spec[id].slots[p].match(in[p].desc)) return 1;
        for(int p=0;p<no;p++) if(!spec[id].slots[ni+p].match(out[p].desc)) return 1;
        return 0;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,
                          PluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=getNbOutputs()) return 1;
        for(int p=0;p<ni;++p) if(!spec[id].slots[p].match(in[p])) return 1;
        for(int p=0;p<no;p++) if(!spec[id].slots[ni+p].match(out[p])) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* d,PluginTensorDesc const* od,void const* const* in,
                    void* const* out,void*,cudaStream_t s) noexcept override {
        if(!out || !in || onShapeChange(d,spec[id].count,od,getNbOutputs())) return 1;
        for(int p=0;p<spec[id].count;p++) if(!in[p]) return 1;
        return run(id,in,out[0],s,id==5?out[1]:nullptr);
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fc_;}
};

class Creator final : public IPluginCreatorV3One {
    int id;
    PluginFieldCollection fc_{0,nullptr};
public:
    explicit Creator(int op):id(op){}
    char const* getPluginName() const noexcept override { return spec[id].name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase) noexcept override {
        if(f && f->nbFields) return nullptr;
        return new (std::nothrow) Op(id);
    }
};
} // namespace fl30
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_contour(int32_t& nb) noexcept {
    static fl30::Creator a(0),b(1),d(2),i(3),r(4),m(5),t(6),h(7),g(8),s0(9),s1(10),su(11),wf(12),rr(13),tc(14),sc(15),ch(16),ma(17),fo(18),u(19);
    static nvinfer1::IPluginCreatorInterface* const cs[]{&a,&b,&d,&i,&r,&m,&t,&h,&g,&s0,&s1,&su,&wf,&rr,&tc,&sc,&ch,&ma,&fo,&u};
    nb=20;
    return cs;
}

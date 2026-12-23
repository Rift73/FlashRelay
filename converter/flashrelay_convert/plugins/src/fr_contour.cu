// Native 2x FlashRelay Contour. Explicit static NCHW RGB and NHWC features.
#include "fr_plugin_common.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <new>

// Generated from flashrelay_arch.transport_frame(); omit center row because
// the differences are taken before projection.
__device__ __constant__ float frc_basis[16][16] = {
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
__device__ __constant__ int frc_offsets[16][2] = {
    {-1, -1}, {-1, 0}, {-1, 1}, {0, -1},
    {0, 1},   {1, -1}, {1, 0},  {1, 1},
    {-3, -3}, {-3, 0}, {-3, 3}, {0, -3},
    {0, 3},   {3, -3}, {3, 0},  {3, 3},
};

namespace frc {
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

__global__ void extend(const int4* __restrict__ x,int4* __restrict__ padded){
    constexpr int W=N/2;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(W+2)*(W+2)*16) return;
    int p=i/16;
    int r=bound(p/(W+2)-1,W),c=bound(p%(W+2)-1,W);
    padded[i]=x[(r*W+c)*16+i%16];
}

__device__ __forceinline__ int source(int p){
    return bound(p/E-1,N)*N+bound(p%E-1,N);
}

// Eight lanes per native pixel. Four take eight contiguous context channels,
// two copy full-resolution features, two analyse the signed local cues.
__global__ void weave(const h* __restrict__ context,const h* __restrict__ full,
                      const float* __restrict__ rgb,h* __restrict__ y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=E*E*8) return;
    int p=i>>3,v=i&7, offset=source(p);
    int row=offset/N,col=offset%N;
    int4 value;
    h* dst=reinterpret_cast<h*>(&value);
    if(v<4){
        int cell=(row/2)*(N/2)+(col/2);
        int phase=(row&1)*2+(col&1);
        value=reinterpret_cast<const int4*>(context)[cell*16+phase*4+v];
    }else if(v<6){
        value=reinterpret_cast<const int4*>(full)[offset*2+v-4];
    }else{
        float a[8]={};
        float3 c=rgbfloat(rgb,row,col);
        #pragma unroll
        for(int j=0;j<8;++j){
            float3 z=rgbfloat(rgb,row+frc_offsets[j][0],col+frc_offsets[j][1]);
            #pragma unroll
            for(int k=0;k<8;++k){
                float d=(v==6)? z.x-c.x : (k<4 ? z.y-c.y : z.z-c.z);
                a[k]+=d*(v==6 ? frc_basis[j][k] : frc_basis[j][(k&3)==3 ? 7 : (k&3)]);
            }
        }
        #pragma unroll
        for(int k=0;k<8;++k) dst[k]=__float2half_rn(a[k]);
    }
    reinterpret_cast<int4*>(y)[i]=value;
}
__device__ __forceinline__ float detail(float a,float b){
    return a*(.625f+.375f*erff(a*.70710678118f))*(1.0f+tanhf(b));
}
__global__ void codes(const int4* __restrict__ native,const int4* __restrict__ mix,
                      int4* __restrict__ y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=E*E*8) return;
    int p=i/8,v=i%8;
    int4 r=native[i];
    if(v<4 || v>=6){
        int off=source(p)*12;
        int4 a=mix[off+(v<4?v:v+2)];
        int4 b=mix[off+v+4];
        #pragma unroll
        for(int k=0;k<8;++k){
            float m=detail(__half2float(reinterpret_cast<h*>(&a)[k]),
                           __half2float(reinterpret_cast<h*>(&b)[k]));
            if(v<4) m+=__half2float(reinterpret_cast<h*>(&r)[k]);
            reinterpret_cast<h*>(&r)[k]=__float2half_rn(m);
        }
    }
    y[i]=r;
}

constexpr int TW=16,TH=8,NT=TW*TH;
constexpr int H=TH+6,W=TW+6;
struct __align__(16) Tile { float x[3][H][W]; h q[NT][136]; };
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
                       const int4* __restrict__ x,float* __restrict__ out){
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
    for(int i=tid;i<NT*17;i+=NT){
        int p=i/17,k=i%17;
        reinterpret_cast<int4*>(tile.q[p])[k]=x[((by+p/TW)*N+bx+p%TW)*17+k];
    }
    __syncthreads();

    const h* q=tile.q[tid];
    float Y[18]={},R[16]={},B[16]={};
    const float3 c=read(tile,y,u);
    #pragma unroll
    for(int j=0;j<16;++j){
        float3 a=read(tile,y+frc_offsets[j][0],u+frc_offsets[j][1]);
        #pragma unroll
        for(int k=0;k<16;++k){
            float b=frc_basis[j][k];
            Y[k]+=(a.x-c.x)*b;
            R[k]+=(a.y-c.y)*b;
            B[k]+=(a.z-c.z)*b;
        }
    }
    float h2=0,w2=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int dh=frc_offsets[j][0], dw=frc_offsets[j][1];
        float v=read(tile,y+2*dh,u+2*dw).x-c.x;
        h2+=float(dh)*v;
        w2+=float(dw)*v;
    }
    Y[16]=(5.f*rsqrtf(6.f)*h2-10.f*Y[0]-3.f*sqrtf(10.f)*Y[8])*rsqrtf(35.f);
    Y[17]=(5.f*rsqrtf(6.f)*w2-10.f*Y[1]-3.f*sqrtf(10.f)*Y[9])*rsqrtf(35.f);
    float sy=__half2float(q[68]),sx=__half2float(q[69]);
    float scale=rsqrtf(1+24.f*(sy*sy+sx*sx));
    float dr=(sy*R[0]+sx*R[1])*scale;
    float db=(sy*B[0]+sx*B[1])*scale;
    float ay=sigmoid(__half2float(q[70])),ac=sigmoid(__half2float(q[71]));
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
    for(int k=2;k<18;++k) ey+=Y[k]*Y[k];
    #pragma unroll
    for(int k=2;k<16;++k) ec+=R[k]*R[k]+B[k]*B[k];
    float base_y=sqrtf(1.f+16.f*ey*ey);
    float base_c=sqrtf(1.f+16.f*ec*ec);
    float delta[3][4];
    #pragma unroll
    for(int p=0;p<4;++p){
        float nn=0,mm=0,dy=0,rr=0,bb=0,wr=0,wb=0;
        #pragma unroll
        for(int k=0;k<16;++k){
            float a=__half2float(q[4+16*p+k]);
            nn+=a*a;
            dy+=a*(k<6?1.f:ay)*Y[2+k];
        }
        #pragma unroll
        for(int k=0;k<14;++k){
            float b=__half2float(q[72+14*p+k]);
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
        dy=dy*rsqrtf(base_y+nn*(1.f/12.f))+ramp(Y[0],Y[1],p)+__half2float(q[p]);
        rr+=ac*(wr+boost*(yy*wr-xy*wb));
        bb+=ac*(wb+boost*(xx*wb-xy*wr));
        rr=rr*v+ramp(R[0],R[1],p)+dr;
        bb=bb*v+ramp(B[0],B[1],p)+db;
        float a=__half2float(q[128+2*p]), k=__half2float(q[129+2*p]);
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

int run(int op,void const* const* in,void* out,cudaStream_t s) noexcept {
    if(!in || !out) return 1;
    switch(op){
    case 0:
        extend<<<((N/2+2)*(N/2+2)*16+255)/256,256,0,s>>>(
            (const int4*)in[0],(int4*)out);
        break;
    case 1:
        weave<<<(E*E*8+255)/256,256,0,s>>>(
            (const h*)in[0],(const h*)in[1],(const float*)in[2],(h*)out);
        break;
    case 2:
        codes<<<(E*E*8+255)/256,256,0,s>>>(
            (const int4*)in[0],(const int4*)in[1],(int4*)out);
        break;
    case 3:
        render<<<dim3(N/TW,N/TH),NT,0,s>>>(
            (const float*)in[0],(const int4*)in[1],(float*)out);
        break;
    default: return 1;
    }
    return cudaPeekAtLastError()==cudaSuccess?0:1;
}

#ifdef FRC_PROBE
extern "C" __attribute__((visibility("default"))) int frc_probe(
    int op,const void* a,const void* b,const void* c,void* d,cudaStream_t s) {
    const void* src[]{a,b,c};
    return run(op,src,d,s);
}
#else
using namespace nvinfer1;
struct Shape {
    int d[4];
    DataType t;
    bool match(const PluginTensorDesc& v) const noexcept {
        if(v.dims.nbDims!=4 || v.type!=t || v.format!=TensorFormat::kLINEAR) return false;
        for(int i=0;i<4;i++) if(v.dims.d[i]!=d[i]) return false;
        return true;
    }
};
constexpr Shape 
    feature{{1,288,288,128},DataType::kHALF},
    expanded{{1,290,290,128},DataType::kHALF},
    native{{1,N,N,16},DataType::kHALF},
    padded{{1,E,E,64},DataType::kHALF},
    labels{{1,N,N,96},DataType::kHALF},
    commands{{1,N,N,136},DataType::kHALF},
    lr{{1,3,N,N},DataType::kFLOAT},
    sr{{1,3,N*2,N*2},DataType::kFLOAT};
struct Contract { const char* name; int count; Shape slots[4]; };
constexpr Contract spec[]{
    {"FR_ContourExtend",1,{feature,expanded}},
    {"FR_ContourWeave",3,{feature,native,lr,padded}},
    {"FR_ContourCodes",2,{padded,labels,padded}},
    {"FR_ContourOutput",2,{lr,commands,sr}},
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
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return spec[id].name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(!in|| !out || no!=1 || ni!=spec[id].count) return 1;
        out[0]=spec[id].slots[ni].t;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                            DimsExprs* out,int32_t no,IExprBuilder& b) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=1 || ns!=0) return 1;
        out->nbDims=4;
        for(int k=0;k<4;k++) out->d[k]=b.constant(spec[id].slots[ni].d[k]);
        return 0;
    }
    bool supportsFormatCombination(int32_t p,DynamicPluginTensorDesc const* io,
                                   int32_t ni,int32_t no) noexcept override {
        return io && ni==spec[id].count && no==1 && p>=0 && p<=ni
            && io[p].desc.type==spec[id].slots[p].t && io[p].desc.format==TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,
                            DynamicPluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=1) return 1;
        for(int p=0; p<ni; ++p) if(!spec[id].slots[p].match(in[p].desc)) return 1;
        return spec[id].slots[ni].match(out->desc)?0:1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return 0; }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,
                          PluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=spec[id].count || no!=1) return 1;
        for(int p=0;p<ni;++p) if(!spec[id].slots[p].match(in[p])) return 1;
        return spec[id].slots[ni].match(out[0])?0:1;
    }
    int32_t enqueue(PluginTensorDesc const* d,PluginTensorDesc const* od,void const* const* in,
                    void* const* out,void*,cudaStream_t s) noexcept override {
        if(!out || !in || onShapeChange(d,spec[id].count,od,1)) return 1;
        for(int p=0;p<spec[id].count;p++) if(!in[p]) return 1;
        return run(id,in,out[0],s);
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
#endif
} // namespace frc
#ifndef FRC_PROBE
nvinfer1::IPluginCreatorInterface* const* fr_get_creators_contour(int32_t& nb) noexcept {
    static frc::Creator a(0),b(1),c(2),d(3);
    static nvinfer1::IPluginCreatorInterface* const cs[]{&a,&b,&c,&d};
    nb=4;
    return cs;
}
#endif

// W8 Denoise: the common W8 writers produce unbounded NCHW RGB. Work
// only in local luma until the last store. RGB input and raw prediction
// never alias the output; all scratch space is owned by TensorRT.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <new>

namespace luma_guard {
using namespace nvinfer1;
constexpr int N = 576, M = N * 2, S = N * N;
constexpr int W = 32, H = 8, T = W * H;
static_assert(N % W == 0 && N % (2 * H) == 0);

// Each plane is contiguous. Guide and grid planes never alias across CTA boundaries.
struct Work {
    float h[S], band[S], mean[S], diff[4][S];
    float stats[5][S], variance[S], repeat[21][S];
    float gate[S], grain[S], grid[5][S], clean[M * M];
};

__device__ __forceinline__ float sq(float x) { return x * x; }
template<int D>
__device__ __forceinline__ int mirror(int x) {
    return min(abs(x), 2 * (D - 1) - x);
}
template<int D>
__device__ __forceinline__ float luma(const float* p, int i) {
    return (p[i] * .299f + p[i + D * D] * .587f + p[i + 2 * D * D] * .114f) * 255.f;
}
__device__ __forceinline__ float2 cubic(float a, float b, float c, float d, float e) {
    return make_float2((-9*a + 67*b + 225*c - 27*d) * (1.f/256),
                       (-27*b + 225*c + 67*d - 9*e) * (1.f/256));
}

// Bicubic uses edge replication, while guidance uses REFLECT_101. The
// cubic is linear in RGB, so evaluate it once on the input luma.
__global__ void prepare(const float* in, const float* raw, Work* p) {
    __shared__ float tile[H + 4][W + 4];
    const int x = threadIdx.x, y = threadIdx.y, u = W * blockIdx.x, v = H * blockIdx.y;
    const int X = u+x, Y = v+y, i = Y*N+X;
    for (int j = y*W+x; j < (H+4)*(W+4); j += T) {
        int a = j % (W+4), b = j / (W+4);
        int k = min(N-1, max(0, v+b-2))*N + min(N-1, max(0, u+a-2));
        tile[b][a] = luma<N>(in,k);
    }
    __syncthreads();
    const int xm = X ? x+1 : x+3, xp = X == N-1 ? x+1 : x+3;
    const int ym = Y ? y+1 : y+3, yp = Y == N-1 ? y+1 : y+3;
    const float a = tile[ym][xm],  b = tile[ym][x+2],  c = tile[ym][xp];
    const float d = tile[y+2][xm],e = tile[y+2][x+2],f = tile[y+2][xp];
    const float g = tile[yp][xm],  k = tile[yp][x+2],  l = tile[yp][xp];
    const float dx = ((c-a) + 2*(f-d) + (l-g)) * .125f;
    const float dy = ((g-a) + 2*(k-b) + (l-c)) * .125f;
    const float h = e - ((a+2*b+c) + 2*(d+2*e+f) + (g+2*k+l)) * .0625f;
    p->h[i] = h;
    p->band[i] = h * rsqrtf(1 + h*h / 81.f);
    p->stats[0][i] = dx*dx;
    p->stats[1][i] = dy*dy;
    p->stats[2][i] = dx*dy;
    p->stats[3][i] = h*h;
    float2 r[5];
    #pragma unroll
    for (int j=0; j<5; ++j) {
        const float* row = tile[y+j] + x;
        r[j] = cubic(row[0],row[1],row[2],row[3],row[4]);
    }
    const float2 left = cubic(r[0].x,r[1].x,r[2].x,r[3].x,r[4].x);
    const float2 right = cubic(r[0].y,r[1].y,r[2].y,r[3].y,r[4].y);
    const int j = 2*Y*M + 2*X;
    const float d0 = luma<M>(raw,j)     - left.x;
    const float d1 = luma<M>(raw,j+1)   - right.x;
    const float d2 = luma<M>(raw,j+M)   - left.y;
    const float d3 = luma<M>(raw,j+M+1) - right.y;
    p->diff[0][i]=d0; p->diff[1][i]=d1; p->diff[2][i]=d2; p->diff[3][i]=d3;
    p->mean[i] = (d0+d1+d2+d3)*.25f;
}


// Separable filters. A row of the temporary tile is shared by all
// vertical stencil positions in the block. Nothing is stored out of band.
template<int R, int Step>
__device__ __forceinline__ float blur1(const float* x) {
    float a=x[-Step]+x[Step];
    if constexpr(R==1) return .25f * (2*x[0]+a);
    float b=x[-2*Step]+x[2*Step];
    if constexpr(R==2) return (6*x[0]+4*a+b) * (1.f/16);
    float c=x[-3*Step]+x[3*Step];
    if constexpr(R==3) return (20*x[0]+15*a+6*b+c) * (1.f/64);
    return (70*x[0]+56*a+28*b+8*c+x[-4*Step]+x[4*Step]) * (1.f/256);
}
template<int D,int R,int Step=1>
__device__ __forceinline__ float blur2(const float* src) {
    constexpr int Pad=R*Step, P=W+2*Pad, Rows=H+2*Pad;
    __shared__ float a[Rows][P], b[Rows*W];
    const int x=threadIdx.x, y=threadIdx.y;
    const int u=W*blockIdx.x, v=H*blockIdx.y;
    __syncthreads();
    for(int j=y*W+x; j<Rows*P; j+=T) {
        int xx=j%P, yy=j/P;
        a[yy][xx]=src[mirror<D>(v+yy-Pad)*D+mirror<D>(u+xx-Pad)];
    }
    __syncthreads();
    #pragma unroll
    for(int j=y; j<Rows; j+=H) b[j*W+x]=blur1<R,Step>(a[j]+x+Pad);
    __syncthreads();
    return blur1<R,W*Step>(b+(y+Pad)*W+x);
}

__global__ void carrier(Work* p) {
    const int i=(H*blockIdx.y+threadIdx.y)*N+W*blockIdx.x+threadIdx.x;
    p->stats[4][i] = sq(blur2<N,3,2>(p->h));
    p->variance[i] = blur2<N,2>(p->stats[3]);
}


// A separate z-slice for each direction and for the zero-lag energy.
// Reflect each product's centre *before* looking up its two neighbours:
// diagonals would otherwise swap roles at a mirrored edge.
__global__ void correlation(Work* p) {
    constexpr int B=2*H, R=6, A=R+3, K=2*R+1;
    __shared__ float ink[B+2*A][W+2*A], prod[B+2*R][W+2*R], tmp[B+2*R][W];
    const int x=threadIdx.x,y=threadIdx.y,u=W*blockIdx.x,v=B*blockIdx.y;
    const int s=blockIdx.z, r=s>4?3:2, dir=(s+3)%4;
    int dy=dir==1 ? 0 : r, dx=dir==0 ? 0 : (dir==3 ? -r : r);
    if (s>8) {
        const int a=s<=12?2:3, b=s<=16?1:2;
        dy=(dir&1) ? b : (dir==0?a:-a);
        dx=(dir&1) ? (dir==1?a:-a) : b;
    }
    for (int j=y*W+x;j<(B+2*A)*(W+2*A);j+=T) {
        int a=j%(W+2*A), b=j/(W+2*A);
        ink[b][a]=p->band[mirror<N>(v+b-A)*N+mirror<N>(u+a-A)];
    }
    __syncthreads();
    for (int j=y*W+x;j<(B+2*R)*(W+2*R);j+=T) {
        int a=j%(W+2*R), b=j/(W+2*R);
        int cx=mirror<N>(u+a-R)-u+A, cy=mirror<N>(v+b-R)-v+A;
        float t=ink[cy][cx];
        prod[b][a]=s ? .5f*t*(ink[cy+dy][cx+dx]+ink[cy-dy][cx-dx]) : t*t;
    }
    __syncthreads();
    #pragma unroll
    for(int j=y;j<B+2*R;j+=H) {
        float sum=0;
        #pragma unroll
        for(int a=0;a<K;++a) sum += prod[j][x+a];
        tmp[j][x]=sum/K;
    }
    __syncthreads();
    #pragma unroll
    for(int j=y;j<B;j+=H) {
        float sum=0;
        #pragma unroll
        for(int b=0;b<K;++b) sum += tmp[j+b][x];
        p->repeat[s][(v+j)*N+u+x]=sum/K;
    }
}

__device__ __forceinline__ float density(const float* h) {
    __shared__ float a[H+6][W+6];
    int x=threadIdx.x,y=threadIdx.y,u=W*blockIdx.x,v=H*blockIdx.y;
    for(int j=y*W+x;j<(H+6)*(W+6);j+=T) {
        int xx=j%(W+6),yy=j/(W+6);
        a[yy][xx]=h[mirror<N>(v+yy-3)*N+mirror<N>(u+xx-3)];
    }
    __syncthreads();
    float ab=0, ss=0;
    #pragma unroll
    for(int j=0;j<7;++j) {
        float s=0,q=0;
        #pragma unroll
        for(int k=0;k<7;++k) {
            float f=a[y+j][x+k];
            s += fabsf(f); q += f*f;
        }
        ab += s/7.f; ss += q/7.f;
    }
    return __saturatef((sq(ab/7.f)/(ss/7.f+.05f)-.28f)/.23f);
}


__global__ void guide(Work* p) {
    const int i=(H*blockIdx.y+threadIdx.y)*N+W*blockIdx.x+threadIdx.x;
    const float xx=blur2<N,2>(p->stats[0]), yy=blur2<N,2>(p->stats[1]);
    const float xy=blur2<N,2>(p->stats[2]), power=blur2<N,2>(p->stats[4]);
    const float var=p->variance[i], edge=xx+yy;
    const float dir=(sq(xx-yy)+4*sq(xy))/sq(edge+2.25f);
    const float witness=power/(blur2<N,2>(p->variance)+.18f);
    const float ink=sq(__saturatef((.98f-.96f*witness)/.83f));
    const float den=density(p->h);
    float sum=0;
    #pragma unroll
    for(int k=1;k<=8;++k) sum+=sq(p->repeat[k][i]);
    const float rho=(sum*.125f)/sq(p->repeat[0][i]+.55f);
    const float gate=rsqrtf((1+sq((edge+.06f*var)/290))*(1+.8f*dir));
    p->gate[i]=gate*ink/(1+sq(rho/.115f));
    const float ex=(fmaxf(edge-.5f*var,0.f)+.13f*var)/(25+.12f*var);
    #pragma unroll
    for(int k=9;k<=20;++k) sum+=sq(p->repeat[k][i]);
    const float t=(sum*.05f)/sq(p->repeat[0][i]+.23f)/.012f;
    p->grain[i]=den/((1+sq(ex))*(1+1.35f*dir))/(1+t*t*t);

    const float f=(edge+.05f*var)/145.f;
    const float w=sq(1.f/((1+f*sqrtf(f))*(1+dir)));
    const float dc=blur2<N,1>(p->mean);
    float signal[4], energy=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        signal[j]=p->diff[j][i]-dc;
        energy+=sq(signal[j]);
    }
    const float weight=w*rsqrtf(1+energy*(1.f/256));
    // All 5 original statistic planes have been consumed by this point
    // locally, but neighbouring blocks can still be reading them.
    p->grid[0][i]=weight;
    #pragma unroll
    for(int j=0;j<4;++j) p->grid[j+1][i]=weight*signal[j];
}


// align_corners=False at exactly 2x, including replicated exterior.
__device__ __forceinline__ float up(const float* a,int x,int y) {
    const int x0=x/2,y0=y/2;
    const int x1=min(N-1,max(0,x0+2*(x&1)-1));
    const int y1=min(N-1,max(0,y0+2*(y&1)-1));
    return (3*(3*a[y0*N+x0]+a[y0*N+x1])+(3*a[y1*N+x0]+a[y1*N+x1]))*.0625f;
}

__global__ void subtract_grid(const float* rgb,const float* strength,Work* p) {
    const int x=(W*blockIdx.x+threadIdx.x)*2,y=(H*blockIdx.y+threadIdx.y)*2;
    const float factor=(1+.125f*tanhf(strength[0]))/fmaxf(.1f,blur2<N,4,2>(p->grid[0]));
    #pragma unroll
    for(int j=0;j<4;++j) {
        int u=x+(j&1), v=y+(j>>1), i=v*M+u;
        float est=blur2<N,4,2>(p->grid[j+1]);
        p->clean[i]=luma<M>(rgb,i)-est*factor*up(p->gate,u,v);
    }
}

__global__ void finish(const float* rgb,const float* strength,const Work* p,float* out) {
    const int x=W*blockIdx.x+threadIdx.x, y=H*blockIdx.y+threadIdx.y, i=y*M+x;
    const float grain=up(p->grain,x,y)*(.84f+.16f*tanhf(strength[1]));
    const float a=p->clean[i], b=blur2<M,4>(p->clean);
    const float t=(a+grain*(b-a)-luma<M>(rgb,i))*(1.f/255);
    const float r=rgb[i],g=rgb[i+M*M],z=rgb[i+2*M*M];
    const float mn=fminf(r,fminf(g,z)),mx=fmaxf(r,fmaxf(g,z));
    const float d=(mn>0.f && mx<1.f) ? fmaxf(-mn,fminf(t,1.f-mx)) : 0.f;
    out[i]=r+d; out[i+M*M]=g+d; out[i+2*M*M]=z+d;
}

constexpr char kName[] = "Six_LumaGuard";
constexpr int kInputs = 3;
struct Shape {
    DataType type;
    int d[4];
    int rank = 4;
    bool match(PluginTensorDesc const& x) const noexcept {
        if (x.type != type || x.format != TensorFormat::kLINEAR ||
            x.dims.nbDims != rank) return false;
        for (int k=0;k<rank;++k) if (x.dims.d[k] != d[k]) return false;
        return true;
    }
};
constexpr Shape slots[kInputs+1] = {
    {DataType::kFLOAT,{1,3,N,N}},
    {DataType::kFLOAT,{1,3,M,M}},
    {DataType::kFLOAT,{2,0,0,0},1},
    {DataType::kFLOAT,{1,3,M,M}}
};

class Op final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild,
                 public IPluginV3OneRuntime {
    PluginFieldCollection fc_{0,nullptr};
public:
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Op(); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(!in|| !out || no!=getNbOutputs() || ni!=kInputs) return 1;
        out[0] = DataType::kFLOAT;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
                            DimsExprs* out,int32_t no,IExprBuilder& b) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs() || ns!=0) return 1;
        out[0].nbDims = 4;
        for (int k=0;k<4;++k) out[0].d[k] = b.constant(slots[kInputs].d[k]);
        return 0;
    }
    bool supportsFormatCombination(int32_t p,DynamicPluginTensorDesc const* io,
                                   int32_t ni,int32_t no) noexcept override {
        return io && ni==kInputs && no==getNbOutputs() && p>=0 && p<ni+no
            && io[p].desc.type==slots[p].type && io[p].desc.format==TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,
                            DynamicPluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs()) return 1;
        for(int p=0; p<ni; ++p) if(!slots[p].match(in[p].desc)) return 1;
        return slots[kInputs].match(out[0].desc) ? 0 : 1;
    }
    size_t getWorkspaceSize(DynamicPluginTensorDesc const*,int32_t,
                            DynamicPluginTensorDesc const*,int32_t) const noexcept override { return sizeof(Work); }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,
                          PluginTensorDesc const* out,int32_t no) noexcept override {
        if(!in || !out || ni!=kInputs || no!=getNbOutputs()) return 1;
        for(int p=0;p<ni;++p) if(!slots[p].match(in[p])) return 1;
        return slots[kInputs].match(out[0]) ? 0 : 1;
    }
    int32_t enqueue(PluginTensorDesc const* d,PluginTensorDesc const* od,void const* const* in,
                    void* const* out,void* scratch,cudaStream_t s) noexcept override {
        if(!out || !in || onShapeChange(d,kInputs,od,getNbOutputs())) return 1;
        for(int p=0;p<kInputs;p++) if(!in[p]) return 1;
        if (!out[0] || !scratch) return 1;
        auto* p=static_cast<Work*>(scratch);
        auto* image=static_cast<float const*>(in[0]);
        auto* rgb=static_cast<float const*>(in[1]);
        auto* strength=static_cast<float const*>(in[2]);
        dim3 lr(N/W,N/H), block(W,H);
        prepare<<<lr,block,0,s>>>(image,rgb,p);
        carrier<<<lr,block,0,s>>>(p);
        correlation<<<dim3(N/W,N/(2*H),21),block,0,s>>>(p);
        guide<<<lr,block,0,s>>>(p);
        subtract_grid<<<lr,block,0,s>>>(rgb,strength,p);
        finish<<<dim3(M/W,M/H),block,0,s>>>(rgb,strength,p,static_cast<float*>(out[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {return &fc_;}
};

class Creator final : public IPluginCreatorV3One {
    PluginFieldCollection fc_{0,nullptr};
public:
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase) noexcept override {
        if(f && f->nbFields) return nullptr;
        return new (std::nothrow) Op();
    }
};
} // namespace luma_guard

nvinfer1::IPluginCreatorInterface* const* six_group_luma_guard(int32_t& n) noexcept {
    static luma_guard::Creator creator;
    static nvinfer1::IPluginCreatorInterface* const creators[] = {&creator};
    n=1;
    return creators;
}

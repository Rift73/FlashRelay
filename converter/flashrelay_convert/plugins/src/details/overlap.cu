// 32x32 Q, 48x48 KV. The bias is stored in even/odd pairs.
#define SIX_BIAS_PAIR84
#define SIX_WIDE_TUNE
#define SIX_LINEAR48
#define SIX_PAD_ROWS
#define SIX_CHANNEL_NAMESPACE drft
#include "channel.cuh"
#undef SIX_CHANNEL_NAMESPACE
#include "overlap.cuh"
#include "qkv.cuh"
#include "pre_rgb.cuh"
namespace drft {
__global__ void eca3(float const *pooled,float const* weight,half* gates){
    __shared__ float mu[130];
    unsigned c=threadIdx.x;
    float sum=0;
    #pragma unroll
    for (int i=0;i<27;++i) sum+=pooled[128*i+c];
    mu[c+1]=sum/float(N);
    if(c==0){mu[0]=0;mu[129]=0;}
    __syncthreads();
    float v=mu[c]*weight[0]+mu[c+1]*weight[1]+mu[c+2]*weight[2];
    gates[c]=__float2half_rn(2.f*sigmoid(v));
}
struct Eca {
 static constexpr char const* name="Six_ECA";
 static constexpr int inputs=3, outChannels=128;
 static constexpr size_t bytes=ChannelMerge::bytes;
 static DataType dtype(int i){return i==2?DataType::kFLOAT:DataType::kHALF;}
 static bool shape(int i, Dims const& d){return i==2?(d.nbDims==1&&d.d[0]==3):ChannelMerge::shape(i,d);}
 static int run(void const* const* p,void* out,void* temp,cudaStream_t s){
    float *buf=(float*)temp,*pooled=buf+P*C;
    auto gate=(half*)(pooled+27*C);
    auto x=(half const*)p[0],z=(half const*)p[1];
    pool128<<<P,256,0,s>>>(z,buf);
    reduce128<<<27,256,0,s>>>(buf,pooled);
    eca3<<<1,128,0,s>>>(pooled,(float const*)p[2],gate);
    merge128<<<N/16,256,0,s>>>(x,z,gate,(half*)out);
    return cudaPeekAtLastError()!=cudaSuccess;
 }
};
}

nvinfer1::IPluginCreatorInterface* const* six_group_overlap(int32_t& n) noexcept {
    static drft::Creator<drft::Eca> eca;
    static drft::Creator<drft::Overlap32> oc;
    static drft::Creator<drft::NormQKV> qkv;
    static drft::Creator<drft::Pixel12> pre;
    static nvinfer1::IPluginCreatorInterface* const creators[]{&eca,&oc,&qkv,&pre};
    n = 4;
    return creators;
}

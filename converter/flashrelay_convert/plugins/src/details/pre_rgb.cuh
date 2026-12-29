#pragma once
namespace drft {
namespace oc {
// Residual is 12 channels plus four alignment zeros (raster x4 per colour).
// One warp handles sixteen complete pixels. No PA on the bicubic path.
__global__ __launch_bounds__(128,5)
void pixel12(u32 const* __restrict__ x,u32 const* __restrict__ w,
             u32 const* __restrict__ bias,u32* __restrict__ out) {
    int const lane=threadIdx.x&31,c=lane&3,r=lane>>2;
    int const a=((blockIdx.x*4+(threadIdx.x>>5))*16+r)*8+c;
    uint4 v=make_uint4(x[a],x[a+64],x[a+4],x[a+68]);
    #pragma unroll
    for(int j=0;j<2;j++){
        int const wi=(r+8*j)*8+c;
        Frag f{};
        mma(v,w[wi],w[wi+4],f);
        auto b=f2(bias[4*j+c]);
        auto p=f2(j?v.z:v.x),q=f2(j?v.w:v.y);
        out[a+4*j]=h2(p.x*2.f*sigmoid(f.x+b.x),p.y*2.f*sigmoid(f.y+b.y));
        out[a+4*j+64]=h2(q.x*2.f*sigmoid(f.z+b.x),q.y*2.f*sigmoid(f.w+b.y));
    }
}
}
struct Pixel12 {
    static constexpr char const* name="Six_PreRGB";
    static constexpr int inputs=3,outChannels=16;
    static constexpr size_t bytes=0;
    static DataType dtype(int){return DataType::kHALF;}
    static bool shape(int j,Dims const& d){
        if(j==0)return d.nbDims==4&&d.d[0]==1&&d.d[1]==576&&d.d[2]==576&&d.d[3]==16;
        if(j==1)return d.nbDims==2&&d.d[0]==16&&d.d[1]==16;
        return d.nbDims==1&&d.d[0]==16;
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
        auto u=[=](int i){return static_cast<oc::u32 const*>(p[i]);};
        oc::pixel12<<<576*576/64,128,0,s>>>(u(0),u(1),u(2),static_cast<oc::u32*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};
}

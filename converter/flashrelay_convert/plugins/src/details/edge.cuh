// Adapted from FlashRelay Spindle576/src/fr_spindle.cu: truck (SM120).
// Two non-residual epilogues: FP32 GELU or exact channel partial sums.
namespace edge {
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

// Aligned input patches staged once per group of 32 input channels.
// Weights: G,KY,KX,N,C32. Reference XMMA accumulation and D+B order.
template<int H,int ST>
struct __align__(16) Tile128 {
    static constexpr int M=H*16, A=(H+2)*18;
    union { struct { h patch[2][A][32]; h weights[ST][128][32]; } main;
            h tiles[M][128]; };
    uint4 bias[16];
};
template<int H,int ST,bool SW,bool POOL>
__global__ __launch_bounds__(256,2) void truck(const h * __restrict__ x,float* __restrict__ partial,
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
    float sum[8]={};
    #pragma unroll
    for(int j=0;j<8;j++) {
        int r=t/16+j*16,c=t%16,p=((y0+j)*288+x0+t/16)*16+c;
        uint4 q=*reinterpret_cast<uint4*>(&sm.tiles[r][(c^(r&7))*8]),e=sm.bias[c];
        #pragma unroll
        for(int k=0;k<4;k++) {
            half2 val=__hadd2(((half2*)&q)[k],((half2*)&e)[k]);
            float2 v=__half22float2(val);
            if constexpr(POOL) {
                ((half2*)&q)[k]=val;
                sum[k*2]+=v.x;
                sum[k*2+1]+=v.y;
            } else {
                v.x=0.5f*v.x*(1.f+erff(0.7071067811865475f*v.x));
                v.y=0.5f*v.y*(1.f+erff(0.7071067811865475f*v.y));
                ((half2*)&q)[k]=__floats2half2_rn(v.x,v.y);
            }
        }
        reinterpret_cast<uint4*>(y)[p]=q;
    }
    if constexpr(POOL) {
        __syncthreads();
        auto temp=reinterpret_cast<float4*>(pool);
        #pragma unroll
        for(int k=0;k<2;k++) temp[t*2+k]=make_float4(sum[k*4],sum[k*4+1],sum[k*4+2],sum[k*4+3]);
        __syncthreads();
        if (t<32) {
            float4 a=temp[t];
            #pragma unroll
            for(int j=1;j<16;++j){
                auto z=temp[32*j+t];
                a.x+=z.x;a.y+=z.y;a.z+=z.z;a.w+=z.w;
            }
            reinterpret_cast<float4*>(partial)[(blockIdx.y*18+blockIdx.x)*32+t]=a;
        }
    }
}
}  // namespace edge

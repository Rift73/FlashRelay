// Normal inputs: CUDA's reciprocal refinement + quotient refinement,
// with an explicit cold path for zero, small or extreme values.
__device__ __forceinline__ float div_core(float x,float y){
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    r=__fmaf_rn(r,__fmaf_rn(-y,r,1.f),r);
    float q=__fmul_rn(r,x);
    return __fmaf_rn(r,__fmaf_rn(-y,q,x),q);
}
template<int N> __device__ __forceinline__ void rn_gate(float (&a)[N],float (&b)[N]) {
    float lo=1.f,hi=0.f;
    #pragma unroll
    for(int k=0;k<N;++k){
        float x=a[k],z=b[k];
        a[k]=__fmul_rn(x,z);
        b[k]=__fadd_rn(1.f,__expf(-x));
        lo=fminf(lo,fabsf(a[k]));
        hi=fmaxf(hi,b[k]);
    }
    if(lo>=0x1p-60f && hi<=0x1p40f) {
        #pragma unroll
        for(int k=0;k<N;++k)a[k]=div_core(a[k],b[k]);
    } else {
        #pragma unroll
        for(int k=0;k<N;++k)a[k]=__fdiv_rn(a[k],b[k]);
    }
}

__device__ __forceinline__ void write_sw(int tile, Frag const (&acc)[16],
        uint4 const* bias, uint4* output) {
    int lane = threadIdx.x & 31;
    int row = (threadIdx.x >> 5)*16 + lane/4;
    #pragma unroll
    for(int j=0;j<2;++j){
        int col=j*4+lane%4;
        uint4 bg=bias[tile*16+col], bv=bias[tile*16+col+8];
        uint4 y0,y1;
        float a[16],b[16];
        #pragma unroll
        for(int k=0;k<4;++k){
            auto const& g=acc[j*4+k];
            auto const& v=acc[j*4+8+k];
            auto e=f2(reinterpret_cast<u32 const*>(&bg)[k]);
            auto f=f2(reinterpret_cast<u32 const*>(&bv)[k]);
            a[k*4]=g.x+e.x;a[k*4+1]=g.y+e.y;
            a[k*4+2]=g.z+e.x;a[k*4+3]=g.w+e.y;
            b[k*4]=v.x+f.x;b[k*4+1]=v.y+f.y;
            b[k*4+2]=v.z+f.x;b[k*4+3]=v.w+f.y;
        }
        rn_gate(a,b);
        #pragma unroll
        for(int k=0;k<4;++k) {
            reinterpret_cast<u32*>(&y0)[k]=h2(a[4*k],a[4*k+1]);
            reinterpret_cast<u32*>(&y1)[k]=h2(a[4*k+2],a[4*k+3]);
        }
        int dest=row*32+tile*8+col;
        output[dest]=y0;
        output[dest+8*32]=y1;
    }
}

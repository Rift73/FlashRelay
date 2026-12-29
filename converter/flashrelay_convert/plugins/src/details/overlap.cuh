#pragma once
#include <type_traits>
// Drop-in wide_tiles.cuh for six_ops.cu, after six_base.cuh.
// With SIX_LINEAR48 + SIX_PAD_ROWS, define SIX_PAD_COLS=0 for the row-only path.
#ifndef SIX_PAD_COLS
#define SIX_PAD_COLS 1
#endif
// 32x32 query with a zero-padded 48x48 neighborhood. Online FP32 softmax.
namespace drft {
namespace oc {
template<bool DIRECT> __device__ __forceinline__ float oc_exp(float x){
    if constexpr(!DIRECT) return __expf(x);
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;": "=f"(y):"f"(x*1.4426950408889634f));
    return y;
}
template<int NW=8,int UNROLL=1,int MINCTA=2,bool SWAP=false,bool LINEAR=false,bool DIRECT=false,int PAD=0>
__global__ __launch_bounds__(32*NW,MINCTA)
void overlap32(half const* __restrict__ input,uint2 const* __restrict__ bias,half* __restrict__ dst){
    constexpr int S=32;
    constexpr bool cols=SIX_PAD_COLS && LINEAR && PAD==3 && NW==4 && UNROLL==1;
    // Q occupies K slot 2 until all warps have loaded their Q registers.
    // The first two K/V stages use slots 0 and 1. No extra barrier is needed.
    __shared__ __align__(16) half sk[cols?3:2][64*S],sv[cols?3:2][64*S];
    half* sq;
    if constexpr(cols) sq=sk[2];
    else {
        __shared__ __align__(16) half sq_original[NW*16*S];
        sq=sq_original;
    }
    int const tid=threadIdx.x,warp=tid>>5,lane=tid%32;
    constexpr int PART=64/NW;
    int const bh=blockIdx.x/PART;
    int const head=SWAP?bh/81:bh%4,bw=SWAP?bh%81:bh/4;
    int const base=(blockIdx.x%PART)*(NW*16),qr=base+warp*16;
    int const y0=bw/9*32,x0=bw%9*32;
    int const j=tid%4*8,r=tid/4,sh=r*S+(j^((r>>1)&3)*8);
    static_assert(!PAD||LINEAR);
    int const begin=(PAD&1)&&y0==0?384:0;
    int const end=(PAD&2)&&y0==256?1920:2304;
    auto prefetch=[&](int step,int slot,bool rim){
        #pragma unroll
        for(int u=0;u<64;u+=NW*8) {
            int const t=step+r+u,ky=y0-8+t/48,kx=x0-8+t%48;
            bool const ok=cols ? (!rim || (unsigned)kx<288u)
                               : ((unsigned)ky<288u && (unsigned)kx<288u);
            // 3*64 == 4*48. On the rim, initialize padding to +0 exactly
            // once per slot. Every later visit has the same padded octets.
            if(!cols || ok || step<begin+192) {
                int const idx=ok?(ky*288+kx)*384+128+head*32+j:0;
                fetch(sk[slot]+sh+u*S,input+idx,ok?16:0);
                fetch(sv[slot]+sh+u*S,input+idx+128,ok?16:0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    #pragma unroll
    for(int i=0;i<NW*16;i+=NW*8){
        int const t=base+r+i;
        int const idx=((y0+t/32)*288+x0+t%32)*384+head*32+j;
        fetch(sq+i*S+sh,input+idx,16);
    }
    prefetch(begin,0,true);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int off=(lane&15)*S+((lane>>4)^((lane>>1)&3))*8;
    const int off2=off^16;
    const uint4 q0=load4(sq+warp*16*S+off),q1=load4(sq+warp*16*S+off2);
    Frag acc[4]={};
    float m0=-1.e30f,m1=-1.e30f,s0=0,s1=0;
    constexpr float scale=0.1767766952966369f;
    auto zero_steps=[&](int start, bool tail) {
        // Preserve the 64-key order and lane-wise sums. A padded token has
        // QK=0 (its score is just its bias), value=0, but nonzero mass.
        #pragma unroll 1
        for (int st=start;st<start+384;st+=64){
            Frag z[8];
            float a0=m0,a1=m1;
            #pragma unroll
            for(int u=0;u<8;++u){
                int idx=(((head*2+((qr%32)>>4))*79+31-qr/32)*6+st/8+u)*32+lane;
                auto b=bias[(idx&~63)+2*lane+((idx>>5)&1)]; float2 a=f2(b.x),d=f2(b.y);
                z[u].x=a.x;z[u].y=a.y;z[u].z=d.x;z[u].w=d.y;
                a0=fmaxf(a0,fmaxf(a.x,a.y));a1=fmaxf(a1,fmaxf(d.x,d.y));
            }
            a0=max4(a0);a1=max4(a1);
            float r0=oc_exp<DIRECT>(m0-a0),r1=oc_exp<DIRECT>(m1-a1);
            s0*=r0;s1*=r1;m0=a0;m1=a1;
            if(tail){
                #pragma unroll
                for(auto& v:acc){v.x*=r0;v.y*=r0;v.z*=r1;v.w*=r1;}
            }
            #pragma unroll
            for(int i=0;i<8;i+=2){
                auto& a=z[i];auto& d=z[i+1];
                s0+=(oc_exp<DIRECT>(a.x-m0)+oc_exp<DIRECT>(a.y-m0))+
                    (oc_exp<DIRECT>(d.x-m0)+oc_exp<DIRECT>(d.y-m0));
                s1+=(oc_exp<DIRECT>(a.z-m1)+oc_exp<DIRECT>(a.w-m1))+
                    (oc_exp<DIRECT>(d.z-m1)+oc_exp<DIRECT>(d.w-m1));
            }
        }
    };
    if(begin)zero_steps(0,false);
    // Specialize only the live-row loop. The dispatch is CTA-uniform.
    auto live_rows=[&](auto side_tag) {
        constexpr int side=decltype(side_tag)::value;
        int phase=0;
        #pragma unroll UNROLL
        for(int step=begin;step<end;step+=64){
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            int const slot=side ? phase : ((step/64)&1);
            int const next=side ? (slot==2?0:slot+1) : (slot^1);
            if(step+64<end) prefetch(step+64,next,side!=0);
            phase=next;
            const half* k=&sk[slot][0];
            const half* v=&sv[slot][0];
            Frag scores[8]={};
            #pragma unroll
            for(int t=0;t<4;++t){
                auto keys=k+16*t*S;
                uint4 a=load4(keys+off),d=load4(keys+off2);
                if constexpr(side==0) {
                    mma(q0,a.x,a.z,scores[2*t]); mma(q0,a.y,a.w,scores[2*t+1]);
                    mma(q1,d.x,d.z,scores[2*t]); mma(q1,d.y,d.w,scores[2*t+1]);
                } else {
                    // Group t starts at horizontal 16-key group (slot+t)%3.
                    // Left skips its first K8 at group 0, right its second
                    // K8 at group 2. The paired half is ALWAYS valid.
                    if(side>0 || slot!=(3-t)%3) {
                        mma(q0,a.x,a.z,scores[2*t]);
                        mma(q1,d.x,d.z,scores[2*t]);
                    }
                    if(side<0 || slot!=(5-t)%3) {
                        mma(q0,a.y,a.w,scores[2*t+1]);
                        mma(q1,d.y,d.w,scores[2*t+1]);
                    }
                }
            }
            float a0=m0,a1=m1;
            #pragma unroll
            for(int pu=0;pu<4;++pu){
                int const col8=step/8+pu*2;
                int const idx=LINEAR?
                    (((head*2+((qr%32)>>4))*79+31-qr/32)*6+col8)*32+lane:
                    ((head*79+(col8/6-qr/32+31))*8+(col8%6+2-(qr%32)/8))*32+lane;
                uint4 bv=reinterpret_cast<uint4 const*>(bias)[((idx>>6)<<5)+lane];
                #pragma unroll
                for(int du=0;du<2;++du){
                const int u=2*pu+du;
                uint2 val=du?make_uint2(bv.z,bv.w):make_uint2(bv.x,bv.y);
                float2 t=f2(val.x),d=f2(val.y);
                auto& z=scores[u];
                z.x=fmaf(z.x,scale,t.x);z.y=fmaf(z.y,scale,t.y);
                z.z=fmaf(z.z,scale,d.x);z.w=fmaf(z.w,scale,d.y);
                a0=fmaxf(a0,fmaxf(z.x,z.y)); a1=fmaxf(a1,fmaxf(z.z,z.w));
                }
            }
            a0=max4(a0);a1=max4(a1);
            float r0=oc_exp<DIRECT>(m0-a0),r1=oc_exp<DIRECT>(m1-a1);
            m0=a0;m1=a1;
            s0*=r0; s1*=r1;
            #pragma unroll
            for(auto& z:acc){
                z.x*=r0;z.y*=r0;z.z*=r1;z.w*=r1;
            }
            #pragma unroll
            for(int u=0;u<8;u+=2){
                auto& a=scores[u];auto& d=scores[u+1];
                a.x=oc_exp<DIRECT>(a.x-m0);a.y=oc_exp<DIRECT>(a.y-m0);a.z=oc_exp<DIRECT>(a.z-m1);a.w=oc_exp<DIRECT>(a.w-m1);
                d.x=oc_exp<DIRECT>(d.x-m0);d.y=oc_exp<DIRECT>(d.y-m0);d.z=oc_exp<DIRECT>(d.z-m1);d.w=oc_exp<DIRECT>(d.w-m1);
                s0+=(a.x+a.y)+(d.x+d.y);s1+=(a.z+a.w)+(d.z+d.w);
                uint4 pr=make_uint4(h2(a.x,a.y),h2(a.z,a.w),h2(d.x,d.y),h2(d.z,d.w));
                #pragma unroll
                for(int j=0;j<2;j++){
                    auto w=trans4(v+16*(u/2)*S+(j?off2:off));
                    mma(pr,w.x,w.y,acc[2*j]);
                    mma(pr,w.z,w.w,acc[2*j+1]);
                }
            }
        }
    };
    if constexpr(cols) {
        if(x0==0)         live_rows(std::integral_constant<int,-1>{});
        else if(x0==256)  live_rows(std::integral_constant<int, 1>{});
        else              live_rows(std::integral_constant<int, 0>{});
    } else {
        live_rows(std::integral_constant<int,0>{});
    }
    if(end!=2304)zero_steps(1920,true);
    float s=1.f/sum4(s0), t=1.f/sum4(s1);
    const int row=(y0+qr/32)*288+x0+qr%32+lane/4;
    #pragma unroll
    for(int i=0;i<4;++i){
        auto p=reinterpret_cast<u32*>(dst+row*128+head*32+i*8)+(lane%4);
        p[0]=h2(acc[i].x*s,acc[i].y*s);
        p[8*128/2]=h2(acc[i].z*t,acc[i].w*t);
    }
}
}
struct Overlap32: Overlap {
#if defined(SIX_LINEAR48)
    static constexpr bool linear=true;
#else
    static constexpr bool linear=false;
#endif
    static constexpr char const* name="Six_Overlap32Pair";
    static bool shape(int j,Dims const& d){
        if(!j)return Overlap::shape(0,d);
        return d.nbDims==4 && d.d[0]==4 && d.d[1]==(linear?158:79) && d.d[2]==(linear?6:8) && d.d[3]==128;
    }
    static int run(void const* const* p,void* out,void*,cudaStream_t s){
#ifdef SIX_PAD_ROWS
        constexpr int pad=3;
#else
        constexpr int pad=0;
#endif
        oc::overlap32<4,1,4,true,linear,linear,pad><<<9*9*4*16,128,0,s>>>(static_cast<half const*>(p[0]),
                     static_cast<uint2 const*>(p[1]),static_cast<half*>(out));
        return cudaPeekAtLastError()!=cudaSuccess;
    }
};
}

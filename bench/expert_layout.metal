// Benchmark only. Stock calls Splash's column primitive. Alternate weight
// layouts change the metadata and payload addresses, leaving the multiply
// order, gate handoff and bfloat conversions fixed.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/softcapped_swiglu.h"

template<uint Layout>
inline void eval_pair(device uint *data, device uint *out, device bfloat *input,
                      uint layer,uint t,uint lane,uint up,threadgroup half2 *table,
                      threadgroup bfloat *gate) {
    using F=FmtAF4G64;
    constexpr uint slots=64, slab=slots*512*2048/8, meta=slots*512*32;
    uint expert=(17*(t/16)+layer*11)%slots, tile=expert*16+t%16;
    uint rows=1+((t/16)&1);
    device bfloat *x=input+(t/16)*4096;
    float totals[2]={0.0f,0.0f};
    if constexpr(Layout==0) {
        auto weights=reinterpret_cast<device uchar*>(data+up*slab);
        auto coeff=reinterpret_cast<device uchar*>(data+2*slab+up*meta);
        column_dot_rows<F,2>([&](uint r){return x+r*2048;},rows,2048,weights,
                              coeff,coeff,tile*32+lane,0,64,table,totals);
    } else {
        const auto get_w=[&](uint g){
            uint offset=Layout==1 ? up*slab+((tile*64+g)*32+lane)*4 :
               ((tile*32+g/2)*2+up)*288+((g%2)*32+lane)*4;
            auto addr=reinterpret_cast<device uchar*>(data+offset);
            return F::load(addr,addr);
        };
        const auto get_m=[&](uint u){
            uint offset=Layout==1 ? 2*slab+up*meta+(tile*32+u)*32+lane :
                ((tile*32+u)*2+up)*288+256+lane;
            return F::loadMeta(reinterpret_cast<device uchar*>(data+offset));
        };
        auto q=get_w(0);
        auto coeff=get_m(0);
        for(uint g=0;g<64;++g) {
            half4 values[8];
            dequant32_chunks<F>(q,coeff,ushort(g%2),table,
              [&](ushort c,half4 lo,half4 hi) __attribute__((always_inline)) {
                values[c]=lo;
                values[c+4]=hi;
              });
            if(g+1<64){
                q=get_w(g+1);
                if(g%2)coeff=get_m((g+1)/2);
            }
#pragma unroll
            for(ushort r=0;r<2;++r){
                if(r>=rows)break;
                device uint4 *p=reinterpret_cast<device uint4*>(x+r*2048+g*32);
                float sum=0;
#pragma unroll
                for(ushort i=0;i<8;++i){
                    uint4 a=p[i/2];
                    float4 v=float4(as_type<bfloat4>(i%2?a.zw:a.xy));
                    float4 w=float4(values[i]);
                    sum=sum+w.x*v.x;
                    sum=sum+w.y*v.y;
                    sum=sum+w.z*v.z;
                    sum=sum+w.w*v.w;
                }
                totals[r]+=sum;
            }
        }
    }
    if(!up)for(uint r=0;r<rows;++r)gate[r*32+lane]=bfloat(totals[r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(up){
        for(uint r=0;r<2;++r){
            uint idx=t*64+r*32+lane;
            out[idx]=(r>=rows)?0xfeedu:as_type<ushort>(bfloat(MoeSiluGate::value(
                float(bfloat(totals[r])),float(gate[r*32+lane]))));
        }
    }
}

#define GATE_BENCH(name,layout) \
kernel void name(device uint *data [[buffer(0)]], device uint *out [[buffer(1)]], \
                 constant uint &layer [[buffer(2)]],device bfloat *input [[buffer(3)]], \
                 uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]], \
                 uint up [[simdgroup_index_in_threadgroup]]) { \
    threadgroup bfloat gate[64];threadgroup half2 table[kQuantPairTableEntries]; \
    eval_pair<layout>(data,out,input,layer,t,lane,up,table,gate); \
}
GATE_BENCH(stock,0)
GATE_BENCH(narrow,1)
GATE_BENCH(interleaved,2)

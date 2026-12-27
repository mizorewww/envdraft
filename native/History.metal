
// Five layers, two heads. The archive stores both K and V row-major. The
// read-only real ring and the scratch ring use Splash's transposed V layout.
struct EnvHistoryParams {
    uint position, stride, cap;
    uint available[128];
    uint blocks;
};
struct EnvHistoryMap {
    uint end;
    uint blocks[503];
    uint count;
};

// Copy only positions committed before this decode. No live state is mutated.
kernel void env_history_store(device ushort *archive [[buffer(0)]],
                              constant uint &begin [[buffer(1)]],
                              constant ulong *buffers [[buffer(2)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              uint d [[thread_index_in_threadgroup]]) {
    const uint h = g.y % 2, base = g.y - h;
    const uint pos = begin + g.x, slot = pos & 2047;
    auto k = reinterpret_cast<device const ushort *>(buffers[base]);
    auto v = reinterpret_cast<device const ushort *>(buffers[base+1]);
    const uint a = (g.y*16384u + pos)*256;
    archive[a+d] = k[(h*2048 + slot)*128 + d];
    archive[a+128+d] = v[(h*128+d)*2048 + slot];
}

// The old history was already rotated to its virtual positions. Advancing
// those absolute positions drops the oldest slots without another rotation.
kernel void env_history_append(device const uint *retained [[buffer(0)]],
                               device ushort *packed [[buffer(1)]],
                               constant uint &position [[buffer(2)]],
                               constant ulong *buffers [[buffer(3)]],
                               uint2 g [[threadgroup_position_in_grid]],
                               uint d [[thread_index_in_threadgroup]]) {
    if (g.x >= popcount(retained[0])) return;
    const uint h=g.y%2, base=g.y-h, slot=(position+g.x)&2047;
    const uint key=(h*2048+slot)*128+d, val=(h*128+d)*2048+slot;
    packed[base*2048*256+key]=reinterpret_cast<device const ushort *>(buffers[base])[key];
    packed[(base+1)*2048*256+val]=reinterpret_cast<device const ushort *>(buffers[base+1])[val];
}

// Exact radix threshold. Contiguous thread ranges make the second pass a
// stable compaction by absolute position, with earlier positions winning ties.
kernel void env_history_select(device const float *scores [[buffer(0)]],
                               device const uint *retained [[buffer(1)]],
                               device EnvHistoryMap &out [[buffer(2)]],
                               constant EnvHistoryParams &p [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint bits = retained[0];
    const uint end = p.position + popcount(bits);
    if (tid == 0) { out.end = 0; out.count = 0; }
    if (!bits || (31-clz(bits)) >= p.cap || end < 2048 || end > 16384) return;
    if (!p.blocks || p.blocks > 503) return;
    const uint cutoff = (end - (2047 - 4*p.blocks))/4;
    if (cutoff > p.stride) return;
    const uint row = 31-clz(bits);
    uint keys[16];
    for (uint j=0; j<16; ++j) {
        uint b=16*tid+j;
        keys[j]=0;
        if (b<cutoff && ((p.available[b/32]>>(b%32))&1)) {
            float s=scores[row*p.stride+b];
            uint u=as_type<uint>(s);
            if (!(u&0x7fffffffu)) u=0;
            if ((u&0x7f800000u)!=0x7f800000u)
                keys[j]=(u>>31) ? ~u : u|0x80000000u;
        }
    }
    threadgroup atomic_uint histogram[256];
    threadgroup uint prefix[256];
    threadgroup uint threshold, rank;
    if (tid==0) { threshold=0; rank=p.blocks; }
    uint mask=0;
    for (int shift=24; shift>=0; shift-=8) {
        atomic_store_explicit(histogram+tid,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint want=threshold;
        for (uint j=0; j<16; ++j)
            if (keys[j] && (keys[j]&mask)==want)
                atomic_fetch_add_explicit(histogram+((keys[j]>>shift)&255),1,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid==0) {
            for (int i=255; i>=0; --i) {
                const uint n=atomic_load_explicit(histogram+i,memory_order_relaxed);
                if (rank<=n) { threshold |= uint(i)<<shift; break; }
                rank-=n;
            }
        }
        mask |= 255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint cut=threshold;
    uint tally=0;
    for (uint j=0; j<16; ++j)
        tally += keys[j]>cut ? 1 : (keys[j]==cut && cut ? 65536 : 0);
    prefix[tid]=tally;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid==0) {
        uint before=0;
        for (uint i=0; i<256; ++i) {
            const uint n=prefix[i];
            prefix[i]=before;
            before+=n;
        }
        if ((before&65535u)+min(before>>16,rank)==p.blocks && cut) {
            out.end=end;
            out.count=p.blocks;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx=(prefix[tid]&65535u)+min(prefix[tid]>>16,rank);
    uint tied=prefix[tid]>>16;
    for (uint j=0; j<16; ++j) {
        const bool take=keys[j]>cut || (keys[j]==cut && tied<rank);
        tied+=keys[j]==cut;
        if (take && idx<p.blocks) out.blocks[idx++]=16*tid+j;
    }
}

// Transport each old key by the *difference* in RoPE position. Recent
// positions are copied bit for bit. An invalid selection copies the real ring.
kernel void env_history_pack(device const ushort *archive [[buffer(0)]],
                             device const EnvHistoryMap &map [[buffer(1)]],
                             device ushort *packed [[buffer(2)]],
                             constant ulong *buffers [[buffer(3)]],
                             uint3 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint i=g.x*16+(tid/8);
    const uint f=g.y*32+(tid%8)*4;
    const uint head=g.z, h=head%2, base=head-h;
    const uint end=map.end;
    const uint pos=end ? end-2047+i : i, slot=pos&2047;
    const bool old=end && i<4*map.count;
    const uint src=old ? map.blocks[i/4]*4+i%4 : pos;
    const uint k0=(h*2048+slot)*128;
    const uint a=(head*16384+src)*256;
    const auto k=old ? archive+a : reinterpret_cast<device const ushort *>(buffers[base])+k0;
    const auto v=reinterpret_cast<device const ushort *>(buffers[base+1]);
    auto dest=packed+base*(2048u*256u);
    auto dv=dest+2048u*256u;
#pragma unroll
    for (uint j=0;j<4;++j) {
        const uint d=f+j;
        ushort x=k[d], y=k[d+64];
        if (old && src!=pos) {
            float angle=float(pos-src)*exp(-16.11809565095832f*float(d)*(1.0f/64));
            float c, s=sincos(angle,c);
            float l=float(as_type<bfloat>(x)), r=float(as_type<bfloat>(y));
            x=as_type<ushort>(bfloat(l*c-r*s));
            y=as_type<ushort>(bfloat(l*s+r*c));
        }
        dest[k0+d]=x;
        dest[k0+d+64]=y;
        const uint off=(h*128+d)*2048+slot;
        dv[off]=old ? archive[a+128+d] : v[off];
        dv[off+64*2048]=old ? archive[a+192+d] : v[off+64*2048];
    }
}

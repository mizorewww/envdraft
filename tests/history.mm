// Original Splash ring layout, non-contiguous history and equal-score ties.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef TEST_CHAIN32
#include "model/History.hpp"
#else
#include "../native/History.hpp"
#endif
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

static void continuity() {
  envdraft::History hist;
  std::vector<uint32_t> t(5100);
  std::iota(t.begin(),t.end(),1);
  assert(hist.prepare(t,1,0,true)==3053);
  assert(!hist.valid[0] && hist.valid[3053]);
  hist.pending=false;
  t.resize(5111);
  assert(hist.prepare(t,1,0,false)==5100);
  hist.pending=false;
  t.resize(6800);
  assert(hist.prepare(t,2,5100,true)==5100);
  assert(hist.valid[3053]);
  hist.pending=false;
  t[3333]++;
  assert(hist.prepare(t,3,5100,true)==4753);
  assert(!hist.valid[3333] && hist.valid[3332]);
  // Uncompleted GPU work must not be reused.
  assert(hist.prepare(t,3,0,false)==4753);
  assert(!hist.valid[3332]);
  auto advance=[&](uint32_t n,bool replace) {
    hist.scheduled=true;
    hist.replacing=replace;
    t.resize(t.size()+n);
    hist.commit(3,t.size(),n);
    hist.prepare(t,3,0,false);
  };
  advance(8,true);
  assert(hist.append(64) && !hist.append(0));
  advance(16,false);
  assert(hist.append(64) && !hist.append(16));
#ifdef TEST_CHAIN32
  assert(envdraft::archive32());
  advance(32,false);
  assert(hist.append(64) && !hist.append(32));
  const auto oldest=hist.tokens.size()-2047;
  hist.commit(3,t.size()+32,32);
  t.resize(t.size()+32);
  assert(hist.prepare(t,3,0,false)==t.size()-32);
  assert(!hist.append(128) && hist.valid[oldest]);
#endif
  hist.invalidate();
  assert(!hist.append(64));
  advance(7,true);
  hist.commit(3,t.size()+4,4); // no tail scheduled
  t.resize(t.size()+4);
  hist.prepare(t,3,0,false);
  assert(!hist.append(64));
  advance(8,true);
  hist.replacing=hist.scheduled=true;
  hist.commit(3,t.size()+5,4); // failed commit
  assert(!hist.append(64));
  advance(1,true);
  assert(hist.append(64));
  advance(14,false);
  advance(12,false);
  advance(2,false);
  advance(3,false);
  assert(hist.append(128,true)); // 31 tokens, still in cooldown
  advance(1,false);
  assert(!hist.append(128,true) && hist.append(128,false));
  advance(4,false);
  assert(hist.append(128,true));
  advance(1,false);
  assert(hist.append(128,true));
  advance(3,false);
  assert(!hist.append(128,true));
  advance(2,true);
  assert(hist.shortSteps==0 && hist.append(128,true));
#ifdef TEST_CHAIN32
  for(int i=0;i<3;i++) advance(14,false);
  advance(1,false);
  advance(2,false);
  assert(hist.deficit==7 && hist.append(128,false,true)); // only 45 tokens
  advance(3,false);
  assert(!hist.append(128,false,true) && hist.append(128,false,false));
  advance(16,false);
  assert(hist.deficit==0 && hist.append(128,false,true));
  for(int i=0;i<5;i++) advance(1,false);
  assert(hist.deficit==12 && !hist.append(128,false,true));
  advance(3,true);
  assert(hist.deficit==0 && hist.append(128,false,true));
#endif
  advance(2,false);
  hist.prepare(t,4,t.size(),true);
  assert(!hist.append(64) && hist.shortSteps==0);
#ifdef TEST_CHAIN32
  assert(hist.deficit==0);
#endif
}

static float decode(uint16_t b) {return std::bit_cast<float>(uint32_t(b)<<16);}
static uint16_t encode(float f) {return uint16_t(std::bit_cast<uint32_t>(f)>>16);}

int main(int argc,char **argv) {
 @autoreleasepool {
  if (argc!=2) return 2;
  continuity();
  auto device=MTLCreateSystemDefaultDevice();
  auto queue=[device newCommandQueue];
  NSError *error=nil;
  auto lib=[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
  if (!lib) {NSLog(@"%@",error); return 2;}
  auto pipeline=[&](NSString *name) {
    auto fn=[lib newFunctionWithName:name];
    NSError *err=nil;
    auto p=[device newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {NSLog(@"%@",err); std::abort();}
    return p;
  };
  auto save=pipeline(@"env_history_store"),select=pipeline(@"env_history_select"),pack=pipeline(@"env_history_pack");
  auto append=pipeline(@"env_history_append");
  auto alloc=[&](size_t n) {
    auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
    assert(b); return b;
  };
  auto archive=alloc(16384*5120),dst=alloc(2048*5120),ring=alloc(2048*5120);
  auto scores=alloc(32*4096*4), bits=alloc(4), indices=alloc((envdraft::HistoryParams::maxBlocks+2)*4);
  auto *s=static_cast<float *>(scores.contents);
  auto *a=static_cast<uint16_t *>(archive.contents);
  auto *r=static_cast<uint16_t *>(ring.contents);
  auto *o=static_cast<uint16_t *>(dst.contents);
  auto *m=static_cast<uint32_t *>(indices.contents);
  uint64_t addr[10];
  for (uint32_t i=0;i<10;++i) addr[i]=ring.gpuAddress+i*2048*256*2;
  std::mt19937 rng(318);
  for (size_t i=0;i<ring.length/2;++i) r[i]=encode((int(rng()%2001)-1000)/512.f);
  for (size_t i=0;i<archive.length/2;++i) a[i]=encode((int(rng()%2001)-1000)/512.f);
  double ns=0;
  size_t ok=0, rotated=0;
  float worst=0;
  for (uint32_t rep=0;rep<48;++rep) {
    envdraft::HistoryParams p{};
    constexpr uint32_t sizes[] = {383,127,255,319,447,479,503,1};
    p.blocks=sizes[(rep+rep/8)%8];
    const uint32_t oldRows=4*p.blocks;
    p.cap=8u << (rep%3);
    p.stride=4096;
    p.position=rep==2?16352:2600+rng()%13700;
    const uint32_t mask=rep==2?~0u:(rng() & (~0u>>(32-p.cap)))|1;
    *static_cast<uint32_t *>(bits.contents)=mask;
    const auto end=p.position+std::popcount(mask);
    const auto row=std::bit_width(mask)-1;
    const uint32_t begin=p.position-2047;
    std::vector<uint32_t> ref;
    for (uint32_t j=0;j<(end-p.recent())/4;++j) {
      const bool exists=rep%3!=0 || rng()%5!=0 || j<500;
      if (!exists) continue;
      p.available[j/32]|=1u<<(j%32);
      s[row*4096+j]=rep%4==0?0.0f:float(int(rng()%(rep%4==1?9:100000))-4);
      ref.push_back(j);
    }
    std::stable_sort(ref.begin(),ref.end(),[&](auto i,auto j){return s[row*4096+i]>s[row*4096+j];});
    assert(ref.size()>=p.blocks);
    ref.resize(p.blocks);
    std::sort(ref.begin(),ref.end());
    auto cmd=[queue commandBuffer];
    auto e=[cmd computeCommandEncoder];
    [e useResource:ring usage:MTLResourceUsageRead];
    [e setComputePipelineState:save];
    [e setBuffer:archive offset:0 atIndex:0];
    [e setBytes:&begin length:4 atIndex:1];
    [e setBytes:addr length:sizeof(addr) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(2047,10,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    for (uint step=0;step<5;++step) {
      [e setComputePipelineState:select];
      [e setBuffer:scores offset:0 atIndex:0];
      [e setBuffer:bits offset:0 atIndex:1];
      [e setBuffer:indices offset:0 atIndex:2];
      [e setBytes:&p length:sizeof(p) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      [e setComputePipelineState:pack];
      [e setBuffer:archive offset:0 atIndex:0];
      [e setBuffer:indices offset:0 atIndex:1];
      [e setBuffer:dst offset:0 atIndex:2];
      [e setBytes:addr length:sizeof(addr) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(128,2,10) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [e endEncoding];
    [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) {NSLog(@"%@",cmd.error);return 1;}
    if (rep>=3) ns+=(cmd.GPUEndTime-cmd.GPUStartTime)*1e9;
    if (m[0]!=end || m[1+envdraft::HistoryParams::maxBlocks]!=p.blocks ||
        !std::equal(ref.begin(),ref.end(),m+1)) {
      std::fprintf(stderr,"selection mismatch at trial %u (%u vs %u)\n",rep,m[0],end);
      return 1;
    }
    for (uint n=0;n<4096;++n) {
      uint head=rng()%10, h=head%2, base=(head-h)*2048*256, i=rng()%2047, d=rng()%64;
      uint t=end-2047+i, slot=t%2048, src=i<oldRows?ref[i/4]*4+i%4:t;
      uint k=(h*2048+slot)*128+d, v=(h*128+d)*2048+slot;
      uint x=(head*16384+src)*256;
      if (i<oldRows && src>=begin) {
        assert(a[x+d]==r[base+(h*2048+src%2048)*128+d]);
        assert(a[x+128+d]==r[base+2048*256+(h*128+d)*2048+src%2048]);
      }
      assert(o[base+2048*256+v]==(i<oldRows?a[x+128+d]:r[base+2048*256+v]));
      if (i>=oldRows) {
        assert(o[base+k]==r[base+k] && o[base+k+64]==r[base+k+64]);
      } else {
        float l=decode(a[x+d]),b=decode(a[x+d+64]);
        float phase=(t-src)*std::exp(-16.11809565095832f*d/64.f);
        float e0=std::abs(decode(o[base+k])-(l*std::cos(phase)-b*std::sin(phase)));
        float e1=std::abs(decode(o[base+k+64])-(l*std::sin(phase)+b*std::cos(phase)));
        assert(std::isfinite(e0+e1) && std::max(e0,e1)<0.02f);
        worst=std::max({worst,e0,e1});
        ++rotated;
      }
      ++ok;
    }
    const uint32_t pos=rep<16 ? 4095-rep : end;
    const uint32_t next=rep<16 ? ~0u : mask;
    *static_cast<uint32_t *>(bits.contents)=next;
    std::vector<uint16_t> expected(o,o+dst.length/2);
    for (uint32_t n=0;n<uint32_t(std::popcount(next));++n) {
      const uint32_t slot=(pos+n)&2047;
      for (uint32_t head=0;head<10;++head) {
        const uint32_t h=head%2, base=(head-h)*2048*256;
        for (uint32_t d=0;d<128;++d) {
          auto k=base+(h*2048+slot)*128+d, v=base+2048*256+(h*128+d)*2048+slot;
          expected[k]=r[k];
          expected[v]=r[v];
        }
      }
    }
    cmd=[queue commandBuffer];
    e=[cmd computeCommandEncoder];
    [e useResource:ring usage:MTLResourceUsageRead];
    [e setComputePipelineState:append];
    [e setBuffer:bits offset:0 atIndex:0];
    [e setBuffer:dst offset:0 atIndex:1];
    [e setBytes:&pos length:4 atIndex:2];
    [e setBytes:addr length:sizeof(addr) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(32,10,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [e endEncoding];
    [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) {NSLog(@"%@",cmd.error);return 1;}
    assert(std::equal(expected.begin(),expected.end(),o));
  }
  printf("48 complete incremental ring comparisons passed\n");
  printf("48 selections, %zu probes, %zu rotated pairs, max abs %.7f, save/5+select+pack %.2f us\n",
         ok,rotated,worst,ns/(45*5*1000));
 }
}

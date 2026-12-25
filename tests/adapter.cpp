#include "../native/EnvDraft.hpp"
#include <cassert>
#include <cstdio>
int main(int argc,char** argv){
  assert(argc==2);
  setenv("ENVDRAFT_BANK",argv[1],1);
  for(unsigned m=0;m<=4;m++){
    uint32_t data[]={0x454e5631,777,m,1,2,9,11,12,13,14,15,16,17,18,19};
    std::ofstream(argv[1],std::ios::binary).write((char*)data,sizeof(data));
    envdraft::Router r;
    r.load(100);
    assert(r.mode==m);
    uint32_t h[]={9,11,12,13,14,15};
    uint32_t len=0;
    envdraft::Tokens c;
    r.choose(h,20,7,c,len);
    if(m==2 || m==3) {
      assert(c.size()==4 && c[0]==16 && len==5);
      r.observe(c,c.first(2),3);
      assert(r.switched==1 && r.matched==2);
    } else assert(c.empty());
    envdraft::Router invalid;
    invalid.load(15);
    envdraft::Tokens bad;
    invalid.choose(h,20,7,bad,len);
    assert(bad.empty());
  }
}

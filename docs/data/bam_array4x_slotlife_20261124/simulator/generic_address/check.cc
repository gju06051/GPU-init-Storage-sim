#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include "abstract_hardware_model.h"

template<class F>
F find(void* module, const char* name) {
  void* p=dlsym(module,name);
  if (!p) { std::fprintf(stderr,"Missing %s: %s\n",name,dlerror()); std::abort(); }
  return reinterpret_cast<F>(p);
}

int main(int argc,char** argv) {
  assert(argc == 3);
  auto so=dlopen(argv[1],RTLD_LAZY|RTLD_LOCAL);
  if (!so) { std::fprintf(stderr,"%s\n",dlerror()); return 1; }
  auto classify=find<memory_space_t(*)(addr_t)>(so,"_Z10whichspacey");
  auto local=find<addr_t(*)(unsigned,unsigned,addr_t)>(so,"_Z16local_to_genericjjy");
  auto relative=find<addr_t(*)(unsigned,unsigned,addr_t)>(so,"_Z16generic_to_localjjy");
  auto shared=find<addr_t(*)(unsigned,addr_t)>(so,"_Z17shared_to_genericjy");
  auto shared_relative=find<addr_t(*)(unsigned,addr_t)>(so,"_Z17generic_to_sharedjy");
  auto within_local=find<bool(*)(unsigned,unsigned,addr_t)>(so,"_Z13isspace_localjjy");
  auto within_shared=find<bool(*)(unsigned,addr_t)>(so,"_Z14isspace_sharedjy");
  auto global=find<bool(*)(addr_t)>(so,"_Z14isspace_globaly");
  bool fixed=atoi(argv[2])!=0;
  unsigned long long local_cases=0,shared_cases=0,global_cases=0;
  for (unsigned sm=0;sm<108;++sm) {
    for (unsigned tid=0;tid<2048;++tid)
      for (addr_t off:{0ULL,8ULL,16383ULL}) {
        const auto a=local(sm,tid,off);
        if (sm<80) assert(a==LOCAL_GENERIC_START+sm*TOTAL_LOCAL_MEM_PER_SM+tid*LOCAL_MEM_SIZE_MAX+off);
        if (!fixed && sm>=80) continue;
        assert(classify(a).is_local() && within_local(sm,tid,a) && !global(a));
        assert(!within_local(sm,tid^1,a) && !within_local(sm^1,tid,a));
        assert(relative(sm,tid,a)==off);
        ++local_cases;
      }
    for (addr_t off:{0ULL, 8ULL,SHARED_MEM_SIZE_MAX-1}) {
      auto a=shared(sm,off);
      if (sm<80) assert(a==SHARED_GENERIC_START+sm*SHARED_MEM_SIZE_MAX+off);
      if (!fixed && sm>=80) continue;
      assert(classify(a).get_type()==shared_space && within_shared(sm,a) && !global(a));
      assert(!within_shared(sm^1,a) && shared_relative(sm,a)==off);
      ++shared_cases;
    }
  }
  for (addr_t global_addr:{0ULL,0x100ULL,GLOBAL_HEAP_START,GLOBAL_HEAP_START+1,0x100000000UL+0ULL,0xffffffffffffULL}) {
    assert(global(global_addr) && classify(global_addr).is_global());
    ++global_cases;
  }
  if (!fixed) {
    assert(classify(local(80,0,0)).get_type()==shared_space);
    assert(!within_shared(80,local(80,0,0)));
    assert(classify(local(81,0,0)).is_global());
    assert(classify(shared(80,0)).is_global());
  }
  std::printf("{\"fixed\":%d,\"local_roundtrips\":%llu,\"shared_roundtrips\":%llu,\"global_controls\":%llu,\"reproduced_alias_on_old\":%d}\n",fixed,local_cases,shared_cases,global_cases,!fixed);
}

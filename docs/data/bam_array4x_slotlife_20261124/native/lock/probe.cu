#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#define CK(expr) do {cudaError_t e=(expr);if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(e));std::exit(2);}}while(0)
using U=unsigned;
struct Row { U rank, tries, sm; };
__device__ __forceinline__ U claim(U *word,int op) {
 U old;
 if(op==0) asm volatile("atom.acquire.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(word),"r"(1u) : "memory");
 else if(op==1) asm volatile("atom.relaxed.gpu.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(word),"r"(1u) : "memory");
 else asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(word),"r"(0u),"r"(1u) : "memory");
 return old;
}
// Blocking here is part of the probe. Every round begins with the same free lock
// for all surviving contenders. Complete the round before the next release.
// Distinct aligned words per CTA make CTA placement irrelevant to winner validity.
__global__ void winners(U *words,Row *out,U mask,bool separate,int op){
 const U tid=threadIdx.x,lane=tid%32;
 const U n=blockDim.x, rounds=separate?1:(n/32)*__popc(mask);
 U* pool=&words[(size_t)blockIdx.x*128];
 U* word=pool+(separate?tid:0);
 bool participating=(mask>>lane)&1u,done=false;
 U rank=0,tries=0,sm;
 asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
 for(U rd=1;rd<=rounds;++rd){
  if(separate || tid==0)asm volatile("st.release.gpu.global.u32 [%0], %1;"::"l"(word),"r"(0u):"memory");
  __syncthreads();
  if(participating && !done){
   ++tries;
   if(claim(word,op)==0){rank=rd;done=true;}
  }
  __syncthreads();
 }
 out[(size_t)blockIdx.x*n+tid]={rank,tries,sm};
}
int main(int argc,char **argv){
 const unsigned blocks=argc>1?std::atoi(argv[1]):32,trials=argc>2?std::atoi(argv[2]):4;
 const unsigned filter=argc>3?std::atoi(argv[3]):0;
 if(!blocks||blocks>256||!trials||trials>16||filter>3)return 1;
 U *words;Row *out;CK(cudaMalloc(&words,blocks*128*sizeof(U)));CK(cudaMalloc(&out,blocks*128*sizeof(Row)));
 std::vector<Row> host(blocks*128);
 std::puts("trial,op,layout,warps,mask,cta,sm,warp,lane,success_round,attempts");
 const U masks[]={0x000000ffu,0x0000ffffu,0xffffffffu,0x55555555u,0xf0f00f0fu};
 const char* ops[]={"or_acquire","or_relaxed","cas_acquire"};
 for(U tr=0;tr<trials;++tr)for(int op=0;op<3;++op){
  if(filter && U(op+1)!=filter) continue;
  for(U warps: {1u,4u})for(U mask:masks)for(bool separate: {false,true}){
   const U n=warps*32, active=warps*__builtin_popcount(mask);
   winners<<<blocks,n>>>(words,out,mask,separate,op);
   CK(cudaGetLastError());CK(cudaDeviceSynchronize());
   CK(cudaMemcpy(host.data(),out,blocks*n*sizeof(Row),cudaMemcpyDeviceToHost));
   for(U b=0;b<blocks;++b){std::vector<U> counts(active+1);
    for(U t=0;t<n;++t){auto &r=host[b*n+t];bool on=(mask>>(t%32))&1u;
     if((!on && (r.tries||r.rank)) || (on && (r.rank==0 || r.rank>active || r.tries!=r.rank || (separate && r.rank!=1)))){std::fprintf(stderr,"invalid rank\n");return 3;}
     if(on){++counts[r.rank];std::printf("%u,%s,%s,%u,%08x,%u,%u,%u,%u,%u,%u\n",tr,ops[op],separate?"private":"shared",warps,mask,b,r.sm,t/32,t%32,r.rank,r.tries);}
    }
    for(U i=1;i<=active;++i)if(counts[i]!=(separate?(i==1?active:0u):1u)){std::fprintf(stderr,"invalid winner count\n");return 4;}
   }
  }
 }
 CK(cudaFree(words));CK(cudaFree(out));std::fprintf(stderr,"PASS validated all winner ranks, masks and private controls\n");
}

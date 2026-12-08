#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t s=(x); if(s!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(s)); return 2;} } while(0)
using U = unsigned;
using T = unsigned long long;
struct alignas(128) Line { U value; };
struct Pair { Line flag, ack, ready, payload; };
static_assert(sizeof(Pair)==512,"separate four 128 byte cache lines");
struct Stamp { T pre, post, seen, ackpre, ackpost, ackseen; U value, forward_polls, ack_polls; };
struct Role { U sm, cta, entered, last_seq, failure; };
struct Mapping { U seen[512], pair[512], claims; };
__device__ __forceinline__ T tick() {T t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");return t;}
__device__ __forceinline__ U smid() {U s;asm volatile("mov.u32 %0, %%smid;" : "=r"(s));return s;}
__device__ __forceinline__ void release(U* dst,U v) {asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(dst),"r"(v) : "memory");}
__device__ __forceinline__ void put(U* dst,U v) {asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(dst),"r"(v) : "memory");}
template<bool acquire> __device__ __forceinline__ U get(const U* src) {
    U v;
    if constexpr(acquire) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];":"=r"(v):"l"(src):"memory");
    else asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];":"=r"(v):"l"(src):"memory");
    return v;
}
template<bool acquire> __device__ __forceinline__ U await_word(const U* src,U expected,U cap) {
    for(U i=1;i<=cap;++i) if(get<acquire>(src)==expected) return i;
    return 0;
}
__host__ __device__ static U value_for(U p,U seq) {return 0xaf860001u ^ (0x1021u*seq) ^ (0x10001u*p);}
template<bool acquire> __global__ void control_handoff(Pair* pairs,Stamp* trace,Role* roles,Mapping* map,U count,U rounds,U limit,bool same) {
    if(threadIdx.x)return;
    const U sm=smid();
    U id=blockIdx.x/2,side=blockIdx.x%2;
    if(same) {
        if(sm>=512)return;
        side=atomicAdd(&map->seen[sm],1u);
        if(side>1)return;
        if(side==0) {
            id=atomicAdd(&map->claims,1u);
            release(&map->pair[sm],id+1);
        } else {
            U mapped=0;
            for(U i=0;i<limit && !mapped;++i)mapped=get<true>(&map->pair[sm]);
            if(!mapped)return;
            id=mapped-1;
        }
    }
    if(id>=count)return;
    Role& role=roles[2*id+side];
    role.sm=sm;role.cta=blockIdx.x;role.entered=1;
    Pair& p=pairs[id];
    for(U seq=1;seq<=rounds;++seq) {
        Stamp& row=trace[id*rounds+seq-1];
        if(side==0) {
            if(!await_word<true>(&p.ready.value,seq,limit)) {role.failure=1;return;}
            put(&p.payload.value,value_for(id,seq));
            const T a=tick();release(&p.flag.value,seq);const T b=tick();
            const U np=await_word<true>(&p.ack.value,seq,limit);
            const T end=tick();
            if(!np){role.failure=2;return;}
            row.pre=a;row.post=b;row.ackseen=end;row.ack_polls=np;
        } else {
            release(&p.ready.value,seq);
            const U np=await_word<acquire>(&p.flag.value,seq,limit);
            const T seen=tick();
            if(!np){role.failure=3;return;}
            const U payload=get<false>(&p.payload.value);
            const T a=tick();release(&p.ack.value,seq);const T b=tick();
            row.seen=seen;row.ackpre=a;row.ackpost=b;row.value=payload;row.forward_polls=np;
        }
        role.last_seq=seq;
    }
}
int main(int argc,char** argv) {
    if(argc!=7) {std::fprintf(stderr,"usage: probe pairs acquire|relaxed adjacent|same warmup_rounds measured_rounds trials\n");return 2;}
    const U count=std::atoi(argv[1]),warm=std::atoi(argv[4]),meas=std::atoi(argv[5]),trials=std::atoi(argv[6]);
    const bool acq=std::strcmp(argv[2],"acquire")==0,same=std::strcmp(argv[3],"same")==0;
    if((!acq && std::strcmp(argv[2],"relaxed"))||(!same && std::strcmp(argv[3],"adjacent"))||!count||count>16||!meas||!trials||warm+meas>4096)return 2;
    int dev=0;cudaDeviceProp props{};CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&props,dev));
    const U grid=same?3*props.multiProcessorCount:2*count, rounds=warm+meas, limit=20000;
    std::fprintf(stderr,"device=%s sm_count=%d grid=%u threads=32 poll_limit=%u pair_stride=%zu timer=globaltimer_ns\n",props.name,props.multiProcessorCount,grid,limit,sizeof(Pair));
    Pair* pairs; Stamp* trace; Role* roles; Mapping* map;
    CK(cudaMalloc(&pairs,count*sizeof(Pair)));CK(cudaMalloc(&trace,count*rounds*sizeof(Stamp)));CK(cudaMalloc(&roles,2*count*sizeof(Role)));CK(cudaMalloc(&map,sizeof(Mapping)));
    std::vector<Stamp> host(count*rounds); std::vector<Role> role(2*count);
    std::puts("trial,pairs,placement,mode,pair,seq,warm,producer_sm,consumer_sm,producer_cta,consumer_cta,pre,post,seen,ackpre,ackpost,ackseen,value,expected,forward_polls,ack_polls");
    for(U tr=0;tr<trials;++tr) {
        CK(cudaMemset(pairs,0,count*sizeof(Pair)));CK(cudaMemset(trace,0,count*rounds*sizeof(Stamp)));CK(cudaMemset(roles,0,2*count*sizeof(Role)));CK(cudaMemset(map,0,sizeof(Mapping)));
        if(acq)control_handoff<true><<<grid,32>>>(pairs,trace,roles,map,count,rounds,limit,same);
        else control_handoff<false><<<grid,32>>>(pairs,trace,roles,map,count,rounds,limit,same);
        CK(cudaGetLastError());CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(host.data(),trace,host.size()*sizeof(Stamp),cudaMemcpyDeviceToHost));CK(cudaMemcpy(role.data(),roles,role.size()*sizeof(Role),cudaMemcpyDeviceToHost));
        for(U id=0;id<count;++id) {
            const Role &a=role[id*2],&b=role[id*2+1];
            if(!a.entered||!b.entered||a.failure||b.failure||a.last_seq!=rounds||b.last_seq!=rounds||(same && a.sm!=b.sm)) {
                std::fprintf(stderr,"incomplete trial %u pair %u A %u %u %u %u B %u %u %u %u\n",tr,id,a.sm,a.entered,a.last_seq,a.failure,b.sm,b.entered,b.last_seq,b.failure);return 4;
            }
            for(U j=0;j<rounds;++j){
                const Stamp& v=host[id*rounds+j];const U expect=value_for(id,j+1);
                if(!v.pre||!v.post||!v.seen||!v.ackpre||!v.ackpost||!v.ackseen||!v.forward_polls||!v.ack_polls||v.pre>v.post||v.pre>v.seen||v.seen>v.ackpre||v.ackpre>v.ackpost||v.ackpre>v.ackseen||(acq && expect!=v.value)) {
                    std::fprintf(stderr,"invalid sample tr=%u pair=%u seq=%u\n",tr,id,j+1);return 5;
                }
                std::printf("%u,%u,%s,%s,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%u,%u\n",tr,count,argv[3],argv[2],id,j+1,j<warm,a.sm,b.sm,a.cta,b.cta,v.pre,v.post,v.seen,v.ackpre,v.ackpost,v.ackseen,v.value,expect,v.forward_polls,v.ack_polls);
            }
        }
    }
    CK(cudaFree(map));CK(cudaFree(roles));CK(cudaFree(trace));CK(cudaFree(pairs));return 0;
}

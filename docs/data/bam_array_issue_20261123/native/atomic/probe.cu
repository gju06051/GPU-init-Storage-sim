#include <cuda_runtime.h>
#include <simt/atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CHECK(expr) do { cudaError_t err=(expr); if(err!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(err));std::exit(2);} }while(0)
template<class T> using Atomic=simt::atomic<T,simt::thread_scope_device>;
template<class T> __global__ void same_address(Atomic<T>* counters,uint64_t* out,uint32_t* smtable,uint32_t mask,unsigned interleaved_addresses){
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int lane=threadIdx.x%32;
    const unsigned address=lane % interleaved_addresses;
    __syncthreads();
    if(mask&(1u<<lane)){
        T old=counters[address].fetch_add(T(1),simt::memory_order_relaxed);
        out[tid]=static_cast<uint64_t>(old);
    }
    if(lane==0){
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        smtable[tid/32]=sm;
    }
}
template<class T> void suite(FILE* f){
    static_assert(sizeof(Atomic<T>)==sizeof(T),"plain representation required");
    Atomic<T>* ctr;uint64_t* device;uint32_t* sms;
    CHECK(cudaMalloc(&ctr,4*sizeof(T)));CHECK(cudaMalloc(&device,8192*sizeof(*device)));CHECK(cudaMalloc(&sms,256*sizeof(*sms)));
    const uint32_t shape[][2]={{1,32},{1,256},{16,64},{128,64}};
    const uint32_t masks[]={0xffffffff,0xaaaaaaaa,0x0000ffff,0xffff0000,0x80080822};
    for(auto& s:shape) for(auto mask:masks) for(unsigned addr: {1u,2u}){
        int threads=s[0]*s[1],warps=threads/32;
        for(unsigned rep=0;rep<32;rep++){
            CHECK(cudaMemset(ctr,0,4*sizeof(T)));
            CHECK(cudaMemset(device,0xff,threads*sizeof(*device)));
            same_address<T><<<s[0],s[1]>>>(ctr,device,sms,mask,addr);
            CHECK(cudaGetLastError());
            std::vector<uint64_t> values(threads);
            std::vector<uint32_t> places(warps);
            T ends[4]={};
            CHECK(cudaMemcpy(values.data(),device,threads*sizeof(*device),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(places.data(),sms,warps*sizeof(*sms),cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(ends,ctr,4*sizeof(T),cudaMemcpyDeviceToHost));
            uint32_t header[]={0x4744494f,8*sizeof(T),s[0],s[1],mask,addr,rep,(uint32_t)ends[0],(uint32_t)ends[1]};
            if(std::fwrite(header,sizeof(*header),9,f)!=9 || std::fwrite(values.data(),sizeof(*device),threads,f)!=(size_t)threads || std::fwrite(places.data(),sizeof(*sms),warps,f)!=(size_t)warps)std::exit(3);
        }
    }
    CHECK(cudaFree(ctr));CHECK(cudaFree(device));CHECK(cudaFree(sms));
}
int main(int argc,char**argv){
    if(argc!=2 || !std::getenv("CUDA_VISIBLE_DEVICES") || std::strcmp(std::getenv("CUDA_VISIBLE_DEVICES"),"GPU-fixture-A")!=0)return 4;
    int n=0;CHECK(cudaGetDeviceCount(&n));if(n!=1)return 5;
    char pci[32];CHECK(cudaDeviceGetPCIBusId(pci,32,0));if(strcasecmp(pci,"0000:05:00.0"))return 6;
    cudaDeviceProp prop{};CHECK(cudaGetDeviceProperties(&prop,0));std::printf("visible=%d gpu=%s pci=%s sm=%d\n",n,prop.name,pci,prop.multiProcessorCount);
    FILE*f=std::fopen(argv[1],"wb");if(!f)return 7;
    suite<uint32_t>(f);suite<uint64_t>(f);if(std::fclose(f))return 8;
    return 0;
}

#define REPS 4
// One block per active multiprocessor. A trial follows a chain of L lookups.
extern "C" __global__ void probe(const unsigned char *__restrict__ offsets,
                                 unsigned short *__restrict__ output,
                                 const int trials){
    extern __shared__ unsigned tab[];
    unsigned lane=threadIdx.x;
    for(unsigned i=lane; i<1024; i+=32)
        tab[i]=(unsigned)__cvta_generic_to_shared(tab+i);
    __syncwarp();
    for (int j=blockIdx.x;j<trials;j+=gridDim.x){
        unsigned bank=(unsigned)offsets[j*32+lane];
#if TRANSPOSE
        unsigned index=32*bank+lane;
#else
        unsigned index=32*lane+bank;
#endif
        unsigned addr=(unsigned)__cvta_generic_to_shared(tab+index);
        __syncwarp();
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0) :: "memory");
        #pragma unroll
        for(int i=0;i<REPS;i++) {
            asm volatile("ld.volatile.shared.u32 %0,[%0];" : "+r"(addr) :: "memory");
        }
        // Predicate depends on the final load, true on all lanes.
        asm volatile("{ .reg .pred p; setp.eq.u32 p,%1,%2; @p mov.u64 %0, %%clock64; @!p mov.u64 %0,0; }" : "=l"(t1) : "r"(addr),"r"((unsigned)__cvta_generic_to_shared(tab+index)) : "memory");
        if(lane==0) output[j]=(unsigned short)min(t1-t0,65535ULL);
        __syncwarp();
    }
}

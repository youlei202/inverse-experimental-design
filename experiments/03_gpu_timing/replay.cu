// Independent replay of an address trace, not another timing measurement.
// Ballot bit planes transpose bank indices to bank occupancy counts.
extern "C" __global__ void reconstruct(const unsigned *rng, const unsigned *rate,
                                      unsigned *counts, unsigned short *raw,
                                      unsigned n, unsigned blocks, unsigned N){
    unsigned t=threadIdx.x, lane=t%32, run=blockIdx.x/blocks;
    __shared__ unsigned h[38];
    if(t<38) h[t]=0;
    __syncthreads();
    for(unsigned a=8*(blockIdx.x%blocks)+t/32;a<n;a+=blocks*8){
        unsigned j=run*n+a;
        unsigned char u=(rng[8*j+lane/4]>>(8*(lane%4)))&255;
        unsigned b=u%32;
        if(rng[8*N+j]<rate[run] && u/64==0)
            b=rng[9*N+j]%32;
        unsigned group=~0U;
        #pragma unroll
        for(unsigned k=1;k<32;k*=2){
            unsigned bits=__ballot_sync(0xffffffff, (b&k)!=0);
            group &= ((lane&k)!=0)?bits:~bits;
        }
        unsigned peak=__popc(group);
        #pragma unroll
        for(unsigned k=16;k;k/=2) peak=max(peak,__shfl_xor_sync(0xffffffff,peak,k));
        if(!lane){
            unsigned y=114+8*peak;
            if(a<2)atomicAdd(h+36+a,(y>=162)+(y>=186)+(y>=210));
            if(j<65536) raw[j]=y;
            atomicAdd(h+peak,1U);
            atomicAdd(h+33,y);
            atomicAdd(h+34,y*(a+1));
            if(rng[8*N+j]<rate[run])atomicAdd(h+35,1U);
        }
    }
    __syncthreads();
    if(t<38)atomicAdd(counts+38*run+t,h[t]);
}

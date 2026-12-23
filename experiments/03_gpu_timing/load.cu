#define REPS 4
// Prepare inputs before the timing measurement. Every address has its own row.
// Each lane draws a uniform bank. On a perturbed observation a lane instead
// uses the common uniformly chosen bank with probability 1/4.
extern "C" __global__ void prepare(const unsigned *rng, unsigned char *offsets,
            const unsigned *rate, unsigned n, unsigned N){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=32*N) return;
    unsigned j=i>>5;
    unsigned hot=(rng[8*N+j]<rate[j/n]);
    unsigned center=(rng[9*N+j]&31);
    unsigned raw=((const unsigned char*)rng)[i];
    offsets[i]=hot && raw<64 ? center : (raw&31);
}
// Separate verification path. Compare measured clock to expected cycle count.
extern "C" __global__ void audit(const unsigned char *offs, const unsigned short *tick,
                      unsigned short *err, unsigned N){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=32*N) return;
    int m=__popc(__match_any_sync(0xffffffff, (unsigned)offs[i]));
    unsigned peak=__reduce_max_sync(0xffffffff,m);
#if TRANSPOSE
    peak=1;
#endif
    if((i&31)==0) {
        unsigned y=tick[i>>5];
        err[i>>5]= (y==10+REPS*(26+2*peak)?0:peak);
    }
}
// A recorder sees only ticks. Each group of 16 observations yields one
// 32-bit word. The first chronological observation uses the low two bits.
extern "C" __global__ void record(const unsigned short *tick, unsigned *packed,
                                  unsigned N){
    unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned y=(j<N ? tick[j] : 0);
    unsigned z=((y>=162)+(y>=186)+(y>=210)) << (2*(j&15));
    unsigned word=__reduce_or_sync(0xffffffff, (j&16)?0:z);
    unsigned word2=__reduce_or_sync(0xffffffff,(j&16)?z:0);
    if((j&31)==0 && j<N) {
        packed[j/16]=word;
        if(j+16<N) packed[j/16+1]=word2;
    }
}
// Save counts by timing and by actual stored code. Mode, intervention and
// expected peak are not used in recording or in the decision.
extern "C" __global__ void summarize(const unsigned short *tick,
                      const unsigned *packed, const unsigned short *err,
                      unsigned *out, unsigned n, unsigned blocksPerRun){
    __shared__ unsigned h[40];
    unsigned run=blockIdx.x/blocksPerRun, tid=threadIdx.x;
    unsigned base=run*n;
    if(tid<40) h[tid]=0;
    __syncthreads();
    for(unsigned a=blockDim.x*(blockIdx.x%blocksPerRun)+tid;
        a<n; a+=blocksPerRun*blockDim.x) {
        unsigned i=base+a, y=tick[i];
        unsigned z=(packed[i/16]>>(2*(i&15)))&3;
        unsigned cat=(y>=122 && y<=370 && ((y-114)%8)==0)? (y-114)/8:0;
        atomicAdd(h+cat,1U);
        atomicAdd(h+33+z,1U);
        if(err[i]) atomicAdd(h+37,1U);
        atomicAdd(h+38,y);
        atomicAdd(h+39,(a+1)*y);
    }
    __syncthreads();
    if(tid<40) atomicAdd(out+40*run+tid,h[tid]);
}

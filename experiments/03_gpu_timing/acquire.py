"""Fresh hardware runs, ordered by paired batches. Requires an idle RTX 5090."""
import os,sys,json,time,subprocess,hashlib
from pathlib import Path
from settings import R,PLANS,CARDS,seed_for
import numpy as np
HERE=Path(__file__).resolve().parent
def gpu(index):
    cols='index,uuid,name,memory.used,utilization.gpu,driver_version,temperature.gpu'
    s=subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu='+cols,
            '--format=csv,noheader,nounits'],text=True)
    return dict(zip(cols.split(','),map(str.strip,s.strip().split(','))))
def select(index):
    data=gpu(index)
    if 'RTX 5090' not in data['name'] or int(data['memory.used'])>128 or int(data['utilization.gpu'])>5:
        raise RuntimeError('Need an idle RTX 5090')
    os.environ['CUDA_VISIBLE_DEVICES']=data['uuid']
    data['device_tag']=hashlib.sha256(data.pop('uuid').encode()).hexdigest()[:16]
    return data
def env():
    import cupy as cp
    from cupy.cuda import curand as cr
    assert cp.cuda.runtime.getDeviceCount()==1
    return dict(cupy=cp.__version__,runtime=cp.cuda.runtime.runtimeGetVersion(),
                curand=cr.getVersion(),numpy=np.__version__,python=sys.version.split()[0])
def kernels(swap):
    import cupy as cp
    head='#define TRANSPOSE %d\n'%swap
    probe=cp.RawKernel(head+(HERE/'probe.cu').read_text(),'probe')
    probe.max_dynamic_shared_size_bytes=65536
    source=head+(HERE/'load.cu').read_text()
    return (probe,*(cp.RawKernel(source,f) for f in ('prepare','record','audit','summarize')))
def make_inputs(n,pairs,seed):
    host_rng=np.random.default_rng(seed_for(seed,n))
    # Randomly swap the two members of each pair. The decision coin for
    # a single flag in a four-reading run is independent of the assignment.
    first=host_rng.integers(2,size=(R,pairs),dtype=np.uint8)
    alt=np.stack((first,1-first),axis=-1).reshape(R,pairs*2)
    coin=host_rng.integers(8,size=(R,2*pairs),dtype=np.uint8)
    return alt,coin
def collect(index,seed,folder,spec,steps,is_pilot):
    import cupy as cp
    from cupy.cuda import curand as cr
    n,rate,pairs,m=spec
    batches=range(steps)
    alt,coin=make_inputs(n,pairs,seed)
    N=2*pairs*n
    assert N*32<2**32
    # cuRAND on the default stream, separately seeded for each length.
    gen=cr.createGenerator(cr.CURAND_RNG_PSEUDO_PHILOX4_32_10)
    cr.setPseudoRandomGeneratorSeed(gen, seed_for(seed,n)+10**17)
    sources=cp.empty(N*10,cp.uint32)
    offsets=cp.empty(N*32,cp.uint8)
    ticks=cp.empty(N,cp.uint16)
    packed=cp.empty((N+15)//16,cp.uint32)
    err=cp.empty(N,cp.uint16)
    out=cp.empty((2*pairs,40),cp.uint32)
    rates=cp.asarray(alt.astype('uint32')*np.uint32(rate))
    layouts=[kernels(0)]
    if n==3456: layouts.append(kernels(1))
    results=np.empty((steps,len(layouts),2*pairs,40),np.uint32)
    nb=min((n+255)//256,512)
    start=time.monotonic()
    path=folder/str(n)
    path.mkdir()
    def log(**kw):
        rec=dict(n=n,elapsed=round(time.monotonic()-start,3),utc=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()),**kw)
        print(json.dumps(rec),flush=True)
        with (path/'log.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    log(started=True)
    for it in batches:
        cr.generate(gen,sources.data.ptr,sources.size)
        probe,prepare,record,audit,summarize=layouts[0]
        prepare(((N*32+255)//256,),(256,),(sources,offsets,rates[it],n,N))
        # For the layout comparison the very same offset matrix is reused.
        for layout,(probe,prepare,record,audit,summarize) in enumerate(layouts):
            probe((160,),(32,),(offsets,ticks,N),shared_mem=65536)
            record(((N+255)//256,),(256,),(ticks,packed,N))
            audit(((N*32+255)//256,),(256,),(offsets,ticks,err,N))
            out.fill(0)
            summarize((2*pairs*nb,),(256,),(ticks,packed,err,out,n,nb))
            a=results[it,layout]=out.get()
            if it in (0,steps-1):
                # Raw timing samples and their packed two-bit stream.
                length=min(65536,N)
                np.savez_compressed(path/f'record_{it}_{layout}.npz',
                   ticks=ticks[:length].get(),packed=packed[:(length+15)//16].get(),
                   offsets=offsets[:min(length,512)*32].get().reshape(-1,32))
            if a[:,37].sum():
                ix=cp.flatnonzero(err)
                count=len(ix)
                log(batch=it,layout=layout,mismatches=count)
                if count<=100000 and it<steps:
                    np.savez_compressed(path/f'error_{it}_{layout}.npz',
                          ix=ix.get(),ticks=ticks[ix].get(),peak=err[ix].get())
                if is_pilot and count>N//100: raise RuntimeError('pilot calibration')
        if (it+1)%512==0 or it==steps-1:
            s=gpu(index)
            log(done=it+1,temperature=int(s['temperature.gpu']),
                errors=int(results[:it+1,:,:,37].sum()))
            if int(s['temperature.gpu'])>=78:raise RuntimeError('Thermal stop')
            if n==12288000 and (it+1)%512==0:
                np.save(path/'in_progress.npy',results[:it+1])
    cr.destroyGenerator(gen)
    np.savez_compressed(path/'runs.npz',counts=results,alt=alt[:steps],coin=coin[:steps])
    (path/'in_progress.npy').unlink(missing_ok=True)
    log(complete=True)
def main():
    name=sys.argv[1]
    pilot=name=='pilot'
    index,seed=(0,43193) if pilot else CARDS[name]
    folder=Path(sys.argv[2])
    folder.mkdir(exist_ok=False,parents=True)
    data=select(index)
    data.update(env(),card=name,seed=seed,plans=PLANS,pilot=pilot,utc=time.time())
    (folder/'device.json').write_text(json.dumps(data,indent=2)+'\n')
    for spec in PLANS:
        collect(index,seed,folder,spec,80 if pilot else R,pilot)
    print('Complete',name,flush=True)
if __name__=='__main__':main()

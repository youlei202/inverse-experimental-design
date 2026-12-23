"""Monte Carlo on three independent GPU streams. Use --devices 0 for one GPU."""
from model import *
import math
import time
import datetime as dt
import argparse
from concurrent.futures import ThreadPoolExecutor

FAMILY=3*2*(193+6)
LEVEL=.01
SEED=1222202601
NWAIT=262144
NRAW=65536

def deployed(folder,name):
    solution=json.loads((folder/(name+'.json')).read_text())
    records=[v for v in read_csv(folder/'tests.csv') if v['shape']==name]
    last=next(v for v in solution['cases'] if v['kind']=='prefix' and v['last']==len(LENGTHS)-1)
    tests=[records[i] for i in last['cover']]
    assert all(int(v['row'])==i for i,v in enumerate(tests))
    cuts=sorted(set(int(v['cut']) for v in tests),reverse=True)
    return tests,cuts

def guarantee(n):
    return math.sqrt(math.log(2*FAMILY/LEVEL)/(2*n))

def waiting(cp,rng,n,p,k,coin):
    # The kth flag arrives on the sum of k geometric waiting times.
    # A shorter simulated sample is never substituted for n.
    u=rng.random_sample((k,NWAIT),dtype=cp.float64)
    waits=1.0+cp.floor(cp.log1p(-u)/math.log1p(-float(p)))
    before=waits[:-1].sum(axis=0) if k>1 else cp.zeros(NWAIT,dtype=cp.float64)
    last=before+waits[-1]
    yes=(last<=float(n)) | ((before<=float(n)) & (rng.random_sample(NWAIT)<coin))
    return int(yes.sum())

def raw(cp,rng,law,row,alt,cuts,cut,k,coin):
    # Sample X under the specified law. Generate the shared label using
    # only X and a fresh uniform on the background quantile interval of X.
    n=LENGTHS[row]
    p=cp.asarray(list(map(float,law.p)))
    t=law.t[row] if alt else F(0)
    z=cp.asarray([float(a+t*(b-a)) for a,b in zip(law.p[1:],law.q[1:])])
    table=cp.asarray([float(CUTS[c]) for c in cuts])
    target=cuts.index(cut)
    rejects=0
    block=2**21//n
    for start in range(0,NRAW,block):
        m=min(block,NRAW-start)
        x=cp.searchsorted(z,rng.random_sample((m,n)),side='right')
        coordinate=p[x]+rng.random_sample((m,n))*(p[x+1]-p[x])
        labels=cp.searchsorted(table,coordinate,side='right')
        count=(labels<=target).sum(axis=1)
        yes=(count>=k)|((count==k-1)&(rng.random_sample(m)<coin))
        rejects+=int(yes.sum())
    return rejects

def run(name,device,folder):
    import cupy as cp
    cp.cuda.Device(device).use()
    law=Law(name)
    tests,cuts=deployed(folder,name)
    seed=SEED+SHAPES.index(name)*100
    out=[]
    when=time.time()
    for mode,nmc,limit in [('wait',NWAIT,193),('raw',NRAW,6)]:
        for alt in (0,1):
            stream=seed+alt+(10 if mode=='raw' else 0)
            rng=cp.random.RandomState(stream,method=cp.cuda.curand.CURAND_RNG_PSEUDO_PHILOX4_32_10)
            for exp in range(6,6+limit):
                idx=(exp-6)*8
                n=LENGTHS[idx]
                entry=tests[idx]
                cut,k,c=int(entry['cut']),int(entry['k']),float(entry['coin'])
                p=law.pair(idx,cut)[alt]
                pred=float(entry['power' if alt else 'false_alarm'])
                if mode=='wait':
                    y=waiting(cp,rng,n,p,k,c)
                else:
                    y=raw(cp,rng,law,idx,alt,cuts,cut,k,c)
                err=abs(y/nmc-pred)
                out.append(dict(shape=name,mode=mode,alt=alt,log2_n=exp,n=n,stream=stream,
                                test=entry['id'],labels=len(cuts)+1,trials=nmc,rejected=y,
                                expected=pred,observed=y/nmc,absolute_error=err,
                                simultaneous_bound=guarantee(nmc),inside=int(err<=guarantee(nmc))))
    cp.cuda.Stream.null.synchronize()
    md=dict(device=device,model=cp.cuda.runtime.getDeviceProperties(device)['name'].decode(),
            seconds=time.time()-when,driver=cp.cuda.runtime.driverGetVersion(),
            runtime=cp.cuda.runtime.runtimeGetVersion(),cupy=cp.__version__,rng='cuRAND Philox4x32-10')
    print(name,md,len(out),'cells, misses',sum(1-r['inside'] for r in out),flush=True)
    return name,out,md

def verify(folder):
    rows=read_csv(folder/'mc.csv')
    assert len(rows)==FAMILY
    total=0
    done=set()
    tests={n:deployed(folder,n) for n in SHAPES}
    for r in rows:
        mode=r['mode'];alt=int(r['alt']);name=r['shape'];exp=int(r['log2_n'])
        cases,cuts=tests[name]
        key=(mode,alt,name,exp)
        assert key not in done and mode in ('raw','wait') and alt in (0,1)
        assert 6<=exp<=(11 if mode=='raw' else 198)
        done.add(key)
        entry=cases[(exp-6)*8]
        assert int(r['labels'])==len(cuts)+1 and int(r['n'])==2**exp
        assert int(r['stream'])==SEED+SHAPES.index(name)*100+alt+(10 if mode=='raw' else 0)
        assert entry['id']==r['test']
        nmc=int(r['trials']);y=int(r['rejected'])
        assert nmc==(NRAW if mode=='raw' else NWAIT) and 0<=y<=nmc
        total+=nmc
        pred=float(entry['power' if alt else 'false_alarm'])
        err=abs(y/nmc-pred)
        assert float(r['expected'])==pred and float(r['observed'])==y/nmc
        assert float(r['absolute_error'])==err and abs(float(r['simultaneous_bound'])-guarantee(nmc))<1e-14
        assert int(r['inside'])==int(err<=guarantee(nmc))
    print('Replayed tests',len(rows),'total trials',total,'direct raw observations',
          sum(int(r['n'])*int(r['trials']) for r in rows if r['mode']=='raw'))
    for mode in ('wait','raw'):
        group=[r for r in rows if r['mode']==mode]
        print(mode,len(group),'largest discrepancy',max(float(r['absolute_error']) for r in group),
              'allowed',group[0]['simultaneous_bound'],'misses',sum(1-int(r['inside']) for r in group))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--devices',default='0')
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    folder=a.out.resolve()
    if folder==OUT:check_hashes(HERE/'deployment.sha256')
    if not a.verify:
        if (folder/'mc.csv').exists():raise FileExistsError('Use a clean output directory for new trials')
        devices=[int(v) for v in a.devices.split(',')]
        start=dt.datetime.now(dt.timezone.utc).isoformat()
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            jobs=[pool.submit(run,n,devices[i%len(devices)],folder) for i,n in enumerate(SHAPES)]
            results=[t.result() for t in jobs]
        write_csv(folder/'mc.csv',[r for _,rr,_ in results for r in rr])
        write_json(folder/'replay.json',dict(start=start,finish=dt.datetime.now(dt.timezone.utc).isoformat(),
                   gpus={n:d for n,_,d in results},sha=sha(HERE/'replay.py')))
    verify(folder)


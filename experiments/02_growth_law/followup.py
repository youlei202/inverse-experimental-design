"""New seeds and a separate replay for the improved fine-resolution recorder."""
import argparse
import datetime as dt
import math
import time
from model import *
from replay import NRAW, NWAIT
from refine import alt_tail

SEED=202612220
FAMILY=2*(193+6)
CUT_EXPONENTS=list(range(198,7,-10))

def waiting(cp,rng,n,p,r,k,c):
    # Given that there is no rare hit in the run, individual broad-only
    # flags are still independent, with probability (p-r)/(1-r).
    prob=float((p-r)/(1-r))
    any_rare=rng.random_sample(NWAIT)<-math.expm1(n*math.log1p(-float(r)))
    u=rng.random_sample((k,NWAIT),dtype=cp.float64)
    waits=1.0+cp.floor(cp.log1p(-u)/math.log1p(-prob))
    before=waits[:-1].sum(axis=0) if k>1 else cp.zeros(NWAIT,dtype=cp.float64)
    last=before+waits[-1]
    yes=any_rare | (last<=float(n)) | ((before<=float(n)) & (rng.random_sample(NWAIT)<c))
    return int(yes.sum())

def raw(cp,rng,w,n,t,a,b,k,c):
    p=cp.asarray(list(map(float,w.p)))
    z=cp.asarray([float(x+t*(y-x)) for x,y in zip(w.p[1:],w.q[1:])])
    table=cp.asarray([float(A/2**e) for e in CUT_EXPONENTS])
    i,j=CUT_EXPONENTS.index(a),CUT_EXPONENTS.index(b)
    block=2**21//n
    rejects=0
    for start in range(0,NRAW,block):
        m=min(block,NRAW-start)
        x=cp.searchsorted(z,rng.random_sample((m,n)),side='right')
        coordinate=p[x]+rng.random_sample((m,n))*(p[x+1]-p[x])
        labels=cp.searchsorted(table,coordinate,side='right')
        count=(labels<=i).sum(axis=1)
        yes=(count>=k)|((count==k-1)&(rng.random_sample(m)<c))
        if a!=b:yes|=(labels<=j).any(axis=1)
        rejects+=int(yes.sum())
    return rejects

def records(folder,device=None):
    if device is not None:
        import cupy as cp
        cp.cuda.Device(device).use()
        w=Law('fine')
    else:
        stored=read_csv(folder/'followup.csv')
        assert len(stored)==FAMILY
    tests=read_csv(folder/'fine_rules.csv')
    assert set(CUT_EXPONENTS)=={int(x[z]) for x in tests for z in ('coarse','fine')}
    out=[]
    for mode,num,limit in [('wait',NWAIT,193),('raw',NRAW,6)]:
        radius=math.sqrt(math.log(2*FAMILY/.01)/(2*num))
        for alt in (0,1):
            stream=SEED+alt+(10 if mode=='raw' else 0)
            if device is not None:
                rng=cp.random.RandomState(stream,method=cp.cuda.curand.CURAND_RNG_PSEUDO_PHILOX4_32_10)
            for exp in range(6,6+limit):
                idx=8*(exp-6)
                n=2**exp
                test=tests[idx]
                a,b,k=[int(test[u]) for u in ('coarse','fine','k')]
                assert int(test['row'])==idx and int(test['n'])==n
                c=float(test['coin'])
                if device is None:
                    y=int(stored[len(out)]['rejected'])
                else:
                    t=w.t[idx] if alt else F(0)
                    if mode=='wait':
                        p=alt_tail(w,t,A/2**a)
                        r=alt_tail(w,t,A/2**b) if a!=b else F(0)
                        y=waiting(cp,rng,n,p,r,k,c)
                    else:
                        y=raw(cp,rng,w,n,t,a,b,k,c)
                assert 0<=y<=num
                pred=float(test['weakest_power' if alt else 'false_alarm'])
                err=abs(y/num-pred)
                out.append(dict(shape='fine21',mode=mode,alt=alt,log2_n=exp,n=n,stream=stream,
                                test=idx,labels=1+len(CUT_EXPONENTS),trials=num,rejected=y,
                                expected=pred,observed=y/num,absolute_error=err,
                                simultaneous_bound=radius,inside=int(err<=radius)))
    if device is not None:
        cp.cuda.Stream.null.synchronize()
        return out,dict(device=device,model=cp.cuda.runtime.getDeviceProperties(device)['name'].decode(),
                    driver=cp.cuda.runtime.driverGetVersion(),runtime=cp.cuda.runtime.runtimeGetVersion(),
                    cupy=cp.__version__,rng='cuRAND Philox4x32-10')
    for r,s in zip(out,stored):
        for key,x in r.items():
            if isinstance(x,float):assert abs(x-float(s[key]))<1e-14
            else:assert str(x)==s[key]
    print('Follow-up replay',len(out),'cells, misses',sum(1-r['inside'] for r in out))
    for mode in ('wait','raw'):
        group=[r for r in out if r['mode']==mode]
        print(mode,'max absolute error',max(r['absolute_error'] for r in group),'limit',group[0]['simultaneous_bound'])

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',type=int,default=0)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    folder=a.out.resolve()
    if folder==OUT:check_hashes(HERE/'followup.sha256')
    if not a.verify:
        if (folder/'followup.csv').exists():raise FileExistsError('Use a clean output directory for new trials')
        when=time.time()
        start=dt.datetime.now(dt.timezone.utc).isoformat()
        out,md=records(folder,a.device)
        write_csv(folder/'followup.csv',out)
        write_json(folder/'followup.json',dict(start=start,finish=dt.datetime.now(dt.timezone.utc).isoformat(),
                   seconds=time.time()-when,hardware=md,sha=sha(HERE/'followup.py')))
    records(folder)


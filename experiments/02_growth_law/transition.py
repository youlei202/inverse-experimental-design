"""Post-sweep raw check of the first regular transition. One GPU per length."""
from model import *
from verify import prob
from refine import fulltest,anchor,switch
from fine import proposed
from concurrent.futures import ThreadPoolExecutor
import argparse, datetime as dt, math, time

REPS=65536
EXPS=[6,14,15]
NTEST=10
SEED=12220600
RADIUS=math.sqrt(math.log(2*NTEST/.01)/(2*REPS))

def design(e):
    w=Law('regular')
    n=2**e
    row=8*(e-6)
    rules=[]
    # One bit with fixed cut at p_6. The third label splits it at p_15.
    for name,cut in [('bit',0)]+([('three',72)] if e==15 else []):
        p,q=w.pair(row,cut)
        k,c=proposed(n,p,F(0))
        fa=prob(n,p,k,F(c))[1]
        pw=prob(n,q,k,F(c))[0]
        assert fa<=A and 0<=c<=1 and k<=n
        assert (pw>=1-A)==(name!='bit' or e!=15)
        rules.append(dict(rule=name,k=k,coin=c,false_alarm=float(fa),power=float(pw)))
    if e==15:
        fa,pw=fulltest(w,n,w.t[row],A/64,A/2**18)
        rules.append(dict(rule='full_witness',k=36,coin=0.,false_alarm=float(fa),power=float(pw)))
    return w,rules

def get(e,dev,stored):
    n=2**e
    i=8*(e-6)
    w,rules=design(e)
    md={}
    if stored is None:
        import cupy as cp
        cp.cuda.Device(dev).use()
        p=cp.asarray(list(map(float,w.p)))
        table=cp.asarray([float(A/2**15),float(A/64)])
        rare=w.p.index(A/2**18)-1
        md=dict(device=dev,model=cp.cuda.runtime.getDeviceProperties(dev)['name'].decode(),
                driver=cp.cuda.runtime.driverGetVersion(),runtime=cp.cuda.runtime.runtimeGetVersion(),
                cupy=cp.__version__,rng='cuRAND Philox4x32-10')
    rows=[]
    for alt in (0,1):
        stream=SEED+2*e+alt
        if stored is None:
            rng=cp.random.RandomState(stream,method=cp.cuda.curand.CURAND_RNG_PSEUDO_PHILOX4_32_10)
            t=w.t[i] if alt else F(0)
            z=cp.asarray([float(a+t*(b-a)) for a,b in zip(w.p[1:],w.q[1:])])
            counts=[0]*len(rules)
            block=2**22//n
            for start in range(0,REPS,block):
                m=min(block,REPS-start)
                x=cp.searchsorted(z,rng.random_sample((m,n)),side='right')
                u=p[x]+rng.random_sample((m,n))*(p[x+1]-p[x])
                labels=cp.searchsorted(table,u,side='right')
                broad=(labels<=1).sum(axis=1)
                for j,test in enumerate(rules):
                    if test['rule']=='full_witness':
                        yes=((x<=rare).any(axis=1))|(broad>=36)
                    else:
                        hits=broad if j==0 else (labels==0).sum(axis=1)
                        k=test['k']
                        yes=(hits>=k)|((hits==k-1)&(rng.random_sample(m)<test['coin']))
                    counts[j]+=int(yes.sum())
        for j,test in enumerate(rules):
            expected=test['power' if alt else 'false_alarm']
            y=counts[j] if stored is None else int(stored[e,alt,test['rule']]['rejected'])
            assert 0<=y<=REPS
            err=abs(y/REPS-expected)
            rows.append(dict(log2_n=e,n=n,alt=alt,stream=stream,**test,trials=REPS,rejected=y,
                        expected=expected,observed=y/REPS,absolute_error=err,simultaneous_bound=RADIUS,
                        inside=int(err<=RADIUS)))
    return rows,md

def check(folder):
    stored=read_csv(folder/'transition.csv')
    by={(int(v['log2_n']),int(v['alt']),v['rule']):v for v in stored}
    actual=[r for e in EXPS for r in get(e,None,by)[0]]
    assert len(stored)==len(actual)==len(by)==NTEST
    for v,r in zip(stored,actual):
        for k,x in r.items():
            if isinstance(x,float):assert abs(float(v[k])-x)<1e-14
            else:assert v[k]==str(x)
    w=Law('regular')
    a,s=anchor(w,0),switch(w,0)
    assert a['lo']==s['hi'] and a['hi']=='1' and s['lo']=='0'
    assert a['n']==64 and s['n']==32768
    # Loss lower bound using full power >= .96 for n=64, and the explicit
    # large-n full test. Use ample decimal slack when displaying this bound.
    assert min(.96-a['upper'],s['gap']+.05)>.09748
    print('First transition: one bit necessarily loses over 9.748 percentage points on at least one plan.')
    print('Direct raw replay:',len(stored),'cells. Misses',sum(1-v['inside'] for v in actual),
          'max error',max(v['absolute_error'] for v in actual),'limit',RADIUS)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--devices',default='0')
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    folder=a.out.resolve()
    if folder==OUT:check_hashes(HERE/'transition.sha256')
    if not a.verify:
        if (folder/'transition.csv').exists():raise FileExistsError('Use a clean output directory for new trials')
        devs=list(map(int,a.devices.split(',')))
        then=time.time()
        start=dt.datetime.now(dt.timezone.utc).isoformat()
        with ThreadPoolExecutor(max_workers=len(devs)) as pool:
            jobs=[pool.submit(get,e,devs[i%len(devs)],None) for i,e in enumerate(EXPS)]
            data=[j.result() for j in jobs]
        write_csv(folder/'transition.csv',[v for out,_ in data for v in out])
        write_json(folder/'transition.json',dict(start=start,finish=dt.datetime.now(dt.timezone.utc).isoformat(),
                   seconds=time.time()-then,gpus={e:d for e,(_,d) in zip(EXPS,data)},sha=sha(HERE/'transition.py')))
    check(folder)

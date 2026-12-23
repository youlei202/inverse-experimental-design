"""Candidate readout and necessity search. All claims are rechecked by verify.py."""
from model import *
import argparse
import datetime as dt
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# Charge for each upper-level set is one additional label. A shared uniform
# variable resolves all thresholds in the interior of a raw atom.
BINOMIAL=r"""
extern "C" __global__ void powers(const double *n,const double *t,const double *u,
    const double *v,int m,int *cutoff,double *coin,double *power) {
    int ij=blockDim.x*blockIdx.x+threadIdx.x;
    if(ij>=m*m) return;
    int i=ij/m, j=ij%m;
    double nn=n[i], p=u[j], q=p+t[i]*(v[j]-p);
    if(nn*p>128.00001) return;
    double h0=exp(nn*log1p(-p)), h1=exp(nn*log1p(-q));
    double s0=0.,s1=0.;
    const double limit=.05-1e-10;
    for(int k=0;k<=256 && k<=nn;++k) {
        s0+=h0; s1+=h1;
        if(s0>=1.-limit && h0>0.) {
            double b=fmax(0.,fmin(1.,(limit-1.+s0)/h0-1e-11));
            cutoff[ij]=k+1;
            coin[ij]=b;
            power[ij]=1.-s1+b*h1;
            return;
        }
        h0*=((nn-k)*p)/((k+1)*(1.-p));
        h1*=((nn-k)*q)/((k+1)*(1.-q));
    }
}
"""

# For a gap (u_j,u_i), combine just the middle interval, revealing
# the tail coordinate outside it. Prefix/suffix sums avoid cancellation.
AFFINITY=r"""
extern "C" __global__ void gaps(const double *n,const double *t,const double *u,
    const double *v,const double *pre,const double *post,const double *ceil,
    int m,int g,int *answers) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=m*g*g) return;
    int z=k/(g*g),i=(k/g)%g,j=k%g;
    if(j<=i || u[i]*n[z]<=0.05000000000001 || u[j]*n[z]>=0.04999999999999) return;
    double p=u[i]-u[j], dq=t[z]*((v[i]-v[j])-p);
    double x=dq/(sqrt(p)+sqrt(p+dq));
    double cost=pre[z*g+i]+post[z*g+j]+n[z]*(x*x);
    if(cost+1.e-8 < ceil[z]) atomicMin(answers+z*g+i,j);
}
"""

def candidates(mod,law,device=0):
    xp=mod
    device_name='numpy'
    gpu=xp is not np
    if gpu:
        xp.cuda.Device(device).use()
        device_name=xp.cuda.runtime.getDeviceProperties(device)['name'].decode()
    def arr(seq):
        return xp.asarray(np.array(seq,dtype=np.float64))
    m=len(LENGTHS)
    n=arr(LENGTHS)
    t=arr(law.t)
    u=arr(CUTS)
    v=arr(law.cq)
    cutoff=xp.zeros((m,m),dtype=xp.int32)
    coin=xp.zeros((m,m),dtype=xp.float64)
    power=xp.zeros_like(coin)
    if gpu:
        kern=xp.RawKernel(BINOMIAL,'powers')
        kern(((m*m+255)//256,),(256,),(n,t,u,v,np.int32(m),cutoff,coin,power))
    else:
        for i in range(m):
            nn=n[i]
            index=np.where(nn*u<=128.00001)[0]
            p=u[index]; q=p+t[i]*(v[index]-p)
            h0=np.exp(nn*np.log1p(-p)); h1=np.exp(nn*np.log1p(-q))
            s0=np.zeros_like(p); s1=np.zeros_like(p)
            limit=.05-1.e-10
            for k in range(min(257,int(nn)+1)):
                s0+=h0; s1+=h1
                ok=(s0>=1.-limit)&(h0>0.)
                if ok.any():
                    b=np.clip((limit-1+s0[ok])/h0[ok]-1.e-11,0.,1.)
                    cutoff[i,index[ok]]=k+1; coin[i,index[ok]]=b
                    power[i,index[ok]]=1-s1[ok]+b*h1[ok]
                    if ok.all():break
                    stay=~ok
                    index,p,q,h0,h1,s0,s1=(a[stay] for a in (index,p,q,h0,h1,s0,s1))
                h0*=((nn-k)*p)/((k+1)*(1-p))
                h1*=((nn-k)*q)/((k+1)*(1-q))
    # d is the simple OR rule's power. Any successful test needs at least d-.05.
    d=1-xp.exp(n*xp.log1p(-(u+t*(v-u))))
    bound=xp.sqrt(.05*(d-.05))+xp.sqrt(.95*(1.05-d))
    limit=-2*n*xp.expm1(xp.log(bound)/n)
    g=len(GRID)
    grid=arr(GRID); gold=arr(law.gq)
    p=grid[:-1]-grid[1:]; q=gold[:-1]-gold[1:]
    dif=t[:,None]*(q-p)
    h2=n[:,None]*(dif/(xp.sqrt(p)+xp.sqrt(p+dif)))**2
    zero=xp.zeros((m,1),dtype=xp.float64)
    pre=xp.ascontiguousarray(xp.hstack((zero,xp.cumsum(h2,axis=1))))
    post=xp.ascontiguousarray(xp.hstack((xp.cumsum(h2[:,::-1],axis=1)[:,::-1],zero)))
    end=xp.full((m,g),g,dtype=xp.int32)
    if gpu:
        kern=xp.RawKernel(AFFINITY,'gaps')
        kern(((m*g*g+255)//256,),(256,),(n,t,grid,gold,pre,post,limit,np.int32(m),np.int32(g),end))
        cutoff,coin,power,end=map(xp.asnumpy,(cutoff,coin,power,end))
    else:
        # Instrument used only for reproducing a search without a GPU.
        for i in range(g-1):
            rows=np.where(grid[i]*n>.05000000000001)[0]
            if not len(rows):continue
            p=grid[i]-grid[i+1:]; q=gold[i]-gold[i+1:]
            dif=t[rows,None]*(q-p)
            cost=pre[rows,i,None]+post[rows,i+1:]+n[rows,None]*(dif/(np.sqrt(p)+np.sqrt(p+dif)))**2
            good=(cost+1.e-8<limit[rows,None])&(grid[None,i+1:]*n[rows,None]<.04999999999999)
            end[rows,i]=np.where(good.any(axis=1),i+1+np.argmax(good,axis=1),g)
    assert np.all(power.diagonal()>.96)
    # A wider collapsed region never gives greater attainable information.
    assert (np.diff(end,axis=1)>=0).all()
    return power,coin,cutoff,end,device_name

def solve(data):
    power,coin,k,ends,dev=data
    g=len(GRID)
    m=len(LENGTHS)
    # A single bit meeting a row covers the entire stronger-mixture interval.
    eligible=power>.95+1.e-8
    covers={}
    exclusions={}
    cases=[]
    def pack(rows):
        # Greedily pack open necessary intervals. A smaller start index means
        # a larger upper endpoint and hence an easier impossibility proof.
        start=0
        ids=[]
        while start<g:
            col=ends[rows,start]
            j=int(col.min())
            if j>=g:break
            who=int(rows[np.nonzero(col==j)[0][0]])
            key=who,start,j
            ids.append(exclusions.setdefault(key,len(exclusions)))
            start=j
        return ids
    def cover(rows):
        # Cover successive lengths by a common cut when their feasible sets
        # intersect. No optimality assumption for this heuristic is used.
        ids=[]
        x=0
        while x<len(rows):
            i=rows[x]
            js=np.flatnonzero(eligible[i])
            y=x+1
            while y<len(rows):
                b=js[eligible[rows[y],js]]
                if not len(b):break
                js=b
                y+=1
            mask=power[np.ix_(rows[x:y],js)]
            j=int(js[np.argmax(mask.min(axis=0))])
            for i in rows[x:y]:
                i=int(i)
                ids.append(covers.setdefault((i,j),len(covers)))
            x=y
        return ids
    def case(kind,last,rows):
        ids=cover(rows)
        lows=pack(rows)
        cases.append(dict(kind=kind,last=last,cover=ids,pack=lows))
    for last in range(0,m,8):
        case('prefix',last,np.arange(last+1))
        if last>0 and last%96==0:
            for nplans in range(1,KMAX+1):
                case('menu',last,np.array(fixed_menu(last,nplans)))
    cuts=[[i,j,int(k[i,j]),float(coin[i,j]),float(power[i,j])] for i,j in covers]
    return dict(cuts=cuts,intervals=list(exclusions),cases=cases,search_device=dev)

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def run(shape,device,cpu):
    if cpu:xp=np
    else:import cupy as xp
    t=time.time()
    law=Law(shape)
    result=solve(candidates(xp,law,device))
    result['input']=law.describe()
    result['device']=device if not cpu else None
    result['search_seconds']=time.time()-t
    result['engine_version']=xp.__version__
    write_json(OUT/(shape+'.json'),result)
    print(shape,result['search_device'],len(result['cuts']),'tests',len(result['intervals']),'gaps',round(time.time()-t,2),'s',flush=True)

if __name__=='__main__':
    check_hashes(HERE/'protocol.sha256')
    ap=argparse.ArgumentParser()
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--devices',default='0',help='Comma-separated GPU indices')
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args()
    OUT=args.out.resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    devices=[int(v) for v in args.devices.split(',')]
    write_json(OUT/'run.json',dict(start=now(),cpu=args.cpu,devices=devices,source={p.name:sha(p) for p in (HERE/'search.py',HERE/'model.py')}))
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        tasks=[pool.submit(run,name,devices[i%len(devices)],args.cpu) for i,name in enumerate(SHAPES)]
        for t in tasks:t.result()
    print(now())


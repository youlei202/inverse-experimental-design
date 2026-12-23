"""Independent finite certificates for all solutions. Python 3.11+, no packages."""
import argparse
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING
from math import isqrt
from model import *

B=400
S=1<<B
def root_down(x):
    return isqrt((x.numerator<<(2*B))//x.denominator)

def floor_pow(base,n):
    x=S
    while n:
        if n&1:x=(x*base)>>B
        base=(base*base)>>B
        n>>=1
    return x

def dr(x):
    return D(x.numerator)/D(x.denominator)

def miss(n,p,k,coin,mode):
    """Directed bound for probability of failing to reject. No cancellation."""
    with localcontext() as c:
        c.prec=112
        c.rounding=mode
        base=dr(1-p)
        m=n
        pmf=D(1)
        while m:
            if m&1:pmf*=base
            base*=base
            m>>=1
        odds=dr(p/(1-p))
        out=D(0)
        for h in range(1,k):
            out+=pmf
            pmf=pmf*(n+1-h)*odds/h
        return out+pmf*dr(1-coin)

def prob(n,p,k,coin):
    lo=F(1)-F(miss(n,p,k,coin,ROUND_CEILING))
    hi=F(1)-F(miss(n,p,k,coin,ROUND_FLOOR))
    assert 0<lo<=hi<=1 and hi-lo<F(1,10**40)
    return lo,hi

def verify_test(law,entry):
    i,j,k,c,value=entry
    assert 0<=i<len(LENGTHS) and 0<=j<len(CUTS) and isinstance(k,int)
    n=LENGTHS[i]
    p,q=law.pair(i,j)
    coin=F(c)
    assert 0<=coin<=1 and 1<=k<=n and 0<p<q<1
    null=prob(n,p,k,coin)
    alt=prob(n,q,k,coin)
    assert null[1]<=A and alt[0]>=1-A, (entry,null,alt)
    assert abs(float(alt[0])-value)<1.e-9
    return dict(row=i,cut=j,k=k,coin=c,false_alarm=float(null[1]),power=float(alt[0]))

def verify_interval(law,entry,dedicated):
    """Integrate over the original atoms, splitting at both endpoints only."""
    row,left,right=entry
    n=LENGTHS[row]
    t=law.t[row]
    assert 0<=left<right<len(GRID)
    hi,lo=GRID[left],GRID[right]
    assert lo<CUTS[row]<hi
    ps=[x for x in law.p if x<lo]+[lo,hi]+[x for x in law.p if x>hi]
    qs=[law.g(x) for x in ps]
    affinity=0
    for a,b,c,d in zip(ps,ps[1:],qs,qs[1:]):
        p=b-a
        q=p+t*(d-c-p)
        affinity+=root_down(p*q)
    assert 0<affinity<S
    joint=floor_pow(affinity,n)
    # The required power is at least the OR test's power minus epsilon.
    beta=dedicated[row]-A
    assert beta>A
    threshold=root_down(A*beta)+root_down((1-A)*(1-beta))+2
    assert joint>threshold,entry
    # Invert the binary-affinity relation for a certified ceiling.
    h=F(joint,S)
    ceiling=F((root_down(A*h*h)+root_down((1-A)*(1-h*h))+2)**2,S*S)
    assert ceiling<beta
    return dict(row=row,left=left,right=right,run_length=n,lower_tail=float(lo),upper_tail=float(hi),
                affinity_lower=float(h),affinity_gap=float(F(joint-threshold,S)),
                power_ceiling=float(ceiling),power_required_at_least=float(beta),
                exclusion_margin=float(beta-ceiling))

def check(law,data):
    name=law.name
    assert data['input']==law.describe()
    # Check specification independently by interpolation of P,Q from cumulative masses.
    assert len(set(LENGTHS))==1537 and LENGTHS[0]==64 and LENGTHS[-1]==2**198
    assert len(set(GRID))==len(GRID) and set(law.p)<=set(GRID)
    assert law.p[0]==law.q[0]==0 and law.p[-1]==law.q[-1]==1
    assert all(1>x>0 for x in law.t)
    dedicated=[]
    for i,n in enumerate(LENGTHS):
        p,q=law.pair(i,i)
        assert p*n==A and q*n>=L
        assert prob(n,p,1,F(0))[1]<=A
        d=prob(n,q,1,F(0))[0]
        assert d>=F(24,25)
        dedicated.append(d)
    # Controls use only the first 64 observations. Their single flag
    # probabilities are unchanged for every run, hence no extrapolation.
    controls=[]
    for ctrl,q in [('fixed_pair',law.pair(0,0)[1]),('sufficient_bit',L/64)]:
        fa=prob(64,A/64,1,F(0))[1]
        power=prob(64,q,1,F(0))[0]
        assert fa<=A and power>=F(24,25) and power-A>A
        controls.append(dict(shape=name,control=ctrl,used=64,size=float(fa),power=float(power),
                             minimum_labels=2))
    deploy=[verify_test(law,v) for v in data['cuts']]
    gaps=[verify_interval(law,v,dedicated) for v in data['intervals']]
    cases=data['cases']
    assert len(cases)==193+16*KMAX
    seen=set()
    lines=[]
    regularity=[]
    for cc in cases:
        last=cc['last']
        k=len(cc['cover'])
        kind=cc['kind']
        assert last%8==0 and 0<=last<len(LENGTHS)
        key=kind,last,k
        assert key not in seen
        seen.add(key)
        if kind=='prefix':
            expected=list(range(last+1))
        else:
            assert kind=='menu' and last%96==0 and last and 1<=k<=KMAX
            expected=fixed_menu(last,k)
            assert len(set(expected))==k
        assert [deploy[id_]['row'] for id_ in cc['cover']]==expected
        intervals=[gaps[id_] for id_ in cc['pack']]
        assert len({w['row'] for w in intervals})==len(intervals)
        assert {w['row'] for w in intervals}<=set(expected)
        assert all(w['right']<=v['left'] for w,v in zip(intervals,intervals[1:]))
        m=len(intervals)
        nc=len({deploy[id_]['cut'] for id_ in cc['cover']})
        assert 1<=m<=nc<=k
        if kind=='prefix':
            regularity.append(dict(shape=name,log2_N=6+last//8,N=LENGTHS[last],n_lengths=k,
                                   necessary=m+1,feasible=nc+1,exact=int(m==nc)))
        for kk in (range(1,KMAX+1) if kind=='prefix' else [k]):
            # Upper bound by dedicated cuts or by the common construction.
            # For the bank maximum take min(kk,m) of the distinct witnesses.
            l,h=1+min(kk,m),1+min(kk,nc)
            lines.append(dict(shape=name,kind=kind,K=kk,log2_N=6+last//8,N=LENGTHS[last],
                           lower=l,upper=h,exact=int(l==h),bits_lower=(l-1).bit_length(),bits_upper=(h-1).bit_length()))
    assert len(lines)==KMAX*(193+16)
    return deploy,gaps,controls,lines,regularity,dedicated

def main(folder,write):
    if not __debug__:raise SystemExit("Run without -O")
    check_hashes(HERE/'protocol.sha256')
    if folder==OUT:check_hashes(HERE/'search.sha256')
    tables={key:[] for key in ['brackets','prefix','controls','tests','gaps']}
    for name in SHAPES:
        law=Law(name)
        data=json.loads((folder/(name+'.json')).read_text())
        deploy,gaps,controls,lines,prefix,dedicated=check(law,data)
        tables['brackets']+=lines
        tables['prefix']+=prefix
        tables['controls']+=controls
        tables['tests']+=[dict(shape=name,id=i,**v) for i,v in enumerate(deploy)]
        tables['gaps']+=[dict(shape=name,id=i,**v) for i,v in enumerate(gaps)]
        print(name,len(deploy),'deployments',len(gaps),'gap proofs, min dedicated',float(min(dedicated)),
              'min power',min(v['power'] for v in deploy),'min exclusion margin',
              min(v['exclusion_margin'] for v in gaps),flush=True)
        for kind in ('prefix','menu'):
            group=[l for l in lines if l['kind']==kind]
            print(kind,sum(l['exact'] for l in group),'of',len(group),'resolved',group[-1]['lower'],group[-1]['upper'],flush=True)
    for key,rows in tables.items():
        path=folder/(key+'.csv')
        if write:write_csv(path,rows)
        else:
            prev=read_csv(path)
            assert len(rows)==len(prev)
            for x,y in zip(prev,rows):
                assert set(x)==set(y)
                for k,v in y.items():
                    if isinstance(v,float):assert abs(float(x[k])-v)<1e-14
                    else:assert x[k]==str(v)
    print('All inputs, intervals, shared tests, workload selections and controls verified.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    main(args.out.resolve(),args.write)


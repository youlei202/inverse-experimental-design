"""Additional finite counts after the primary sweep. No change to the instruments."""
from model import *
from verify import S, root_down, floor_pow, prob, B
from math import isqrt
from fractions import Fraction as F
import argparse

THETA=F(2,5)
def fl(x):
    return S*x.numerator//x.denominator

def lower_bernoulli(mass,n):
    return F(floor_pow(fl(mass),n),S)

def alt_tail(w,t,p):
    return p+t*(w.g(p)-p)

def conditional_aff(w,t,n,cut,lump):
    # Condition on no quantile below cut. Collapse [cut,lump] if nonempty.
    points=[cut]+([lump] if lump>cut else [])+[x for x in w.p if x>lump]
    masses=[alt_tail(w,t,x) for x in points]
    aff=0
    for a,b,c,d in zip(points,points[1:],masses,masses[1:]):
        p=(b-a)/(1-cut)
        q=(d-c)/(1-masses[0])
        aff+=root_down(p*q)
    return floor_pow(aff,n)

def anchor(w,j):
    # If even free rejection on the more extreme tail cannot suffice,
    # success needs an interior cut in the specified interval.
    e=w.exps[j]
    n=2**e
    t=w.t[8*(e-6)]
    low=THETA*A/n
    high=THETA*A/(2**w.exps[j-1]) if j else F(1)
    np=lower_bernoulli(1-low,n)
    nq=lower_bernoulli(1-alt_tail(w,t,low),n)
    aa=A/np
    required=F(91,100)    # dedicated power >= .96, loss tolerance .05
    bb=1-(1-required)/nq
    h=conditional_aff(w,t,n,low,high)
    assert 0<aa<bb<1 and F(h*h,S*S)>aa
    assert h>root_down(aa*bb)+root_down((1-aa)*(1-bb))+2
    # Invert the affinity bound on the conditional test.
    y=F(h,S)
    conditional=F((root_down(aa*y*y)+root_down((1-aa)*(1-y*y))+2)**2,S*S)
    upper=1-nq*(1-conditional)
    assert upper<required
    return dict(shape=w.name,law='anchor',e=e,n=n,lo=str(low),hi=str(high),
                size_bound=.05,required=float(required),upper=float(upper),
                gap=float(required-upper),lambda_dual='',conditional_affinity=float(y))

def fulltest(w,n,t,p,r):
    # Full-data test: reject on any hit in the next tail r, or on >=36
    # observations in the current tail p. Evaluate the union via conditioning.
    def bounds(p,r):
        assert r<p
        lo,hi=prob(n,(p-r)/(1-r),36,F(0))
        v=prob(n,r,1,F(0))
        return 1-(1-v[0])*(1-lo),1-(1-v[1])*(1-hi)
    fa=bounds(p,r)[1]
    pw=bounds(alt_tail(w,t,p),alt_tail(w,t,r))[0]
    assert fa<=A
    return fa,pw

def pmfs(n,p,last):
    # Integer lower bounds scaled by 2^400. Rounding is always downward.
    a,b=p.numerator,p.denominator
    x=floor_pow(fl(1-p),n)
    for k in range(min(n,last)+1):
        yield x
        x=(x*(n-k)*a)//((k+1)*(b-a))

def overlap_terms(n,p,r,q,s,h):
    # (A+B, A) are nested counts for the tails with masses p and r.
    # Conditional on both counts, all remaining, less extreme readings
    # contribute at least h/S in product affinity.
    terms=[]
    for i,(p_i,q_i) in enumerate(zip(pmfs(n,p,96),pmfs(n,q,96))):
        for pa,qa in zip(pmfs(i,r/p,i),pmfs(i,s/q,i)):
            terms.append(((p_i*pa)>>B,(q_i*qa)>>B))
    def upper(scale):
        overlap=0
        for a,b in terms:
            a=a*scale.numerator//scale.denominator
            # Lower bound on 2*S times the overlap of the two submeasures.
            rad=(a+b)**2-((4*a*b*h*h)>>(2*B))
            overlap+=max(0,(a+b)-(isqrt(rad)+1))
        return 1+A*scale-F(overlap,2*S)
    return upper

def switch(w,j):
    e=w.exps[j]; n=2**(e+9)
    t=w.t[8*(e+9-6)]
    p=A/(2**e); r=THETA*p
    q=alt_tail(w,t,p); s=alt_tail(w,t,r)
    smaller=A/(2**w.exps[j+1])
    assert smaller<r<p
    # Check that the noncollapsed middle part is constant in likelihood ratio.
    assert (w.g(p)-w.g(r))/(p-r)==(w.g(p)-w.g(smaller))/(p-smaller)
    fa,pw=fulltest(w,n,t,p,smaller)
    h=conditional_aff(w,t,n,p,p)
    upper=overlap_terms(n,p,r,q,s,h)
    # Search a finite list of valid dual witnesses. The optimum is not needed.
    val,scale=min((upper(F(z,10)),F(z,10)) for z in range(10,24))
    assert val<pw-A,(e,float(val),float(pw-A))
    return dict(shape=w.name,law='transition',e=e+9,n=n,lo='0',hi=str(r),
                size_bound=float(fa),required=float(pw-A),upper=float(val),
                gap=float(pw-A-val),lambda_dual=str(scale),conditional_affinity=h/S)

def refine(folder,write):
    if not __debug__:raise SystemExit('Run without -O')
    if folder==OUT:check_hashes(HERE/'deployment.sha256')
    primary=read_csv(folder/'brackets.csv')
    rows=[]
    all_cuts=[]
    for name in SHAPES:
        w=Law(name)
        extra={}
        if name!='fine':
            for j,e in enumerate(w.exps):
                if e>198:break
                extra[e]=anchor(w,j)
                if e+9<=198:
                    extra[e+9]=switch(w,j)
            all_cuts.extend(extra.values())
            print(name,len(extra),'extra proofs, minimum margin',min(r['gap'] for r in extra.values()))
        for v in primary:
            if v['shape']!=name:continue
            u=dict(v)
            lo,hi,k,m=map(int,(v['lower'],v['upper'],v['K'],v['log2_N']))
            if name!='fine' and v['kind']=='prefix':
                j=max(i for i,e in enumerate(w.exps) if e<=m)
                knots=w.exps[:j+1]
                use=[extra[e] for e in knots]
                if knots[-1]+9<=m:use.append(extra[knots[-1]+9])
                assert len(set(z['n'] for z in use))==len(use)
                assert all(z['n']<=2**m for z in use)
                assert all(F(a['lo'])==F(b['hi']) for a,b in zip(use,use[1:]))
                assert all(F(z['lo'])<F(z['hi']) for z in use)
                lower=min(k,len(use))+1
                assert lo<=lower==hi
                u.update(lower=lower,exact=1,bits_lower=(lower-1).bit_length())
            u['initial_lower']=lo
            rows.append(u)
    for key,table in [('additional_witnesses',all_cuts),('refined',rows)]:
        path=folder/(key+'.csv')
        if write:write_csv(path,table)
        else:assert read_csv(path)==[{k:str(v) for k,v in x.items()} for x in table]
    print('All regular and irregular prefix maxima resolved. Additional grid points closed',
          sum(int(v['lower'])>int(v['initial_lower']) for v in rows))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    refine(a.out.resolve(),a.write)


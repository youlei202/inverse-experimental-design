"""Second, explicitly post-sweep bounds for the fine-grid instrument."""
from model import *
from verify import S, prob, root_down, B
from refine import lower_bernoulli,conditional_aff,alt_tail,pmfs
from math import isqrt,exp,log1p
import argparse

def cap(aa,h):
    y=F(h,S)
    if aa>=1 or y*y<=aa:return F(1)
    return min(F(1),F((root_down(aa*y*y)+root_down((1-aa)*(1-y*y))+2)**2,S*S))

def nohit(w,e,cut,high):
    n=LENGTHS[e]; t=w.t[e]
    pn=lower_bernoulli(1-cut,n)
    qn=lower_bernoulli(1-alt_tail(w,t,cut),n)
    h=conditional_aff(w,t,n,cut,high)
    return 1-qn*(1-cap(A/pn,h))

def proposed(n,p,r):
    # All probabilities in this proposal are rechecked with outward rounding.
    p=float(p); r=float(r)
    mass=exp(n*log1p(-p))
    cdf=0
    for i in range(256):
        cdf+=mass
        if cdf>=.9500000001:
            return i+1, max(0.,min(1.,(cdf-.9500000001)/mass))
        mass*=(n-i)*(p-r)/((1-p)*(i+1))
    raise ArithmeticError

def pair(w,row,coarse,fine):
    # Reject on any very rare hit, otherwise test the number of hits
    # in the adjacent group. All comparisons can be made from cut labels.
    assert coarse<=fine
    n=LENGTHS[row]; t=w.t[row]
    p=A/2**coarse; r=A/2**fine
    assert 0<r<=p<1
    if coarse==fine:
        k,c=proposed(n,p,F(0))
        return (prob(n,p,k,F(c))[1],prob(n,alt_tail(w,t,p),k,F(c))[0],k,c)
    k,c=proposed(n,p,r)
    def score(p,r):
        b=prob(n,(p-r)/(1-r),k,F(c))
        a=prob(n,r,1,F(0))
        return 1-(1-b[0])*(1-a[0]), 1-(1-b[1])*(1-a[1])
    fa=score(p,r)[1]
    pw=score(alt_tail(w,t,p),alt_tail(w,t,r))[0]
    assert fa<=A and 0<=c<=1 and k<=n
    return fa,pw,k,c

def middle_cap(w,row,lo,hi,scale):
    # The quantile between lo and hi is collapsed. We charge no overlap to
    # sequences entering [0,lo]. Count middle occurrences on the remainder.
    n=LENGTHS[row]; t=w.t[row]
    qlo=alt_tail(w,t,lo); qhi=alt_tail(w,t,hi)
    h=conditional_aff(w,t,n,hi,hi)
    pn=lower_bernoulli(1-lo,n); qn=lower_bernoulli(1-qlo,n)
    overlap=0
    for pp,qq in zip(pmfs(n,(hi-lo)/(1-lo),180),pmfs(n,(qhi-qlo)/(1-qlo),180)):
        a=int(scale*pp*pn)
        b=int(qq*qn)
        rad=(a+b)**2-((4*a*b*h*h)>>(2*B))
        overlap+=max(0,(a+b)-(isqrt(rad)+1))
    return 1+A*scale-F(overlap,2*S)

def pack(w):
    # A sequence of disjoint intervals with optional final open tail.
    a=9
    ub=nohit(w,0,A/2**a,F(1))
    assert ub<F(91,100)
    out=[dict(role='first',exp=6,lo=a,hi='one',dual='',upper=float(ub),required=.91)]
    for e in range(16,199,14):
        i=8*(e-6)
        bound=middle_cap(w,i,F(0),A/2**(e-7),F(3,2))
        assert bound<F(91,100)
        out.append(dict(role='end',exp=e,lo='zero',hi=e-7,dual='3/2',upper=float(bound),required=.91))
    for e in range(19,199,14):
        i=8*(e-6)
        fa,pw,_,_=pair(w,i,e-5,e+1)
        ub=middle_cap(w,i,A/2**(e+4),A/2**(e-10),F(53,100))
        assert ub<pw-A,(e,float(ub),float(pw-A))
        out.append(dict(role='inner',exp=e,lo=e+4,hi=e-10,dual='53/100',
                        upper=float(ub),required=float(pw-A)))
    return out

def lower(pack,m):
    choice=[x for x in pack if x['exp']<=m and x['role']!='end']
    finals=[x for x in pack if x['exp']<=m and x['role']=='end' and x['hi']==choice[-1]['lo']]
    choice+=finals
    assert len({x['exp'] for x in choice})==len(choice)
    assert all(x['lo']==y['hi'] for x,y in zip(choice,choice[1:]))
    return len(choice)+1

def certify(w):
    rows=[]
    for row,n in enumerate(LENGTHS):
        if row<=16:a=b=8
        else:
            a=8+10*((row-17)//80)
            b=a+10
        assert A/2**a in w.p and A/2**b in w.p
        fa,pw,k,c=pair(w,row,a,b)
        # Compare with an upper bound on the full optimum at t(n).
        # For t>t(n), loss need not be monotone. Use a stronger-signal
        # certificate if the computed power is below .95.
        top=F(1)
        split=0
        if pw<1-A:
            p=A/n
            # Partition the possible strengths, comparing the power at
            # the lower endpoint to a full-data cap at the upper endpoint.
            t0=w.t[row]
            lowpw=pw
            try:
                while lowpw<1-A and split<100:
                    split+=1
                    w.t[row]=min(F(1),t0*F(500+split,500))
                    high=nohit(w,row,p,p)
                    top=max(top if split>1 else F(0),high-(lowpw-pw))
                    assert high-lowpw<=A,(row,a,b,split,float(lowpw),float(high))
                    r1=A/2**a;r2=A/2**b
                    q1=alt_tail(w,w.t[row],r1);q2=alt_tail(w,w.t[row],r2)
                    if a==b:lowpw=prob(n,q1,k,F(c))[0]
                    else:lowpw=1-(1-prob(n,q2,1,F(0))[0])*(1-prob(n,(q1-q2)/(1-q2),k,F(c))[0])
                assert lowpw>=1-A
            finally:w.t[row]=t0
            top=max(top,1-lowpw+pw)
        assert top-pw<=A
        rows.append(dict(row=row,n=n,coarse=a,fine=b,k=k,coin=c,false_alarm=float(fa),
                         weakest_power=float(pw),loss_upper=float(top-pw),subintervals=split))
    return rows

def run(folder,write):
    if not __debug__:raise SystemExit('Run without -O')
    if folder==OUT:check_hashes(HERE/'deployment.sha256')
    w=Law('fine')
    gaps=pack(w)
    print('Fine lower at N=2^198',lower(gaps,198),flush=True)
    tests=certify(w)
    lines=read_csv(folder/'refined.csv')
    closed=0
    for x in lines:
        if x['shape']!='fine':continue
        k,m=int(x['K']),int(x['log2_N'])
        cuts={v[tag] for v in tests[:1+8*(m-6)] for tag in ('coarse','fine')}
        l=int(x['lower'])
        if x['kind']=='prefix':l=max(l,min(k+1,lower(gaps,m)))
        u=min(int(x['upper']),len(cuts)+1)
        assert l<=u
        closed+=int(l==u and x['exact']=='0')
        x.update(lower=l,upper=u,bits_lower=(l-1).bit_length(),bits_upper=(u-1).bit_length(),exact=int(l==u))
    print('Additional resolutions',closed,'worst loss ceiling',max(v['loss_upper'] for v in tests))
    for key,table in [('fine_gaps',gaps),('fine_rules',tests),('grid',lines)]:
        path=folder/(key+'.csv')
        if write:write_csv(path,table)
        else:assert read_csv(path)==[{k:str(v) for k,v in x.items()} for x in table]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    run(a.out.resolve(),a.write)


"""Finite distributions. All specification values are rational."""
import bisect
import csv
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
SHAPES=('regular','irregular','fine')
LENGTHS=tuple((8+b)*2**(e-3) for e in range(6,198) for b in range(8))+(2**198,)
A=F(1,20)
L=F(13,4)
# Descending null masses, first and last are the two exterior endpoints.
GRID=(F(1),)+tuple(A/2**e for e in range(0,241))+(F(0),)
CUTS=tuple(A/n for n in LENGTHS)
KMAX=24

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path,o):
    path.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')

def write_csv(path,rows):
    data=list(rows)
    with path.open('w',newline='') as h:
        f=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n')
        f.writeheader()
        f.writerows(data)

def read_csv(path):
    with path.open(newline='') as h:
        return list(csv.DictReader(h))

def save_hashes(path,files):
    path.write_text(''.join(f'{sha(p)}  {p.relative_to(HERE)}\n' for p in sorted(files)))

def check_hashes(path):
    for line in path.read_text().splitlines():
        key,name=line.split('  ',1)
        if sha(HERE/name)!=key:
            raise ValueError(f'file changed {name}')

class Law:
    def __init__(self,name):
        rng=random.Random(20261222)
        self.name=name
        exps=[6]
        vs=[F(1,2)]
        while exps[-1]<222:
            if name=='regular':
                gap,r=12,F(1,5)
            elif name=='irregular':
                gap,r=rng.randint(12,17),F(rng.randint(18,22),100)
            elif name=='fine':
                gap,r=1,F(7,8)
            else:
                raise ValueError(name)
            vs.append(vs[-1]*r)
            exps.append(exps[-1]+gap)
        self.exps=exps
        self.p=[F(0)]+[A/2**e for e in exps[::-1]]+[F(1)]
        self.q=[F(0)]+vs[::-1]+[F(1)]
        self.slopes=[(d-c)/(b-a) for a,b,c,d in zip(self.p,self.p[1:],self.q,self.q[1:])]
        assert all(x>y>0 for x,y in zip(self.slopes,self.slopes[1:]))
        self.t=[L/(n*self.g(A/n)) for n in LENGTHS]
        assert all(1>x>y>0 for x,y in zip(self.t,self.t[1:]))
        self.cq=tuple(self.g(u) for u in CUTS)
        self.gq=tuple(self.g(u) for u in GRID)
    def g(self,u):
        i=max(0,bisect.bisect_left(self.p,u)-1)
        return self.q[i]+(u-self.p[i])*self.slopes[i]
    def pair(self,row,cut):
        p=CUTS[cut]
        return p,p+self.t[row]*(self.cq[cut]-p)
    def describe(self):
        return dict(model=self.name,exponents=self.exps,atom_count=len(self.slopes),
                    P_tail=list(map(str,self.p)),Q_tail=list(map(str,self.q)))

def fixed_menu(last,k):
    if k==1:return [last]
    return [round(F(i*last,k-1)) for i in range(k)]


"""One acquisition. Measurement, immediate packing, then side-channel audit log."""
import argparse
import bisect
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
from device import Device
from sense import window

BASE=Path(__file__).resolve().parent
P=json.loads((BASE/'protocol.json').read_text())
WIDTH={'shared':1,'low':1,'high':1,'joint':2,'raw':3}

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def store(path,value):
    with path.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2,allow_nan=False)
        out.write('\n')

def schedule(name):
    config=P['runs'][name]
    rng=random.Random(config['seed'])
    n=P['alternative_trials_per_direction']
    for block in range(config['blocks']):
        seq=[('control',v) for v in 'L'+'M'*23+'H']+[('light','L')]*n+[('heavy','H')]*n
        rng.shuffle(seq)
        for i,(role,mode) in enumerate(seq):
            yield dict(block=block,slot=i,role=role,mode=mode,copies=rng.choice(P['loads'][mode]))

def encode(state,cuts):
    left,right=cuts
    lo=int(state<left)
    hi=int(state>=right)
    return dict(shared=lo+hi,low=lo,high=hi,joint=lo+2*hi,raw=state)

class Stream:
    def __init__(self,path,width):
        self.f=path.open('xb',buffering=0)
        self.width=width
        self.buf=self.n=0

    def append(self,value):
        if not 0<=value<2**self.width:
            raise ValueError(value)
        self.buf=(self.buf<<self.width)|value
        self.n+=self.width
        if self.n>=8:
            self.n-=8
            self.f.write(bytes([self.buf>>self.n]))
            self.buf&=(1<<self.n)-1

    def close(self):
        if self.n:
            self.f.write(bytes([self.buf<<(8-self.n)]))
        self.f.close()

def acquire(name,index,out,expected):
    stage='initial' if name=='calibration' else 'frozen'
    seal=BASE/(stage+'.json')
    if digest(seal)!=expected:
        raise ValueError('unexpected seal')
    manifest=json.loads(seal.read_text())
    for file,h in manifest['files'].items():
        if digest(BASE/file)!=h:
            raise ValueError(file)
    cuts=None
    if stage=='frozen':
        cuts=json.loads((BASE/'design.json').read_text())['cuts']
    out.mkdir(exist_ok=False,parents=True)
    d=Device(index,P['memory_mib_per_copy'])
    meta=dict(d.info)
    meta['uuid_hash']=hashlib.sha256(meta.pop('uuid').encode()).hexdigest()
    if meta['name']!='NVIDIA B200':
        raise ValueError(meta['name'])
    if stage=='frozen':
        same=meta['uuid_hash']==json.loads((BASE/'calibration'/'start.json').read_text())['device']['uuid_hash']
        if same!=(name=='same'):
            raise RuntimeError('wrong device')
    store(out/'start.json',dict(run=name,utc=utc(),device=meta,seal=expected))
    for k in P['warmup']:
        window(d,k)
        d.guard()
    streams={key:Stream(out/(key+'.bin'),w) for key,w in WIDTH.items()} if cuts else {}
    try:
        with (out/'audit.jsonl').open('x') as log:
            for tag in schedule(name):
                sensor=window(d,tag['copies'])
                state=bisect.bisect_right(P['cuts_mw'],sorted(p for t,p in sensor['polls'])[1])
                if streams:
                    # Only the sensor code and frozen thresholds reach the encoder.
                    for key,v in encode(state,cuts).items():
                        streams[key].append(v)
                temp=d.guard()
                log.write(json.dumps(dict(**tag,**sensor,temp=temp,utc=utc()),separators=(',',':'))+'\n')
                if tag['slot']==P['block_length']-1:
                    log.flush()
                    print(utc(),name,'block',tag['block']+1,flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    store(out/'end.json',dict(utc=utc(),files={p.name:digest(p) for p in out.iterdir()}))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('run',choices=list(P['runs']))
    arg.add_argument('index',type=int)
    arg.add_argument('destination',type=Path)
    arg.add_argument('seal')
    a=arg.parse_args()
    acquire(a.run,a.index,a.destination,a.seal)

"""Supplementary length-only control on the same two GPUs, using fresh inputs.

Use the original acquisition program and add a passive copy of the first
two labels of each run, taken from the packed records before the audit.
"""
from pathlib import Path
import json,time,sys,datetime,hashlib
import numpy as np
import acquire as ac
from settings import CARDS,PLANS,R
HERE=Path(__file__).resolve().parent
SEEDS={'A':340983,'B':912648}
SPECS=[(n,PLANS[0][1],k,6) for n,rate,k,m in PLANS]
def measure(card,folder):
    seed=SEEDS[card]
    index=CARDS[card][0]
    folder.mkdir(exist_ok=False,parents=True)
    data=ac.select(index)
    data.update(ac.env(),card=card,seed=seed,plans=SPECS,pilot=False,utc=time.time())
    (folder/'device.json').write_text(json.dumps(data,indent=2)+'\n')
    import cupy as cp
    original=ac.kernels
    for spec in SPECS:
        n,rate,k,m=spec
        starts=np.arange(2*k,dtype=np.int64)[:,None]*n+np.arange(2)
        words=cp.asarray(starts//16)
        shifts=cp.asarray((2*(starts%16)).astype('uint32'))
        first=[]
        def kernels(swap):
            probe,prepare,record,audit,summarize=original(swap)
            if swap:return probe,prepare,record,audit,summarize
            def record_with_copy(grid,block,args):
                record(grid,block,args)
                packed=args[1]
                first.append(((packed[words]>>shifts)&3).astype('uint8').get())
            return probe,prepare,record_with_copy,audit,summarize
        ac.kernels=kernels
        ac.collect(index,seed,folder,spec,R,False)
        assert len(first)==R
        np.savez_compressed(folder/str(n)/'prefix.npz',labels=np.stack(first))
    ac.kernels=original
    print('Complete',card,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='record-plan':
        with (HERE/'control.json').open('x') as out:
            files=['fixed.py','control.md','acquisition.json']
            json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                sha256={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in files}),
                out,indent=2)
            out.write('\n')
    else:
        measure(sys.argv[1],Path(sys.argv[2]))

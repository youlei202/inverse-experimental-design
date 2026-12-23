"""Verify the bundled certificates and summarize finite results, without a GPU."""
from model import *
import math, argparse, subprocess, sys
from fine import pair
from verify import prob

def run_checks():
    for name in ['protocol','search','deployment','followup','transition']:
        check_hashes(HERE/(name+'.sha256'))
    if (HERE/'bundle.sha256').exists():check_hashes(HERE/'bundle.sha256')
    for folder in (OUT,OUT/'cpu'):
        for script in ('verify','refine','fine'):
            subprocess.run([sys.executable,'-B',str(HERE/(script+'.py')),'--out',str(folder)],check=True)
    for script in ('replay','followup','transition'):
        subprocess.run([sys.executable,'-B',str(HERE/(script+'.py')),'--verify'],check=True)

def cpu_check():
    data=json.loads((OUT/'cpu_agreement.json').read_text())
    for name,d in data['matching'].items():
        assert d['cpu']==sha(OUT/'cpu'/name) and d['gpu']==sha(OUT/name)
        assert d['equal']==(d['cpu']==d['gpu'])==(name!='tests.csv')
    for name in SHAPES:
        cpu=json.loads((OUT/'cpu'/(name+'.json')).read_text())
        gpu=json.loads((OUT/(name+'.json')).read_text())
        assert all(cpu[tag]==gpu[tag] for tag in ('cases','intervals','input'))
    x,y=[read_csv(dir/'tests.csv') for dir in (OUT,OUT/'cpu')]
    assert len(x)==len(y)==11287
    assert all(v[k]==w[k] for k in ('row','cut','k','shape','id') for v,w in zip(x,y))
    diff={}
    for k in ('coin','power','false_alarm'):
        vals=[abs(float(v[k])-float(w[k])) for v,w in zip(x,y)]
        assert max(vals)<2e-14
        diff[k]=dict(different=sum(v!=0 for v in vals),largest=max(vals))
    return diff

def grid_checks():
    def table(name):
        r=read_csv(OUT/(name+'.csv'))
        data={(v['shape'],v['kind'],int(v['K']),int(v['log2_N'])):v for v in r}
        assert len(data)==len(r)==3*24*(193+16)
        return data
    final=table('grid')
    initial=table('brackets')
    results={}
    for name in SHAPES:
        w=Law(name)
        for k in range(1,25):
            for m in range(6,199):
                for kind in (['prefix','menu'] if m>6 and (m-6)%12==0 else ['prefix']):
                    z=(name,kind,k,m)
                    v=final[z]
                    l,h=int(v['lower']),int(v['upper'])
                    assert 2<=int(initial[z]['lower'])<=l<=h<=int(initial[z]['upper'])<=k+1
                    assert int(v['N'])==2**m and int(v['exact'])==int(l==h)
                    for tag in ('lower','upper'):
                        assert int(v['bits_'+tag])==(int(v[tag])-1).bit_length()
                        if kind=='prefix':
                            assert int(v[tag])==min(k+1,int(final[name,'prefix',24,m][tag]))
                    if kind=='prefix' and name!='fine':
                        assert l==h==1+min(k,1+sum(e+9<=m for e in w.exps))
        stats={}
        for kind in ('prefix','menu'):
            part=[z for z in final if z[:2]==(name,kind)]
            v=final[name,kind,24,198]
            stats[kind]=dict(count=len(part),resolved_initially=sum(int(initial[z]['exact']) for z in part),
                             resolved=sum(int(final[z]['exact']) for z in part),
                             at_24_198=[int(v[x]) for x in ('lower','upper')])
            if kind=='menu':
                stats[kind]['strictly_cheaper']=sum(int(final[z]['upper'])<int(final[name,'prefix',*z[2:]]['lower']) for z in part)
        stats['raw_symbols']=len(w.slopes)
        stats['min_bit_power']=min(float(prob(n,w.pair(i,i)[1],1,F(0))[0]) for i,n in enumerate(LENGTHS))
        results[name]=stats
    # Extra size check covers even the equal-cut branch in fine.pair().
    tests=read_csv(OUT/'fine_rules.csv')
    assert len(tests)==len(LENGTHS)
    w=Law('fine')
    for i,test in enumerate(tests):
        a,b=[int(test[u]) for u in ('coarse','fine')]
        assert a<=b and int(test['row'])==i
        fa,pw,k,c=pair(w,i,a,b)
        assert 0<fa<=A and 1<=k<=LENGTHS[i] and 0<=c<=1
        assert float(test['loss_upper'])<=.05 and float(test['false_alarm'])==float(fa)
    results['fine']['max_loss_upper']=max(float(t['loss_upper']) for t in tests)
    assert all(int(x['minimum_labels'])==2 for x in read_csv(OUT/'controls.csv'))
    return results

def replay_checks():
    seen={}
    out={}
    for name in ('mc','followup','transition'):
        records=read_csv(OUT/(name+'.csv'))
        modes={}
        for mode in ('wait','raw'):
            rows=[r for r in records if r.get('mode','raw')==mode]
            if not rows:continue
            local={}
            for r in rows:
                key=(r['stream'],r['n'])
                assert key not in seen
                num=int(r['trials'])
                assert name=='transition' or key not in local
                assert local.setdefault(key,num)==num
                err=abs(int(r['rejected'])/num-float(r['expected']))
                assert abs(err-float(r['absolute_error']))<1e-14
                limit=math.sqrt(math.log(2*len(records)/.01)/(2*num))
                assert abs(limit-float(r['simultaneous_bound']))<1e-14
                assert int(r['inside'])==int(err<=limit)
            seen.update(local)
            modes[mode]=dict(checks=len(rows),unique_trials=sum(local.values()),
                 raw_observations=sum(int(n)*num for (_,n),num in local.items()) if mode=='raw' else 0,
                 max_error=max(float(r['absolute_error']) for r in rows),bound=limit,
                 misses=sum(1-int(r['inside']) for r in rows))
        out[name]=modes
    totals={k:sum(r[k] for v in out.values() for r in v.values())
            for k in ('checks','unique_trials','raw_observations','misses')}
    assert totals['unique_trials']==sum(seen.values())
    out['total']=totals
    return out

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('--summarize',action='store_true',help='Only regenerate summary from already checked results')
    args=ap.parse_args()
    if not args.summarize:run_checks()
    data=dict(grid=grid_checks(),replay=replay_checks(),cpu_difference=cpu_check())
    if args.summarize:write_json(OUT/'summary.json',data)
    else:assert data==json.loads((OUT/'summary.json').read_text())
    print(json.dumps(data,indent=2,sort_keys=True))
    if not args.summarize:print('All archived certificates, bounds, replay counts and CPU comparisons verified.')


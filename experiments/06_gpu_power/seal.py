"""Write an exclusive local commitment using each input's exact bytes."""
import sys
from record import BASE, store, digest, utc

def commit(stage):
    paths=['protocol.json','device.py','sense.py','record.py','seal.py']
    if stage=='frozen':
        paths+=['initial.json','analyze.py','design.json','prediction.md']
        paths+=[str(x.relative_to(BASE)) for x in sorted((BASE/'calibration').iterdir())]
    elif stage!='initial':
        raise ValueError(stage)
    save=BASE/(stage+'.json')
    store(save,dict(utc=utc(),files={p:digest(BASE/p) for p in paths}))
    print(digest(save))

if __name__=='__main__':
    commit(sys.argv[1])

from pathlib import Path
import hashlib,datetime,json
p=Path(__file__).parent
files=['settings.py','acquire.py','probe.cu','load.cu','protocol.md','seal.py']
with (p/'acquisition.json').open('x') as out:
    json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   sha256={k:hashlib.sha256((p/k).read_bytes()).hexdigest() for k in files}),
              out,indent=2)
    out.write('\n')

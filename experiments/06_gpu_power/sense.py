"""One physical observation uses no class, schedule or task metadata."""
import time
from device import power

def window(device, copies):
    t0=time.monotonic_ns()
    e0=device.energy()
    polls=[]
    device_ns=late=0
    for j in range(1,181):
        device_ns+=device.batch(copies)
        end=t0+j*2_000_000
        gap=end-time.monotonic_ns()
        late+=int(gap<0)
        if gap>0:
            time.sleep(gap/1e9)
        if j in (100,140,180):
            polls.append([time.monotonic_ns()-t0,power(device)])
    e1=device.energy()
    elapsed=time.monotonic_ns()-t0
    if e1<e0:
        raise RuntimeError("Energy counter reset")
    return dict(polls=polls,energy_mj=[e0,e1],late=late,active_ns=device_ns,wall_ns=elapsed)

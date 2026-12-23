"""A short single-card memory workload. Driver API + NVML, via ctypes."""
import ctypes as C
import os
import subprocess
import time

def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")

def status(index):
    fields = ['uuid','pci.bus_id','name','memory.used','utilization.gpu','temperature.gpu','driver_version']
    text = subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu='+','.join(fields),
                                    '--format=csv,noheader,nounits'],text=True)
    return dict(zip(fields, map(str.strip, text.strip().split(',')), strict=True))

class Device:
    def __init__(self,index,mb=128):
        info=status(index)
        if int(info['memory.used'])>64 or int(info['utilization.gpu'])>5:
            raise RuntimeError('GPU busy, will not use it')
        if os.getenv('CUDA_VISIBLE_DEVICES') is not None:
            raise RuntimeError('Use absolute GPU index on an unrestricted host only')
        os.environ['CUDA_VISIBLE_DEVICES']=info['uuid']
        self.info = info
        self.n = n = C.CDLL('libnvidia-ml.so.1')
        self.c = c = C.CDLL('libcuda.so.1')
        self.h = C.c_void_p()
        checked(n.nvmlInit_v2)
        checked(n.nvmlDeviceGetHandleByUUID,info['uuid'].encode(),C.byref(self.h))
        checked(c.cuInit,0)
        dev = C.c_int()
        checked(c.cuDeviceGetByPCIBusId,C.byref(dev),info['pci.bus_id'].encode())
        self.ctx = C.c_void_p()
        checked(c.cuDevicePrimaryCtxRetain,C.byref(self.ctx),dev)
        checked(c.cuCtxSetCurrent,self.ctx)
        self.stream = C.c_void_p()
        checked(c.cuStreamCreate,C.byref(self.stream),1)
        self.events = [C.c_void_p(),C.c_void_p()]
        for e in self.events:
            checked(c.cuEventCreate,C.byref(e),0)
        self.size = C.c_size_t(mb * 2**20)
        self.a,self.b = C.c_uint64(),C.c_uint64()
        for p,v in [(self.a,37),(self.b,199)]:
            checked(c.cuMemAlloc_v2,C.byref(p),self.size)
            checked(c.cuMemsetD8_v2,p,v,self.size)
        checked(c.cuCtxSynchronize)
        self.guard()

    def energy(self):
        val=C.c_ulonglong()
        checked(self.n.nvmlDeviceGetTotalEnergyConsumption,self.h,C.byref(val))
        return val.value

    def guard(self):
        t=C.c_uint()
        checked(self.n.nvmlDeviceGetTemperature,self.h,0,C.byref(t))
        if t.value>=78:
            raise RuntimeError("Temperature stop")
        count=C.c_uint(16)
        buf=C.create_string_buffer(4096)
        checked(self.n.nvmlDeviceGetComputeRunningProcesses_v3,self.h,C.byref(count),C.byref(buf))
        if count.value!=1 or C.c_uint.from_buffer(buf).value!=os.getpid():
            raise RuntimeError("Lost exclusive access")
        return t.value

    def batch(self,count):
        c=self.c
        e0,e1=self.events
        checked(c.cuEventRecord,e0,self.stream)
        for _ in range(count):
            checked(c.cuMemcpyDtoDAsync_v2,self.b,self.a,self.size,self.stream)
        checked(c.cuEventRecord,e1,self.stream)
        checked(c.cuEventSynchronize,e1)
        ms=C.c_float()
        checked(c.cuEventElapsedTime,C.byref(ms),e0,e1)
        return round(ms.value*1_000_000)

class Field(C.Structure):
    _fields_=[('fieldId',C.c_uint),('scopeId',C.c_uint),('timestamp',C.c_longlong),
              ('latencyUsec',C.c_longlong),('valueType',C.c_int),('nvmlReturn',C.c_int),
              ('value',C.c_ulonglong)]

def power(device):
    # NVML_FI_DEV_POWER_INSTANT, GPU scope. Do not substitute power.draw.
    field=Field(186)
    checked(device.n.nvmlDeviceGetFieldValues,device.h,1,C.byref(field))
    if field.nvmlReturn or field.valueType!=1 or not 0<field.value<700000:
        raise RuntimeError("Bad NVML instant power")
    return field.value

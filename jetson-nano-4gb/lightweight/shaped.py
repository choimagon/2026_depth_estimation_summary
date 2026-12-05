from pathlib import Path
import os,sys,gc,zipfile,runpy,ctypes
import torch
from torch import nn
def load_shaped(name):
    torch._C._set_graph_executor_optimize(False)
    root=Path.cwd()/'weights'
    loaded=[None,None]
    def call(rgb,k):return loaded[1](torch.from_numpy(rgb).permute(2,0,1).cuda())
    def prepare(rgb,k,extra_warmup=True):
        h,w=rgb.shape[:2]
        shape='%dx%d'%(w,h)
        if shape==loaded[0]:return
        tag=name if shape=='640x480' else name+'-'+shape
        model_file=root/(tag+'.nano')
        if not model_file.exists():
            diff=root/(tag+'.diff')
            if not diff.exists():raise ValueError('no validated graph for '+shape)
        loaded[:]=[None,None]
        gc.collect();torch.cuda.empty_cache()
        if not model_file.exists():
            src=root/(tag+'.pt')
            previous=sys.argv
            try:
                sys.argv=['deltaarchive.py','unpack',str(root/(name+'.pt')),str(diff),str(src)]
                runpy.run_path('deltaarchive.py',run_name='__main__')
                sys.argv=['fixjit.py',tag]
                runpy.run_path('fixjit.py',run_name='__main__')
            finally:sys.argv=previous
            src.unlink()
        net=torch.jit.load(str(model_file),map_location='cuda:0').eval()
        loaded[:]=[shape,net]
        gc.collect()
        ctypes.CDLL('libc.so.6').malloc_trim(0)
        with torch.inference_mode():
            if extra_warmup:
                for _ in range(2):call(rgb,k)
        torch.cuda.synchronize()
    call.prepare=prepare
    return call

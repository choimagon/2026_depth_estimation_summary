"""Read the exact host and inference interpreter versions for the report."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
cpu = dict(line.split(':',1) for line in subprocess.check_output(['lscpu'],text=True).splitlines() if ':' in line)
kernel=platform.release()
os_release=platform.freedesktop_os_release()['PRETTY_NAME']
mem_bytes=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemTotal:')))*1024
nvml=ROOT.parent/'depth_est_test/vendor/nvidia-driver-595.99.02/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1'
gpu,driver,mib=(s.strip() for s in subprocess.check_output(
    ['nvidia-smi','--query-gpu=name,driver_version,memory.total',
     '--format=csv,noheader,nounits'],env={**os.environ,'LD_PRELOAD':str(nvml)},text=True).strip().split(','))
info={
    'cpu':cpu['Model name'].strip(),'cores':int(cpu['Core(s) per socket'])*int(cpu['Socket(s)']),
    'threads':int(cpu['CPU(s)']),'ram_bytes':mem_bytes,'gpu':gpu,'vram_mib':int(mib),'driver':driver,
    'os':os_release,'kernel':kernel,'python':platform.python_version(),'python_path':sys.executable,
    'torch':torch.__version__,'torch_cuda':torch.version.cuda,'root':str(ROOT),
}
(ROOT/'provenance/hardware.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(info,ensure_ascii=False))

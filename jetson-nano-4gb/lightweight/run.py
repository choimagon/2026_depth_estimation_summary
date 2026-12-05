import os, sys, time, json, gc, ctypes, traceback
from pathlib import Path
import cv2
import numpy as np
import torch

ctypes.CDLL("libc.so.6").prctl(4,0,0,0,0)
from loading import make
root=Path.cwd()
base=Path.home()/'mcslam-jetson-depth'
model=sys.argv[1]
manifest=json.loads((base/'inputs/samples.json').read_text())
cv2.setNumThreads(1)
torch.set_num_threads(2)
assert torch.cuda.get_device_capability()==(5,3)
print(time.strftime('%FT%T'),torch.cuda.get_device_name(),model,flush=True)
group_arg=os.environ.get('NANO_GROUP')
large_pro=model=='Depth-Pro-2-S' and group_arg in ('HAMMER','DDAD','ETH3D','1920x1080','3840x2160')
large_uni=model=='UniK3D-S' and group_arg in ('HAMMER','DDAD','ETH3D','1920x1080','3840x2160')
if os.environ.get('NANO_DISABLE_CUDNN')=='1' or large_pro or large_uni:torch.backends.cudnn.enabled=False
infer=make(model)
gc.collect()
ctypes.CDLL('libc.so.6').malloc_trim(0)

def read(row, size):
    image=cv2.imread(str(base/row['file']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=image.shape[:2]
    k=np.array(row['camera'],np.float32)
    if row['normalized']: k*=np.array([[w],[h],[1]],np.float32)
    if size:
        width,height=size
        cw,ch=min(w,round(h*width/height)),min(h,round(w*height/width))
        x,y=(w-cw)//2,(h-ch)//2
        image=cv2.resize(image[y:y+ch,x:x+cw],size,interpolation=cv2.INTER_AREA if width<=cw else cv2.INTER_LINEAR)
        k[0,2]-=x
        k[1,2]-=y
        k*=np.array([[width/cw],[height/ch],[1]],np.float32)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB),k

def measure(row,size):
    rgb,k=read(row,size)
    if hasattr(infer,"prepare"):infer.prepare(rgb,k,extra_warmup=not (size and row["role"]=="warmup"))
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        out=infer(rgb,k)
        if isinstance(out,torch.Tensor):out=out.detach().float().cpu().numpy()
    torch.cuda.synchronize()
    ms=(time.perf_counter()-start)*1000.
    out=out.squeeze()
    finite=np.isfinite(out)
    if model=='Depth-Pro-2-S':
        valid=(finite|np.isposinf(out)).all() and finite.any() and np.ptp(out[finite])>0
    else:
        valid=finite.all() and np.ptp(out)>0
    assert out.ndim==2 and valid,('invalid depth',out.shape,float(finite.mean()),int(np.isnan(out).sum()))
    if size==(640,480) and row["role"]=="warmup":
        np.save(str(root/"results"/(model+".control.npy")),out[::8,::8])
    if model in ('Depth-Pro-2-S','UniK3D-S'):
        print('frame',row['role'],row['id'],round(ms,1),flush=True)
    return ms

groups=[('dataset',ds,rows,None) for ds,rows in manifest.items()]
sizes=[(320,240),(640,360),(640,480),(960,540),(1280,720),(1920,1080),(3840,2160)]
groups += [('resolution','%dx%d'%size,manifest['ETH3D'],size) for size in sizes]
repeat_first=os.environ.get('NANO_REPEAT_FIRST')=='1'
selected=os.environ.get('NANO_GROUP')
if not selected and model in ('Depth-Pro-2-S','UniK3D-S'):selected='640x480'
if selected:groups=[g for g in groups if g[1]==selected]
if repeat_first:groups=[g for g in groups if g[:2]==('dataset','NYUv2')]
target=root/'results'/((model+'.steady') if repeat_first else model)
target=Path(str(target)+'.jsonl')
done=set()
if target.exists():
    for line in target.read_text().splitlines():
        r=json.loads(line)
        done.add((r['group'],r['name']))
for group,name,rows,size in groups:
    if (group,name) in done:continue
    try:
        for i in range(3 if group=="dataset" and name=="NYUv2" else 2 if size else 1):measure(rows[0],size)
        values=[measure(row,size) for row in rows[1:]]
        rec=dict(model=model,group=group,name=name,cudnn=torch.backends.cudnn.enabled,cuda_cache=os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING')!='1',ids=[r['id'] for r in rows[1:]],ms=values)
        with target.open('a') as f:f.write(json.dumps(rec)+'\n')
        print(name,round(sum(values)/len(values),1),flush=True)
    except Exception as err:
        print(name,repr(err),flush=True)
        traceback.print_exc()
        torch.cuda.empty_cache()
if repeat_first and model=='FlexDepth-Small':
    measure(manifest['ETH3D'][0],(640,480))

import os
import sys
import time
import json
import math
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
model_id = sys.argv[1]
cv2.setNumThreads(1)
torch.set_num_threads(2)
assert torch.cuda.get_device_capability() == (5, 3)
print('device', torch.cuda.get_device_name(), torch.__version__, flush=True)

def load_model():
    if model_id == 'Metric3D-V2-Small':
        sys.path.insert(0, str(ROOT/'models/Metric3D'))
        from mono.model.monodepth_model import DepthModel
        class Config(dict):
            __getattr__ = dict.__getitem__
        cfg = json.loads((ROOT/'metric-config.json').read_text(), object_hook=Config)
        net = DepthModel(cfg)
        state = torch.load(str(ROOT/'metric.pth'), map_location='cpu')['model_state_dict']
        miss, extra = net.load_state_dict(state, strict=False)
        assert set(miss) <= {'depth_model.encoder.mask_token'} and not extra
        del state
        net.cuda().eval()
        mean = np.array([123.675,116.28,103.53],np.float32)
        std = np.array([58.395,57.12,57.375],np.float32)
        def infer(rgb, camera):
            h,w = rgb.shape[:2]
            scale = min(336/h,588/w)
            rh,rw = int(h*scale),int(w*scale)
            image=cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_LINEAR)
            y,x=(336-rh)//2,(588-rw)//2
            pad=np.zeros((336,588,3),np.float32)
            pad[y:y+rh,x:x+rw]=(image-mean)/std
            tensor=torch.from_numpy(pad).permute(2,0,1)[None].cuda()
            with torch.cuda.amp.autocast():
                out=net.inference({'input':tensor})[0]
            depth=out.squeeze()[y:y+rh,x:x+rw].float()
            depth=F.interpolate(depth[None,None],(h,w),mode='bilinear',align_corners=False)[0,0]
            return (depth*(float(camera[0,0])*scale/1000.)).clamp(0,300)
        return infer
    if model_id == 'Omnidata-v2':
        sys.path[:0] = [str(ROOT/'vendor/timm045'),str(ROOT/'models/omnidata-inference/omnidata_tools/torch')]
        from modules.midas.dpt_depth import DPTDepthModel
        net=DPTDepthModel(backbone='vitb_rn50_384',num_channels=1)
        net.load_state_dict(torch.load('omni-state.pth',map_location='cpu'))
        for layer in net.modules():
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                layer.half()
        net.cuda().eval()
        def infer(rgb,camera):
            image=cv2.resize(rgb,(384,384),interpolation=cv2.INTER_CUBIC)
            tensor=(torch.from_numpy(image.transpose(2,0,1)).contiguous().float().div(255).cuda()*2-1)[None]
            with torch.cuda.amp.autocast():
                return net(tensor).clamp(0,1)
        return infer
    use_metric = model_id.endswith('hypersim')
    base = ROOT/'models/DAV2-inference'
    sys.path.insert(0,str(base/'metric_depth' if use_metric else base))
    from depth_anything_v2.dpt import DepthAnythingV2
    kw = dict(max_depth=20) if use_metric else {}
    net=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384],**kw)
    filename='depth_anything_v2_'+('metric_hypersim_' if use_metric else '')+'vits.pth'
    net.load_state_dict(torch.load(str(ROOT/'checkpoints'/filename),map_location='cpu'))
    net.cuda().eval()
    def infer(rgb, camera):
        h,w=rgb.shape[:2]
        size=max(98,round(448*min(h,w)/max(h,w)/14)*14)
        with torch.cuda.amp.autocast():
            return net.infer_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),input_size=size)
    return infer

import ctypes, gc
infer = load_model()
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
manifest=json.loads((ROOT/'inputs/samples.json').read_text())
for dataset, frames in manifest.items():
    for frame in frames:
        bgr=cv2.imread(frame['file'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2]
        cam=np.array(frame['camera'],np.float32)
        if frame['normalized']:
            cam=(cam*np.array([[w],[h],[1]])).astype(np.float32)
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            out=infer(rgb,cam)
        if isinstance(out,torch.Tensor):
            out=out.float().detach().cpu().numpy()
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        assert out.squeeze().ndim==2 and np.isfinite(out).all() and np.ptp(out)>0,(dataset,frame['id'],out.shape)
        rec=dict(model=model_id,dataset=dataset,frame=frame['id'],role=frame['role'],ms=ms)
        with open(model_id+'.jsonl','a') as f: f.write(json.dumps(rec)+'\n')
    print(dataset,flush=True)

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

import ctypes
import gc

if model_id == 'Omnidata-v2':
    torch.backends.cudnn.enabled = False
infer = load_model()
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
frames = json.loads((ROOT/'inputs/samples.json').read_text())['ETH3D']
output = ROOT/'camera_fps_1204'/(model_id+'.jsonl')
sizes = [(320,240), (640,360), (640,480), (960,540), (1280,720), (1920,1080), (3840,2160)]

def camera_input(row, width, height):
    source = cv2.imread(str(ROOT/row['file']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w = source.shape[:2]
    crop_w = min(w,round(h*width/height))
    crop_h = min(h,round(w*height/width))
    x,y = (w-crop_w)//2,(h-crop_h)//2
    cropped = source[y:y+crop_h,x:x+crop_w]
    image = cv2.resize(cropped,(width,height),interpolation=cv2.INTER_AREA if width<=crop_w else cv2.INTER_LINEAR)
    camera = np.array(row['camera'],np.float32)
    if row['normalized']:
        camera *= np.array([[w],[h],[1]],np.float32)
    camera[0,2] -= x
    camera[1,2] -= y
    camera *= np.array([[width/crop_w],[height/crop_h],[1]],np.float32)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB),camera

def run(row,width,height):
    rgb,cam=camera_input(row,width,height)
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        depth=infer(rgb,cam)
        if isinstance(depth,torch.Tensor):
            depth=depth.detach().float().cpu().numpy()
    torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    assert depth.ndim==2 or depth.squeeze().ndim==2
    assert np.isfinite(depth).all() and np.ptp(depth)>0
    return elapsed

for _ in range(2):
    run(frames[0],640,480)
for w,h in sizes:
    print('start', model_id,w,h,flush=True)
    for _ in range(2):
        run(frames[0],w,h)
    for row in frames[1:]:
        ms=run(row,w,h)
        with output.open('a') as f:
            f.write(json.dumps(dict(model=model_id,w=w,h=h,id=row['id'],ms=ms))+'\n')
    print('done', model_id,w,h,flush=True)

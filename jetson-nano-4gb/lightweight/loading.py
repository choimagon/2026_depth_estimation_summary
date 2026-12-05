import os,sys,json
from pathlib import Path
import torch,cv2,numpy as np
from torch.nn import functional as F
ROOT=Path.cwd()
def make(name):
    if name=='LPCVC-Sailor-Moon':
        src=ROOT/'models/SailorMoon/DepthAnythingV2'
        sys.path.insert(0,str(src/'metric_depth'))
        from depth_anything_v2.dpt import DepthAnythingV2
        net=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
        net.load_state_dict(torch.load(str(src/'checkpoints/depth_anything_v2_SailorMoon_vits.pth'),map_location='cpu'),strict=True)
        net.cuda().eval()
        def infer(rgb,k):
            img=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_LINEAR)
            return net(torch.from_numpy(img).permute(2,0,1)[None].to('cuda',dtype=torch.float32))
        return infer
    from other_models import load_other
    return load_other(name)

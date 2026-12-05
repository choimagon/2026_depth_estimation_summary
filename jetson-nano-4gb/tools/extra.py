import json
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms import ToTensor,Normalize

def load_extra(name):
    if name.startswith('DepthART-S-') and not name.endswith('mobilenet'):
        from art import load_art
        return load_art(name)
    root=Path.cwd()/'weights'
    if name in ('Depth-Pro-2-S','UniK3D-S'):
        from shaped import load_shaped
        return load_shaped(name)
    cfg=json.loads((root/(name+'.json')).read_text())
    h,w=cfg['h'],cfg['w']
    model=torch.jit.load(str(root/(name+'.nano')),map_location='cuda:0').eval().cuda()
    norm=Normalize([.485,.456,.406],[.229,.224,.225])
    to_tensor=ToTensor()
    mean=np.array([.485,.456,.406],dtype='float32')
    std=np.array([.229,.224,.225],dtype='float32')
    def infer(rgb,k):
        if name=='DepthART-S-mobilenet':
            data=cv2.resize(rgb.astype(np.float32)/255,(w,h),interpolation=cv2.INTER_CUBIC)
            x=torch.from_numpy(((data-mean)/std).transpose(2,0,1).copy())[None].cuda()
            return F.interpolate(model(x),rgb.shape[:2],mode='bilinear',align_corners=True)
        image=Image.fromarray(rgb).resize((w,h),Image.BILINEAR if name=='Delta' else Image.LANCZOS)
        x=to_tensor(image)
        if name=='Delta':x=norm(x)
        out=model(x[None].cuda())
        return out[0] if name=="Delta" else out
    return infer

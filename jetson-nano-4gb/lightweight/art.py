import sys
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F

def attention(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None):
    assert not is_causal and dropout_p==0
    values=[]
    for start in range(0,q.shape[-2],128):
        scores=(q[...,start:start+128,:] @ k.transpose(-2,-1))*(scale or q.shape[-1]**-.5)
        if attn_mask is not None:
            mask=attn_mask if attn_mask.shape[-2]==1 else attn_mask[...,start:start+128,:]
            scores=scores.masked_fill(~mask,float('-inf')) if mask.dtype==torch.bool else scores+mask
        values.append(scores.softmax(dim=-1) @ v)
    return torch.cat(values,dim=-2)

def load_art(name):
    root=Path.cwd()
    variant=name.split('-')[-1]
    sys.path.insert(0,str(Path.home()/'mcslam-jetson-depth/vendor/timm045'))
    sys.path.insert(0,str(root/'models/DepthART'/('relative' if variant=='relative' else 'metric')))
    F.scaled_dot_product_attention=attention
    if variant=='relative':
        from infer_image import load_relative_model,MEAN,STD
        model,_=load_relative_model('S',str(root/'checkpoints/depthart/relative/depthart_relative_s_448.pth'),'cuda')
        def infer(rgb,k):
            im=cv2.resize(rgb.astype(np.float32)/255,(448,448),interpolation=cv2.INTER_CUBIC)
            x=torch.from_numpy(((im-MEAN)/STD).transpose(2,0,1).copy())[None].cuda()
            return F.interpolate(model(x),rgb.shape[:2],mode='bilinear',align_corners=True)
    else:
        from infer_image import load_model,preprocess
        target=(640,480) if variant=='indoor' else (448,448)
        model=load_model(str(root/('checkpoints/depthart/metric/depthart_metric_%s_s_448.pth'%variant)),'S',variant,'cuda')
        def infer(rgb,k):
            im,cam=preprocess(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),k,*target)
            return F.interpolate(model(im.cuda(),cam.cuda())[:,None],rgb.shape[:2],mode='bilinear',align_corners=True)
    return infer

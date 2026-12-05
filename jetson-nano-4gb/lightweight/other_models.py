import sys, math, json
from pathlib import Path
import torch,cv2,numpy as np
from torch.nn import functional as F
from PIL import Image
ROOT=Path.cwd()
def load_other(name):
    if name=='ZipDepth':
        path=ROOT/'models/ZipDepth'
        sys.path.insert(0,str(path))
        from zipdepth.inference.predictor import DepthInference
        runner=DepthInference(str(path/'checkpoints/zipdepth_base.pth'),device='cuda',use_half=False,input_size=384,warmup_iters=0)
        return lambda rgb,k:runner.infer_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if name.startswith('FD-Depth-'):
        is_nyu=name.endswith('NYU')
        h,w=(256,320) if is_nyu else (192,640)
        sys.path[:0]=[str(ROOT/'models/FD-Depth'),str(Path.home()/'mcslam-jetson-depth/models/DAV2-inference')]
        from networks.FDEncoder import FDEncoder,ModelSize
        from networks.FDDecoder import FDDecoder
        encoder=FDEncoder(in_channel=3,model_size=ModelSize.BASE,height=192,width=640)
        decoder=FDDecoder(encoder.channels,h,w,0.5 if is_nyu else 15.)
        class Net(torch.nn.Module):pass
        wrapper=Net()
        wrapper.models=torch.nn.ModuleDict({'encoder':encoder,'decoder':decoder})
        state=torch.load(str(ROOT/'models/FD-Depth/workspace/checkpoint'/name.split('-')[-1]/'FDDepth.pth'),map_location='cpu')
        wrapper.load_state_dict({k:v for k,v in state.items() if not k.endswith(('.total_ops','.total_params'))},strict=True)
        wrapper.cuda().eval()
        mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
        std=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
        def infer(rgb,k):
            image=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_LINEAR)
            x=torch.from_numpy(image).permute(2,0,1).to('cuda',dtype=torch.float32)[None]/255
            return decoder(encoder((x-mean)/std)).clamp(math.log(.1),math.log(10 if is_nyu else 100)).exp()
        return infer
    if name=='Distill-Any-Depth-Small':
        sys.path.insert(0,str(ROOT/'models/DistillAnyDepth/distillanydepth'))
        from depth_anything_v2.dpt import DepthAnythingV2
        net=DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384])
        net.load_state_dict(torch.load(str(ROOT/'weights/distill.pth'),map_location='cpu'),strict=True)
        net.cuda().eval()
        def infer(rgb,k):
            tensor,original=net.image2tensor(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),518)
            disp,_=net(tensor)
            return F.interpolate(disp,original,mode='bilinear',align_corners=True)
        return infer
    from extra import load_extra
    return load_extra(name)

import os,sys,inspect,json,traceback,warnings
from pathlib import Path
import torch,numpy as np,cv2
from torch import nn
from torch.nn import functional as F
root=Path.home()/'depth_est_light_2025'
out=Path.home()/'nano-depth-exports'
sys.path.insert(0,str(root/'scripts'))
import adapters
name=sys.argv[1]
w,h=map(int,sys.argv[2].split('x'))
adapters.DEVICE=torch.device('cpu')
torch.set_num_threads(2)
infer=adapters.create(json.loads((root/'scripts/models.json').read_text())[name])
model=inspect.getclosurevars(infer).nonlocals['model'].eval()
# Use a single explicit native input size for this compatibility test.
rgb=cv2.cvtColor(cv2.resize(cv2.imread(str(root/'data/eval/NYUv2/00000/image.jpg')),(w,h)),cv2.COLOR_BGR2RGB)
x=torch.from_numpy(rgb).permute(2,0,1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=model
    def forward(self,x):
        if name=='UniK3D-S':return self.model.infer(rgb=x,camera=None,rays=None,normalize=True)['depth']
        mean=x.new_tensor([.485,.456,.406],dtype=torch.float32).view(3,1,1)
        std=x.new_tensor([.229,.224,.225],dtype=torch.float32).view(3,1,1)
        return self.model.infer((x.float()/255.-mean)/std)['depth']
net=Net().eval()
if name=='Depth-Pro-2-S':
    original=model.fov.input_size
    model.fov.input_size=lambda h,w:original(int(h),int(w))
else:
    import unik3d.models.unik3d as module
    from unik3d.layers.grad_choker import GradChoker
    GradChoker.forward=lambda self,x:x
    original=module.get_resize_factor
    module.get_resize_factor=lambda shape,*args: original(tuple(map(int,shape)),*args)
    padding=module.get_paddings
    module.get_paddings=lambda shape,*args: padding(tuple(map(int,shape)),*args)
with torch.inference_mode():
    actual=infer(rgb,None)
    native_resize=F.interpolate
    kernels={}
    def resample(tensor,size=None,scale_factor=None,mode='nearest',align_corners=None,recompute_scale_factor=None,antialias=False):
        if not antialias:return native_resize(tensor,size,scale_factor,mode,align_corners,recompute_scale_factor)
        assert mode=='bilinear' and not align_corners
        oh,ow=map(int,tensor.shape[-2:]);nh,nw=map(int,size)
        if (oh,ow)==(nh,nw):return tensor
        def mat(i,o):
            basis=torch.eye(i).reshape(i,1,1,i).expand(i,1,2,i)
            return native_resize(basis,(2,o),mode='bilinear',align_corners=False,antialias=True)[:,0,0,:].contiguous()
        if (oh,ow,nh,nw) not in kernels:kernels[oh,ow,nh,nw]=mat(oh,nh).T.contiguous(),mat(ow,nw)
        a,b=kernels[oh,ow,nh,nw];return (a@tensor)@b
    def portable_attn(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
        assert not is_causal and attn_mask is None and dropout_p==0 and not kw
        return torch.cat([((part@k.transpose(-2,-1))*int(q.shape[-1])**-.5).softmax(-1)@v for part in q.split(128,-2)],-2)
    F.interpolate=resample
    F.scaled_dot_product_attention=portable_attn
    torch.testing.assert_close(actual,net(x),rtol=.005,atol=.0005,equal_nan=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',torch.jit.TracerWarning)
        script=torch.jit.trace(net,x,strict=False,check_trace=False)
    for inp in [x,x.flip(-1)]:
        torch.testing.assert_close(net(inp),script(inp),equal_nan=True)
    script.save(str(out/(name+'-'+sys.argv[2]+'.pt')))
print('verified',sys.argv[2],flush=True)

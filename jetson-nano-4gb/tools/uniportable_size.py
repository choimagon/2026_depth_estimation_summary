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
import importlib
dec=importlib.import_module('unik3d.models.decoder')
original_flat=dec.flat_interpolate
kernels={}
def portable_flat(t,old,new,antialias=False,mode='bilinear'):
    h,w=map(int,old); nh,nw=map(int,new)
    if (h,w)==(nh,nw):return t
    assert antialias and mode=='bilinear'
    def make_w(i,o):
        identity=torch.eye(i).view(i,1,1,i).expand(i,1,2,i)
        return F.interpolate(identity,(2,o),mode='bilinear',align_corners=False,antialias=True)[:,0,0,:].contiguous()
    if (h,w,nh,nw) not in kernels:
        kernels[h,w,nh,nw]=make_w(h,nh).T.contiguous(),make_w(w,nw)
    a,b=kernels[h,w,nh,nw]
    image=t.reshape(t.shape[0],h,w,-1).permute(0,3,1,2)
    y=(a @ image) @ b
    return y.reshape(t.shape[0],-1,nh*nw).permute(0,2,1).contiguous()
def portable_attn(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
    assert not is_causal and attn_mask is None and dropout_p==0 and not kw
    return torch.cat([((qc@k.transpose(-2,-1))*(int(q.shape[-1])**-.5)).softmax(-1)@v for qc in q.split(192,-2)],-2)
with torch.inference_mode():
    actual=infer(rgb,None)
    dec.flat_interpolate=portable_flat
    F.scaled_dot_product_attention=portable_attn
    torch.testing.assert_close(actual,net(x),equal_nan=True,rtol=0.002,atol=0.0002)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',torch.jit.TracerWarning)
        script=torch.jit.trace(net,x,strict=False,check_trace=False)
    for inp in [x,x.flip(-1)]:
        torch.testing.assert_close(net(inp),script(inp),equal_nan=True)
    script.save(str(out/(name+'-'+sys.argv[2]+'.pt')))
print('verified',sys.argv[2],flush=True)

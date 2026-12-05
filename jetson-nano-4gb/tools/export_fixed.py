import inspect,json,sys,os,traceback,warnings
from pathlib import Path
import numpy as np
import torch
from torch import nn
import cv2
warnings.filterwarnings('ignore',category=torch.jit.TracerWarning)
root=Path.home()/'depth_est_light_2025'
out=Path.home()/'nano-depth-exports'
sys.path.insert(0,str(root/'scripts'))
import adapters
adapters.DEVICE=torch.device('cpu')
torch.set_num_threads(2)
name=sys.argv[1]
entry=json.loads((root/'scripts/models.json').read_text())[name]
infer=adapters.create(entry)
vars=inspect.getclosurevars(infer).nonlocals
print('CLOSURE', list(vars),flush=True)
if name.startswith('FlexDepth'):
    h,w=vars['height'],vars['width']
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=vars['encoder']
            self.dec=vars['decoder']
        def forward(self,x):
            return self.dec(self.enc(x))[('disp',0)]
    net=Net()
elif name=='Delta':
    h,w=vars['shape']
    net=vars['model']
elif name=='DepthART-S-mobilenet':
    h=w=448
    net=vars['model']
else:raise ValueError(name)
net.eval()
img=cv2.imread(str(root/'data/eval/NYUv2/00000/image.jpg'))
x=torch.from_numpy(cv2.resize(img,(w,h)).copy()).permute(2,0,1).float()[None]/255
with torch.inference_mode():
    t=torch.jit.trace(net,x,check_trace=False,strict=False)
    for inp in (x,x.flip(-1)):
        y=net(inp); z=t(inp);torch.testing.assert_close(y,z,atol=1e-5,rtol=1e-4)
    t.save(str(out/(name+'.pt')))
    (out/(name+'.json')).write_text(json.dumps({'h':int(h),'w':int(w)}))
print('saved',name,h,w,flush=True)

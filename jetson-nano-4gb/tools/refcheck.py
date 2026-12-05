from pathlib import Path
import torch,cv2,sys,numpy as np,json
root=Path.home()/'depth_est_light_2025'
out=Path.home()/'nano-depth-exports'
sys.path.insert(0,str(root/'scripts'))
import adapters
name=sys.argv[1]
adapters.DEVICE=torch.device('cpu');torch.set_num_threads(2)
f=adapters.create(json.loads((root/'scripts/models.json').read_text())[name])
with torch.inference_mode():
    y=f(cv2.cvtColor(cv2.imread(str(out/'control.png')),cv2.COLOR_BGR2RGB),None).squeeze().float().cpu().numpy()
np.save(str(out/(name+'.control.npy')),y[::8,::8])

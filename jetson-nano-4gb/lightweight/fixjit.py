import sys,re,zipfile
from pathlib import Path
for p in [Path('weights')/(n+'.pt') for n in sys.argv[1:]]:
    target=p.with_suffix('.nano')
    with zipfile.ZipFile(str(p)) as z,zipfile.ZipFile(str(target),'w') as out:
        for n in z.namelist():
            if n.endswith('.debug_pkl'): continue
            data=z.read(n)
            if n.endswith('/version') and int(data)>6: data=b'6\n'
            if n.endswith('.py'):
                s=data.decode().replace('torch.device("cpu")','torch.device("cuda:0")')
                s=re.sub(r'torch.pad\((\w+), (\[[^\]]+\]), "reflect"\)',r'torch.reflection_pad2d(\1, \2)',s)
                s=s.replace('torch.scaled_dot_product_attention(q, k, v)', 'torch.matmul(torch.softmax(torch.mul(torch.matmul(q, torch.transpose(k, -1, -2)), torch.pow(float(torch.size(q, -1)), -0.5)), -1), v)')
                if p.stem in ('Depth-Pro-2-S','UniK3D-S'):
                    s=re.sub(r'torch.scaled_dot_product_attention\((\w+), (\w+), (\w+)\)',r'torch.matmul(torch.softmax(torch.mul(torch.matmul(\1, torch.transpose(\2, -1, -2)), torch.pow(float(torch.size(\1, -1)), -0.5)), -1), \3)',s)
                    if p.stem=='Depth-Pro-2-S':s=re.sub(r'torch._upsample_bilinear2d_aa\((\w+), \[480, 640\], False, None\)',r'\1',s)
                s=re.sub(r'torch.pad\((\w+), (\[[^\]]+\]), "constant", ([-.0-9]+)\)',r'torch.constant_pad_nd(\1, \2, \3)',s)
                s=re.sub(r'torch.pad\((\w+), (\[[^\]]+\]), "replicate"\)',r'torch.replication_pad2d(\1, \2)',s)
                if p.stem.startswith('Depth-Pro-2-S') and '/depth_pro_2/network/fov' in n:
                    s=re.sub(r'(?m)^( +\w+ = )(torch.cat\(.+\))$',r'\1torch.to(\2, 6)',s)
                data=s.encode()
            out.writestr(n,data)

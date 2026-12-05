import sys,zipfile,json
from pathlib import Path
def index(z):
 return {n.split('/',1)[1]:n for n in z.namelist()}
cmd,base,patch,final=sys.argv[1:]
if cmd=='pack':
 with zipfile.ZipFile(base) as b,zipfile.ZipFile(final) as f,zipfile.ZipFile(patch,'w',zipfile.ZIP_DEFLATED) as out:
  bi=index(b);fi=index(f);out.writestr('index',json.dumps(list(fi)))
  for k,n in fi.items():
   if k not in bi or f.getinfo(n).CRC!=b.getinfo(bi[k]).CRC:out.writestr('add/'+k,f.read(n))
else:
 with zipfile.ZipFile(base) as b,zipfile.ZipFile(patch) as p,zipfile.ZipFile(final,'w') as f:
  bi=index(b);pi=set(p.namelist())
  for k in json.loads(p.read('index')):
   f.writestr('archive/'+k,p.read('add/'+k) if 'add/'+k in pi else b.read(bi[k]))

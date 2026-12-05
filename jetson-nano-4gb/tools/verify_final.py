import json,sys,zipfile,re
from pathlib import Path
from collections import defaultdict
from math import isclose
from statistics import mean
from openpyxl import load_workbook
from urllib.parse import unquote
d=Path(__file__).parent
path=d.parent
out=next(path.glob('Jetson*실측.xlsx'))
doc=(path/'README.md').read_text()
with zipfile.ZipFile(out) as z:assert z.testzip() is None
wb=load_workbook(out,read_only=True,data_only=True)
base=load_workbook(d.parent/'legacy-tools/base.xlsx',read_only=True,data_only=True)
for s in base:
 assert list(s.values)==list(wb[s.title].values),s.title
raw=defaultdict(list)
for m,g,n,i,t in list(wb['통합 프레임별 실측'].values)[1:]:
 assert t>0
 raw[m,g,n].append(float(t))
avg=list(wb['기법별 평균'].values)[1:]
assert len(avg)==len(set(r[0] for r in avg))
for m,n,f,t in avg:
 times=[x for (model,g,_),v in raw.items() if model==m and g=='데이터셋' for x in v]
 assert len(times)==n
 if n==40:
  assert isclose(mean(times),t,rel_tol=1e-12) and isclose(1000/t,f,rel_tol=1e-12)
  assert '| %s | %.2f | %s |'%(m,f,format(t,',.1f')) in doc
 else:assert f is None and t is None
for title,fps in [('이미지 크기별 FPS',True),('이미지 크기별 ms',False)]:
 rows=list(wb[title].values)
 for m,*vals in rows[1:]:
  for n,v in zip(rows[0][1:],vals):
   times=raw[m,'해상도',n.replace('×','x')]
   if not times:assert v is None
   else:
    assert len(times)==5 and isclose(v,1000/mean(times) if fps else mean(times),rel_tol=1e-12)
for link in re.findall(r'\[[^\]]+\]\(([^)]+)\)',doc):
 if not link.startswith('http'):assert (path/unquote(link)).is_file()
assert ';' not in doc and '；' not in doc
print('verified',len(avg),'models',sum(len(v) for v in raw.values()),'frame measurements')

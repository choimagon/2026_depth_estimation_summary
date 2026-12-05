from pathlib import Path
from collections import defaultdict
from statistics import mean
from urllib.parse import quote
import sys,json,math,os
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from zipfile import ZipFile
d=Path(__file__).parent
dest=d.parent
md=dest/'README.md'
excel=next(dest.glob('Jetson*실측.xlsx'))
sources={}
lowmem_groups=defaultdict(list)
no_cache=defaultdict(list)
for p in (dest/'legacy').glob('*.jsonl'):
 for r in map(json.loads,p.read_text().splitlines()):
  if r['role']=='timed':sources.setdefault((r['model'],'dataset',r['dataset']),[]).append((r['frame'],r['ms']))
for p in (dest/'legacy/camera_fps_1204').glob('*.jsonl'):
 for r in map(json.loads,p.read_text().splitlines()):
  sources.setdefault((r['model'],'resolution',f"{r['w']}x{r['h']}"),[]).append((r['id'],r['ms']))
for p in sorted((dest/'lightweight/results').glob('*.jsonl'),key=lambda p:'.steady.' in p.name):
 for r in map(json.loads,p.read_text().splitlines()):
  key=(r['model'],r['group'],r['name'])
  if r.get('cuda_cache') is False:no_cache[r['model']].append(r['name'])
  if r.get('cudnn') is False:lowmem_groups[r['model']].append(r['name'])
  assert (key not in sources or ('.steady.' in p.name and key[1:]==('dataset','NYUv2'))) and len(r['ms'])==len(r['ids'])==5
  sources[key]=list(zip(r['ids'],r['ms']))
sizes=['320x240','640x360','640x480','960x540','1280x720','1920x1080','3840x2160']
ds=['NYUv2','iBims-1','HAMMER','KITTI','DDAD','DIODE','ETH3D','TUM-fr3-walking_xyz']
for (m,g,n),rows in sources.items():
 assert len(rows)==len(set(k for k,v in rows))==5 and all(math.isfinite(v) and v>0 for k,v in rows)
 assert [k for k,v in rows]==[k for k,v in sources[('DA-V2-Small',g,n)]]
elapsed=lambda rows:mean(v for k,v in rows) if rows else None
models=set(k[0] for k in sources)
data={m:sum((sources.get((m,'dataset',n),[]) for n in ds),[]) for m in models}
order=sorted(models,key=lambda m:(len(data[m])!=40,elapsed(data[m]) or float('inf')))
camera=lambda m,n:elapsed(sources.get((m,'resolution',n),[]))
display=lambda m:{'DA-V2-Small':'Depth Anything V2 Small','DA-V2-Small-hypersim':'Depth Anything V2 Small Hypersim','Metric3D-V2-Small':'Metric3D v2 Small','Omnidata-v2':'Omnidata v2'}.get(m,m)
fmt=lambda x,dec=2:format(x,f',.{dec}f') if x is not None else '—'
fps=lambda ms:1000/ms if ms else None
conditions=json.loads((d/'notes.json').read_text())
for m,names in sorted(lowmem_groups.items()):
 conditions['methods'].append(f'{m}의 {", ".join(names)} 조건은 보드 메모리 한도에서 실행하기 위해 cuDNN을 끄고 같은 FP32 가중치로 측정했다.')
for m,names in sorted(no_cache.items()):
 conditions['methods'].append(f'{m}의 {", ".join(names)} 조건은 해제된 GPU 메모리를 즉시 반환하도록 PyTorch CUDA 메모리 캐시도 껐다.')
notes=conditions['missing']
old=(dest/'legacy-tools/base.md').read_text()
ncomplete=sum(len(data[m])==40 for m in order)
summary=[['기법·체크포인트','측정 장수','평균 FPS','평균 ms/장']]
cameras=[['기법·체크포인트']+[s.replace('x','×') for s in sizes]]
for m in order:
 n=len(data[m]);v=elapsed(data[m]) if n==40 else None
 summary.append([display(m),n,fps(v),v])
 cameras.append([display(m)]+[fps(camera(m,s)) for s in sizes])
mdlines=['# Jetson Nano 단안 깊이 추정 속도 실측','','## 기법별 평균 속도','',f'2026년 12월 4~5일 Jetson Nano 4 GB에서 측정했다. 아래 평균은 모델마다 같은 8개 데이터셋에서 5장씩, 총 40장을 처리한 시간으로 계산했다. 배치 크기는 1이다. 입력 전처리, GPU 추론, 모델별 후처리와 CPU 결과 반환을 포함한다.','', '| 기법·체크포인트 | 평균 FPS | 평균 ms/장 |','|---|---:|---:|']
for m,n,f,t in summary[1:]:
 if n==40:mdlines.append(f'| {m} | {fmt(f)} | {fmt(t,1)} |')
common_ds=[k for k in ds if all((m,'dataset',k) in sources for m in order)]
common_rows=None
if 0<len(common_ds)<len(ds):
 sample_n=5*len(common_ds)
 common_rows=[['기법·체크포인트','공통 측정 장수','평균 FPS','평균 ms/장']]
 for m in order:
  vals=sum((sources[m,'dataset',n] for n in common_ds),[])
  t=elapsed(vals)
  common_rows.append([display(m),len(vals),fps(t),t])
 common_rows=[common_rows[0]]+sorted(common_rows[1:],key=lambda r:r[3])
 mdlines+=['',f'## 전체 기법 공통 {sample_n}장 평균','',f'모든 기법이 처리한 데이터셋은 {", ".join(common_ds)}다. 아래 표는 각 기법의 같은 {sample_n}장만 다시 집계해, 40장 측정을 마치지 못한 기법까지 비교한다.','','| 기법·체크포인트 | 평균 FPS | 평균 ms/장 |','|---|---:|---:|']
 for m,n,f,t in common_rows[1:]:mdlines.append(f'| {m} | {fmt(f)} | {fmt(t,1)} |')
mdlines+=['','## 입력 이미지 크기별 FPS','','같은 ETH3D 장면 5장을 각 해상도로 만들어 측정했다. 각 열은 모델에 전달한 RGB 이미지의 가로×세로 크기다. 고정 입력 모델은 이후 각자 정해진 크기로 리사이즈한다. 4K 입력은 가로 2,048픽셀 원본을 확대해 만들었다. 카메라 촬영, 파일 읽기, 디코딩과 시험용 이미지 생성 시간은 제외했다.','','| '+' | '.join(cameras[0])+' |','|---|'+'---:|'*len(sizes)]
for row in cameras[1:]: mdlines.append('| '+row[0]+' | '+' | '.join(fmt(x) for x in row[1:])+' |')
camera_ms=[cameras[0]]+[[display(m)]+[camera(m,n) for n in sizes] for m in order]
mdlines+=['','<details>','<summary>이미지 크기별 평균 처리 시간(ms/장)</summary>','', '| '+' | '.join(cameras[0])+' |','|---|'+'---:|'*len(sizes)]
for row in camera_ms[1:]:mdlines.append('| '+row[0]+' | '+' | '.join(fmt(x,1) for x in row[1:])+' |')
mdlines+=['','</details>']
mdlines+=['','기존 모델은 데이터셋별 첫 장으로 1회 예열했다. 추가 모델은 최초 실행 시 초기화와 그래프 최적화 시간을 줄이기 위해 NYUv2 첫 장을 3회 예열하고, 이후 각 데이터셋은 1회, 각 해상도는 2회 예열했다. 예열을 제외하고 각 프레임의 시작과 끝에서 CUDA를 동기화했다. FPS는 전체 본측정 장수를 총 처리 시간(초)으로 나눈 값이다. 대시는 해당 조건에서 유효한 실측값을 확보하지 못한 경우다.','',old.split('## 측정 장비')[1].split('## 측정 방법과 모델별 조건')[0].strip()]
mdlines[-1]='## 측정 장비\n\n'+mdlines[-1]
mdlines+=['','## 실행 조건 및 측정 범위','',*conditions['methods'],'']
for m,reason in notes.items():mdlines.append(f'- **{m}** · {reason}')
mdlines+=['','## 12월 4일 측정 상세','','기존 네 모델의 데이터셋별 결과와 당시 실행 조건을 아래에 보존했다.','',old.split('## 데이터셋별 속도')[1].split('## 측정 장비')[0].strip(),'','### 기존 모델 실행 조건','',old.split('| 모델 | 입력 및 실행 조건 |')[1].split('## 미측정')[0].strip(),'']
i=mdlines.index('### 기존 모델 실행 조건')+2
mdlines[i]='| 모델 | 입력 및 실행 조건 |\n'+mdlines[i]
mdlines += [old.split('## 미측정 체크포인트')[1].split('데이터셋별 속도 실험')[0].strip(),'',f'기법별 평균, 해상도별 FPS, 프레임별 측정값은 [Jetson Nano 깊이 추정 속도 실측 엑셀]({quote(excel.name)})에 수록했다.','']
content='\n'.join(mdlines)+'\n'+'## 실험 원자료\n\n[입력 RGB와 프레임 ID](inputs) · [기존 모델 측정 및 보드 코드](legacy) · [경량 모델 측정과 진단 로그](lightweight/results) · [추론 코드](lightweight) · [기준 출력](reference) · [가중치 파일 해시](checkpoints.sha256)\n\n2026년 12월 5일 22시 47분(KST)에 측정을 종료했다. 프레임별 원본 JSONL에는 각 조건에서 완료한 5장의 개별 시간이 들어 있다. 첫 데이터셋을 다시 예열해 측정한 모델은 같은 폴더의 `.steady.jsonl` 값을 집계에 사용했다.\n';assert ';' not in content and '；' not in content
wb=load_workbook(dest/'legacy-tools/base.xlsx')
def make(title,rows,pos,widths):
 s=wb.create_sheet(title,pos)
 for row in rows:s.append(row)
 s.freeze_panes='B2';s.auto_filter.ref=s.dimensions;s.sheet_view.showGridLines=False
 for c in s[1]:
  c.font=Font(name='맑은 고딕',bold=True,color='FFFFFF',size=10);c.fill=PatternFill('solid',fgColor='26475B');c.alignment=Alignment(vertical='center',wrap_text=True)
 s.row_dimensions[1].height=30
 for i,w in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=w
 for row in list(s.rows)[1:]:
  for c in row:
   if isinstance(c.value,float):c.number_format='#,##0.00'
 return s
make('기법별 평균',summary,0,[36,16,16,20])
make('이미지 크기별 FPS',cameras,1,[36]+[18]*7)
raw=[['기법·체크포인트','실험','데이터셋 또는 입력 크기','프레임 ID','ms/장']]
for m in order:
 for g,names in [('dataset',ds),('resolution',sizes)]:
  for n in names:
   for ident,v in sources.get((m,g,n),[]):raw.append([display(m),'데이터셋' if g=='dataset' else '해상도',n,ident,v])
make('통합 프레임별 실측',raw,2,[36,18,27,40,22])
make('통합 측정 조건',[['항목','조건 및 범위']]+[['모델 및 측정',s] for s in conditions['methods']]+list(notes.items()),3,[43,130])
make('이미지 크기별 ms',camera_ms,4,[36]+[18]*7)
if common_rows:make('전체 기법 공통 평균',common_rows,0,[36,22,16,20])
wb.active=0
from tempfile import TemporaryDirectory
work=TemporaryDirectory(dir=dest)
tmp=Path(work.name)/excel.name
wb.save(tmp)
with ZipFile(tmp) as z:assert z.testzip() is None
w2=load_workbook(tmp,read_only=True,data_only=True)
assert w2['통합 프레임별 실측'].max_row==len(raw) and w2['기법별 평균'].max_row==1+len(order)
assert all(s in w2.sheetnames for s in ['데이터셋별 요약','속도 비교','프레임별 시간','보드 및 측정 조건'])
w2.close()
import shutil
os.replace(tmp,excel)
work.cleanup()
md.write_text(content)
print('verified',ncomplete,'full model means',len(raw)-1,'timings',summary)

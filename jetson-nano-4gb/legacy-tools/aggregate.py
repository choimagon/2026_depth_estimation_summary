import json
import sys
import statistics
import tarfile
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
base=Path(__file__).resolve().parent
with tarfile.open(base/'sample.tar') as tar:
    manifest=json.load(tar.extractfile('inputs/samples.json'))
models=['DA-V2-Small','DA-V2-Small-hypersim','Metric3D-V2-Small','Omnidata-v2','moge-2-vits-normal','unidepth-v2-vits14','DA3-SMALL','DA3METRIC-LARGE']
reasons=json.loads((base/'status.json').read_text())
rows=[]
raw=[]
for model in models:
    path=base/(model+'.jsonl')
    results=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for dataset, frames in manifest.items():
        expected={f['id']:f['role'] for f in frames}
        used=[r for r in results if r['dataset']==dataset]
        assert len(used)==len({r['frame'] for r in used})
        assert all(r['model']==model and r['role']==expected[r['frame']] and r['ms']>0 for r in used)
        measured=[r['ms'] for r in used if r['role']=='timed']
        for r in used:
            raw.append([dataset,model,r['frame'],'예열' if r['role']=='warmup' else '본측정',r['ms']])
        complete=len(measured)==5 and len(used)==6
        avg=statistics.mean(measured) if complete else None
        rows.append([dataset,model,len(measured),1000/avg if complete else None,avg,'완료' if complete else reasons.get(model,'미측정')])
wb=Workbook()
tab=wb.active
tab.title='속도 비교'
tab.append(['데이터셋','체크포인트','측정 장수','FPS (장/초)','평균 처리 시간 (ms/장)','측정 상태'])
for ds in manifest:
    for row in rows:
        if row[0]==ds:tab.append(row)
info=wb.create_sheet('보드 및 측정 조건')
for row in [
    ['항목','실측 장비 및 조건'],
    ['보드','NVIDIA Jetson Nano Developer Kit (Tegra X1)'],
    ['CPU','ARM Cortex-A57 4코어, 운영체제 보고 최대 1.479 GHz'],
    ['GPU','NVIDIA Maxwell, CUDA 코어 128개, compute capability 5.3, 보드 설정 상한 921.6 MHz'],
    ['메모리','CPU·GPU 공유 4 GB LPDDR4, Linux MemTotal 4,059,236 KiB'],
    ['운영체제','Ubuntu 18.04.6 LTS (aarch64), L4T R32.7.1 (JetPack 4.6.1 대응)'],
    ['GPU 소프트웨어','CUDA 10.2, cuDNN 8.2.1, PyTorch 1.10.0, Python 3.6.9'],
    ['전력 설정','nvpmodel MAXN (모드 0), 동적 클록. 설정 상한과 실행 순간의 클록은 다를 수 있음.'],
    ['입력 선정','GTX 1660 SUPER 실험의 8개 데이터셋별 정렬 목록에서 첫 장부터 마지막 장까지 등간격으로 6장 선택. 첫 장은 예열, 5장은 본측정.'],
    ['시간 측정','batch 1, 모델별 순차 실행. 디코딩된 RGB에서 시작해 모델 전처리, GPU 전송·추론, 후처리, CPU 결과 반환까지 계측. 시작과 끝에 CUDA 동기화.'],
    ['제외 항목','파일 읽기·디코딩, 모델 로딩, 예열, 출력 유효성 확인 및 기록, 정확도 평가는 시간에서 제외.'],
    ['계산','ms/장은 5개의 경과 시간의 산술평균. FPS는 1000 ÷ 평균 ms/장. 전체 데이터셋 평균 또는 영상 파이프라인 FPS와 구분.'],
    ['Depth Anything V2','상대 깊이 Small, Hypersim 미터 깊이 Small. 긴 변 기준 448 설정, 14의 배수로 입력 크기 조정. FP16 자동 혼합 정밀도.'],
    ['Metric3D v2','ViT Small, 패딩 입력 336×588, 카메라 fx로 깊이 환산. FP16 자동 혼합 정밀도.'],
    ['Omnidata v2','DPT Hybrid, 384×384. 기본 cuDNN 실행은 메모리 부족으로 종료. 측정에는 cuDNN을 끄고 CUDA에서 합성곱·선형층 가중치를 FP16으로 미리 변환한 경량 메모리 설정을 사용했다.'],
    ['구버전 API 적응','Depth Anything V2에서 Compose 순차 호출과 antialias=False 보간을 PyTorch 1.10 구문으로 실행했다. Metric3D는 같은 병합 설정과 학습 가중치를 불러왔다. Omnidata는 체크포인트의 모델 가중치를 분리해 사용했다.'],
    ['가중치 확인','두 Depth Anything V2 가중치와 Metric3D 가중치는 GTX 장비 파일과 SHA-256을 대조했다. Omnidata 배포본 MD5는 1071266b8bfdb58cdcb490d6fcddedb0.'],
    ['모델 환경 요구','평가에 사용한 소스 리비전과 선언된 최소 Python·PyTorch 버전을 확인했다. 미측정 행은 현 환경에서 공식 실행 조건을 충족하지 못한 경우다.'],
    ['MoGe-2 공식 환경','https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/pyproject.toml'],
    ['UniDepthV2 공식 환경','https://github.com/lpiccinelli-eth/UniDepth/blob/8d8cfe4c7ee15297099983607febf0d4f32eb3d6/requirements.txt'],
    ['Depth Anything 3 공식 환경','https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/pyproject.toml'],
    ['측정일','2026-12-04 (KST)'],
    ['공식 하드웨어 사양','https://developer.nvidia.com/embedded/jetson-nano'],
    ['L4T 릴리스','https://developer.nvidia.com/embedded/linux-tegra-r3271']
]:info.append(row)
frames=wb.create_sheet('프레임별 시간')
frames.append(['데이터셋','체크포인트','원본 프레임 ID','구분','처리 시간 (ms)'])
for row in raw:frames.append(row)
for sheet,widths in [(tab,[25,27,14,15,26,76]),(info,[27,99]),(frames,[24,27,54,14,24])]:
    sheet.freeze_panes='C2' if sheet!=info else 'B2'
    sheet.sheet_view.showGridLines=False
    if sheet!=info:sheet.auto_filter.ref=sheet.dimensions
    for i,w in enumerate(widths,1):sheet.column_dimensions[get_column_letter(i)].width=w
    for cell in sheet[1]:
        cell.font=Font(name='맑은 고딕',size=10,bold=True,color='FFFFFF')
        cell.fill=PatternFill('solid',fgColor='20485B')
        cell.alignment=Alignment(vertical='center')
    sheet.row_dimensions[1].height=30
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment=Alignment(vertical='center',wrap_text=sheet==info or (sheet==tab and cell.column==6))
            if isinstance(cell.value,float):cell.number_format='0.00'
        sheet.row_dimensions[row[0].row].height=45 if sheet==info else (32 if sheet==tab else 18)
matrix=wb.create_sheet('데이터셋별 요약',0)
ok=[model for model in models if any(r[1]==model and r[3] is not None for r in rows)]
matrix.cell(1,1,'Jetson Nano | 깊이 추정 속도')
matrix.merge_cells(start_row=1,start_column=1,end_row=1,end_column=1+2*len(ok))
matrix.cell(2,1,'데이터셋')
matrix.merge_cells('A2:A3')
for i,model in enumerate(ok):
    column=2+2*i
    matrix.cell(2,column,model)
    matrix.merge_cells(start_row=2,start_column=column,end_row=2,end_column=column+1)
    matrix.cell(3,column,'FPS')
    matrix.cell(3,column+1,'ms/장')
for i,ds in enumerate(manifest,4):
    matrix.cell(i,1,ds)
    for j,model in enumerate(ok):
        match=next(r for r in rows if r[0]==ds and r[1]==model)
        for k,value in enumerate(match[3:5],2+j*2):
            cell=matrix.cell(i,k,value)
            cell.number_format='0.00'
            cell.alignment=Alignment(horizontal='center',vertical='center')
    matrix.row_dimensions[i].height=28
matrix.cell(13,1,'데이터셋별 예열 1장, 본측정 5장. batch 1. FPS = 1000 ÷ 평균 ms/장.')
matrix.cell(14,1,'전체 8개 체크포인트의 측정 상태와 미측정 사유는 ‘속도 비교’ 시트에 기록했다.')
for row in (13,14):
    matrix.merge_cells(start_row=row,start_column=1,end_row=row,end_column=1+len(ok)*2)
    matrix.row_dimensions[row].height=24
matrix.column_dimensions['A'].width=26
for i in range(len(ok)*2):matrix.column_dimensions[get_column_letter(i+2)].width=15
for i in range(1,4):
    matrix.row_dimensions[i].height=30
    for c in matrix[i]:
        c.fill=PatternFill('solid',fgColor='20485B' if i<3 else '367271')
        c.font=Font(name='맑은 고딕',size=12 if i==1 else 10,bold=True,color='FFFFFF')
        c.alignment=Alignment(horizontal='center',vertical='center')
matrix.freeze_panes='B4'
matrix.sheet_view.showGridLines=False
matrix.sheet_properties.pageSetUpPr.fitToPage=True
matrix.page_setup.orientation='landscape'
matrix.page_setup.fitToWidth=1
wb.active=0
wb.save(sys.argv[1])
check=load_workbook(sys.argv[1],read_only=True,data_only=True)
assert check['속도 비교'].max_row==65 and check['프레임별 시간'].max_row==len(raw)+1

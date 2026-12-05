"""Build independent Korean DOCX and per-dataset CSV files from a stable SQLite snapshot."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import mean
from shutil import copyfile

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

from metrics import METRICS_PROTOCOL
from oom_policy import oom_for, read_ooms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
SCRIPTS = ROOT/'scripts'
DATASETS = {
    'NYUv2': ('NYUv2','실내','공식 654장, MoGe GT 상한 5 m. 반사·투명부 등 배포 마스크 적용. Kinect RGB-D.',
              'https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html'),
    'iBims-1': ('iBims-1','실내','MoGe 평가 목록 100장 전체. RGB와 사전 등록한 지상 레이저 스캔.',
                'https://www.asg.ed.tum.de/photogrammetrie/ibims1/'),
    'HAMMER': ('HAMMER','실내','MoGe 평가 목록 775장 전체. 다중 센서 장비의 단일 RGB와 등록 GT.',
               'https://www.campar.in.tum.de/Chair/ProjectHammer'),
    'TUM-fr3-walking_xyz': ('TUM RGB-D','실내','공식 fr3/walking_xyz. 859 RGB·833 깊이 중 20 ms 미만 일대일 대응 827쌍. RGB 32장·깊이 6장 미대응. 최대 차이 6.168 ms. 원본 정합 Kinect와 Freiburg 3 내부표정.',
                            'https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download'),
    'KITTI': ('KITTI','실외','MoGe Eigen 652장 목록 전체. 주행 정류 RGB와 투영 LiDAR.',
              'https://www.cvlibs.net/datasets/kitti/'),
    'DDAD': ('DDAD','실외','MoGe 원본 검증 분할 균등 추출 1,000장. 배포 단계에서 차체 영역 잘림. 단일 RGB와 투영 LiDAR.',
             'https://github.com/TRI-ML/DDAD'),
    'DIODE': ('DIODE Outdoor','실외','검증 목록 771장 중 원본 devkit 장면·스캔 기준 야외 446장. 실내 325장 제외. 보정 시야의 RGB와 FARO 스캔.',
              'https://diode-dataset.org/'),
    'ETH3D': ('ETH3D Outdoor','실외','MoGe 454장 중 공식 야외 6장면 235장. 실내 219장 제외. 배포본 다운샘플 DSLR RGB와 스캔.',
              'https://www.eth3d.net/datasets'),
}
EDGE_DENSITY = {'NYUv2','DDAD','DIODE'}
TRAINING_FILL = 'D9D9D9'
TIME_HEADS = ('평균 ms/장 ↓', 'FPS 장/초 ↑')
ACCURACY = ('AbsRel % ↓','RMSE m ↓','MAE m ↓','δ1 % ↑')
STATE = {'completed':'완료', 'completed-with-errors':'전수 시도·일부 실패', 'missing-weights':'공식 가중치 미확보',
         'failed':'재현 실패', 'oom':'6GB VRAM 부족', 'incompatible':'재현 실패',
         'running':'실행 중', 'probing':'GPU 예비 실행', 'preparing':'준비 중', 'pending':'대기'}
TERMINAL = {'completed','completed-with-errors','missing-weights','failed','oom','incompatible'}
BLUE = '183447'
TEAL = '0A655D'

def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def digest(path):
    with path.open('rb') as inp:
        return hashlib.file_digest(inp,'sha256').hexdigest()


def snapshot(path):
    temporary = path.with_suffix('.tmp')
    temporary.unlink(missing_ok=True)
    source = RESULTS/'scores.sqlite3'
    with sqlite3.connect(temporary) as target:
        if source.is_file():
            with sqlite3.connect(f'file:{source}?mode=ro', uri=True, timeout=30) as live:
                live.backup(target)
    temporary.replace(path)


def records(path, specs, expected):
    runs, frames, selected = {}, defaultdict(dict), {}
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'runs' in tables:
            for run, raw in db.execute('SELECT model,settings FROM runs'):
                settings = json.loads(raw)
                model = run.rsplit('@',1)[0]
                if (model in specs and settings['model']==specs[model] and
                    settings['metrics_protocol']==METRICS_PROTOCOL and
                    settings['manifest_sha256']==digest(RESULTS/'data-manifest.json')):
                    runs[run] = settings
        if 'frames' in tables:
            for run, dataset, frame, elapsed, mem, raw in db.execute(
                    'SELECT model,dataset,frame,ms,vram_mib,scores FROM frames'):
                if run not in runs:
                    continue
                assert frame in expected[dataset], (run, dataset, frame)
                frames[(run,dataset)][frame] = (json.loads(raw),elapsed,mem)
    for model in specs:
        candidates = [run for run in runs if run.rsplit('@',1)[0]==model]
        if candidates:
            selected[model] = max(candidates, key=lambda run: sum(len(frames[(run,d)]) for d in DATASETS))
    return runs, selected, frames


def summarize(good, kind):
    data = [row[0] for row in good]
    elapsed = [row[1] for row in good]
    assert all(value is not None and value>0 for value in elapsed)
    assert all(len(score['input_shape'])==2 for score in data)
    mean_ms = mean(elapsed)
    counts = Counter('×'.join(map(str,score['input_shape'])) for score in data)
    edges = [score for score in data if score['edge'] is not None]
    pairs = sum(score['edge_pairs'] for score in edges)
    f1, false_rate = None, None
    ground = 0
    if edges:
        tp, predicted, match, ground = map(sum, zip(*(score['edge'] for score in edges)))
        if ground:
            precision = tp/predicted if predicted else 0
            recall = match/ground
            f1 = 200*precision*recall/(precision+recall) if precision+recall else 0.
        else:
            false_rate = 1000*predicted/pairs
    return {'absolute':list(map(mean,zip(*(s['absolute'] for s in data)))) if kind=='metric' else None,
            'relative':list(map(mean,zip(*(s['relative'] for s in data)))),
            'ms':mean_ms,'fps':1000/mean_ms,'shapes':dict(counts),'f1':f1,'false_rate':false_rate,
            'edge_frames':len(edges),'edge_pairs':pairs,'gt_edge_pixels':ground,
            'vram':max(row[2] for row in good),
            'gt_coverage':sum(score['valid'] for score in data)/sum(score['pixels'] for score in data)}


def combine(dataset, specs, status, training, selected, frames, ooms, expected):
    rows = []
    for model,spec in specs.items():
        state = spec.get('excluded') or status.get(model,{}).get('state','pending')
        run = selected.get(model)
        observations = frames[(run,dataset)]
        good = [row for row in observations.values() if 'error' not in row[0]]
        errors = Counter(row[0]['error'] for row in observations.values() if 'error' in row[0])
        oom = oom_for(ooms,model,dataset)
        reason = spec.get('reason') or status.get(model,{}).get('reason','')
        if oom:
            state = 'oom'
            label = STATE[state]+(' · 로드' if oom['scope']=='load' else ' · 데이터셋')
            reason = oom['message']
        elif len(observations)==len(expected) and good:
            state = 'completed-with-errors' if errors else 'completed'
            label = STATE[state]
        elif state in {'completed','completed-with-errors','oom'}:
            state = 'failed'
            label = STATE[state]
        else:
            label = '미완료·일부 측정' if state=='failed' and good else STATE[state]
        if errors and not oom:
            reason = ' / '.join(f'{error} ({count}장)' for error,count in errors.most_common(3))
        log = status.get(model,{}).get('log') or spec.get('proof','')
        rows.append({'model':model,'run':run,'state':state,'label':label,'reason':reason,'log':log,
                     'kind':spec['kind'],'camera':spec['camera'],'training':dataset in training[model]['confirmed'],
                     'train_evidence':training[model]['source'], 'source':spec['source'],
                     'success':len(good),'errors':sum(errors.values()),'unmeasured':len(expected)-len(observations),
                     'metrics':summarize(good,spec['kind']) if good and not oom else None,
                     'oom':oom})
    return rows


def displayed(value, places=3):
    return '-' if value is None else f'{value:.{places}f}'


def row_values(row, dataset):
    score = row['metrics'] or {}
    shapes = score.get('shapes',{})
    frequent = sorted(shapes,key=lambda shape:(-shapes[shape],shape))
    most = '-' if not frequent else frequent[0]+(f' 외 {len(frequent)-1}' if len(frequent)>1 else '')
    absolute = score.get('absolute') or [None]*4
    relative = score.get('relative') or [None]*4
    boundary = score.get('false_rate' if dataset in EDGE_DENSITY else 'f1')
    return [row['model'],row['label'],
            f"{row['success']:,}/{row['errors']:,}/{row['unmeasured']:,}",
            most, *map(displayed,absolute), *map(displayed,relative), displayed(boundary),
            displayed(score.get('ms')),displayed(score.get('fps'))]


def headers(dataset):
    boundary = '과검출 ‰ ↓' if dataset in EDGE_DENSITY else 'F1 % ↑'
    return ['모델','상태','성공/실패/미계측','입력 H×W',
            *('절대 '+x for x in ACCURACY),*('정렬 '+x for x in ACCURACY),
            boundary,*TIME_HEADS]


def write_csv(directory, dataset, rows):
    extra = ['평가 장수','출력 방향','카메라','성공 입력 H×W별 장수','경계 적용 장수','경계 인접 GT 쌍',
             'GT 경계 픽셀','유효 GT 비율 %','피크 Torch MiB','학습 사용','학습 근거','공식 코드',
             '실행 로그','실패 또는 제외 사유','DB 실행 ID']
    names = headers(dataset)+extra
    with (directory/f'{dataset}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for row in rows:
            score = row['metrics'] or {}
            shape_counts = ' / '.join(f'{k} {v}장' for k,v in sorted(score.get('shapes',{}).items()))
            cover = score.get('gt_coverage')
            writer.writerow(row_values(row,dataset)+[
                row['success']+row['errors']+row['unmeasured'],row['kind'],row['camera'],shape_counts or '-',
                score.get('edge_frames','-'),score.get('edge_pairs','-'),score.get('gt_edge_pixels','-'),
                displayed(cover*100 if cover is not None else None),displayed(score.get('vram'),1),
                '확인' if row['training'] else '미확인',row['train_evidence'],row['source'],row['log'],
                row['reason'],row['run'] or '-'])


def font(run, size, bold=False, color=BLUE):
    run.font.name = 'Apple SD Gothic Neo'
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Apple SD Gothic Neo')
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def paragraph(parent, text, size=10, bold=False, color=BLUE, after=4, align=None):
    p = parent.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    font(p.add_run(text),size,bold,color)
    return p


def shade(cell, value):
    fill = OxmlElement('w:shd')
    fill.set(qn('w:fill'),value)
    cell._tc.get_or_add_tcPr().append(fill)


def fill_cell(cell,text,size,background=None,bold=False,color=BLUE,left=False):
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.04
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    font(p.add_run(text),size,bold,color)
    if background:
        shade(cell,background)


def no_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))


def add_table(doc, dataset, rows):
    widths = [3.66,2.44,2.22,2.26]+[1.48]*8+[1.47,1.74,1.76]
    table = doc.add_table(rows=1, cols=len(widths))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    margins=OxmlElement('w:tblCellMar')
    for edge in ('top','left','bottom','right'):
        margin=OxmlElement('w:'+edge)
        margin.set(qn('w:w'),'30' if edge in ('left','right') else '8')
        margin.set(qn('w:type'),'dxa')
        margins.append(margin)
    table._tbl.tblPr.append(margins)
    for column,width in zip(table.columns,widths):
        column.width = Cm(width)
    for cell,text,width in zip(table.rows[0].cells,headers(dataset),widths):
        cell.width = Cm(width)
        fill_cell(cell,text,7.3,BLUE,True,'FFFFFF')
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for index,row in enumerate(rows):
        tr = table.add_row()
        no_split(tr)
        fill = TRAINING_FILL if row['training'] else ('F0F6F5' if index%2 else 'FFFFFF')
        for col,(cell,text,width) in enumerate(zip(tr.cells,row_values(row,dataset),widths)):
            cell.width = Cm(width)
            fill_cell(cell,text,7.6,fill,col==0,left=col==0)
    return table


def tile(source,destination):
    with Image.open(source) as image:
        image = image.convert('RGB')
        image.thumbnail((620,340),Image.Resampling.LANCZOS)
        frame = Image.new('RGB',(620,340),'#eef3f3')
        frame.paste(image,((620-image.width)//2,(340-image.height)//2))
        frame.save(destination,quality=90)


def add_scene(doc, directory, dataset, scene, rows):
    original = RESULTS/'scenes'/dataset
    if not (original/'rgb.jpg').is_file():
        return 0
    current = directory/dataset
    current.mkdir(exist_ok=True)
    frame = [('RGB', original/'rgb.jpg'), ('GT [m]', original/'gt.png')]
    missing_pictures=[]
    for row in rows:
        if not row['metrics']:
            continue
        pred=original/(row['run']+'.png')
        if pred.is_file():
            frame.append((row['model']+' · 정렬',pred))
        else:
            missing_pictures.append(row['model'])
    doc.add_page_break()
    name,_,_,source = DATASETS[dataset]
    paragraph(doc,name+' 대표 장면',20,True,after=5)
    paragraph(doc,'평가 프레임 '+scene,9,True,after=4)
    paragraph(doc,'모든 깊이 그림은 이 프레임 GT의 2–98 백분위 범위를 같은 로그 색으로 표시했다. 회색은 GT 무효 영역이다. 예측에는 표와 동일한 정렬을 적용했다.',9,after=3)
    paragraph(doc,source,8,color=TEAL,after=6)
    if missing_pictures:
        paragraph(doc,'이 장면에서 채점 가능한 예측이 저장되지 않은 모델은 '+', '.join(missing_pictures)+'이다.',8,after=3)
    ncol = 4
    table = doc.add_table(rows=0,cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for column in table.columns:
        column.width = Cm(6.64)
    for i,(label,source) in enumerate(frame):
        if i%ncol==0:
            tr=table.add_row()
            no_split(tr)
        cell=tr.cells[i%ncol]
        cell.width=Cm(6.64)
        raw=current/source.name
        copyfile(source,raw)
        preview=current/(source.stem+'.thumbnail.jpg')
        tile(raw,preview)
        line=cell.paragraphs[0]
        line.alignment=WD_ALIGN_PARAGRAPH.CENTER
        line.paragraph_format.space_after=Pt(0)
        line.add_run().add_picture(str(preview),width=Cm(6.25))
        paragraph(cell,label,8,True,after=1,align=WD_ALIGN_PARAGRAPH.CENTER)
        preview.unlink()
    return len(frame)


def build(destination, label, manifests, status, specs, training, runs, rows, scenes, audit, cameras):
    doc=Document()
    section=doc.sections[0]
    section.orientation=WD_ORIENT.LANDSCAPE
    section.page_width,section.page_height=Cm(29.7),Cm(21)
    section.top_margin,section.bottom_margin=Cm(1.17),Cm(1.10)
    section.left_margin,section.right_margin=Cm(1.1),Cm(1.1)
    doc.core_properties.title='2025년 이후 경량 단안 깊이 모델 평가'
    doc.core_properties.subject='GTX 1660 SUPER 6GB GPU 단일 RGB 비교'
    doc.core_properties.author='MCSLAM'
    completed=sum(sum(row['state']=='completed' for row in values) for values in rows.values())
    with_errors=sum(sum(row['state']=='completed-with-errors' for row in values) for values in rows.values())
    tally=Counter(row['state'] for values in rows.values() for row in values)
    combos=len(DATASETS)*len(specs)
    paragraph(doc,'2025년 이후 경량 단안 깊이 모델 평가'+label,25,True,after=10)
    paragraph(doc,f'GTX 1660 SUPER 6GB  |  10개 모델군 · {len(specs)}개 설정  |  8개 데이터셋 · {sum(map(len,manifests.values())):,}장',13,True,color=TEAL,after=5)
    paragraph(doc,datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')+' GPU 평가 스냅샷',9,after=10)
    complete_models=sum(all(next(row for row in values if row['model']==model)['state']=='completed'
                            for values in rows.values()) for model in specs)
    tested_models=sum(any(next(row for row in values if row['model']==model)['run']
                          for values in rows.values()) for model in specs)
    paragraph(doc,f'실제 전체 평가 실행 기록 {tested_models}개 체크포인트. 전체 8개 데이터셋 모든 프레임 성공 {complete_models}개 체크포인트.',10,True,after=3)
    paragraph(doc,f'{combos}개 조합 중 전체 프레임 성공 {completed}개, 전수 실행 중 일부 프레임 실패 {with_errors}개, 공식 가중치 미확보 {tally["missing-weights"]}개, 6GB VRAM 부족 {tally["oom"]}개, 기타 재현 실패 {tally["failed"]+tally["incompatible"]}개, 진행·대기 {sum(tally[state] for state in ("running","probing","pending","preparing"))}개.',11,True,after=7)
    titles = [('절대 깊이','공개 모델의 카메라 z 깊이를 미터 단위로 비교했다. 원시 출력에 GT 스케일이나 시프트를 적용하지 않았다. AbsRel과 δ1은 %, RMSE와 MAE는 m다. δ1은 깊이 비율의 큰 값이 1.25 미만인 유효 픽셀 비율이다.'),
              ('정렬 후 깊이','한 프레임에서 예측 역깊이에 비음수 기울기와 절편을 최소제곱으로 맞춰 1/GT와 비교했다. 정렬 역깊이를 1/GT 최대깊이 이상으로 제한한 뒤 미터로 환산했다. 깊이 방향 출력은 역수를 취하기 전에 0.0001 아래를 제한한다. 지표는 유효 GT 픽셀에서 계산 후 성공 프레임의 산술평균이다. 실패 수가 있는 조합의 평균은 해당 성공 프레임에 한정된다.'),
              ('경계','GT 유효 인접 쌍에서 로그 깊이 차이가 ln(1.10) 이상이면 경계로 잡았다. 유효 인접 쌍 1,000개 이상인 프레임에 정렬 깊이의 경계를 적용하고 7×7 타원으로 허용 오차를 두어 정밀도와 재현율을 F1으로 합쳤다. GT 양성 경계가 없는 NYUv2·DDAD·DIODE에는 유효 인접 쌍 1,000개당 예측 경계 픽셀 수를 보고한다.'),
              ('시간과 입력','CUDA batch 1. RGB 파일 읽기·GT 복호화 후, CUDA 동기화로 시작해 모델 전처리·입력 전송·추론·출력의 CPU 복사 후 다시 동기화할 때까지 측정했다. 배치 추론, 별도 워밍업, 예비 실행, 지표·그림 계산은 계측 구간 밖이다. 본 실행 첫 성공 프레임은 포함했다. 같은 성공 프레임의 평균 ms/장과 1000/평균 ms를 사용했다. 입력은 H×W이며 변동 크기별 장수는 CSV에 있다.'),
              ('공통 프레임','기존 평가에 쓰인 목록과 마스크의 SHA-256을 대조한 4,689장을 적용했다. 프레임별 예측과 시간은 이번 실행에서 새로 측정했다. 패키지 배포 RGB의 시야와 유한·양수 GT 지지 영역을 유지했다. 모델별 전처리와 콘솔 로그는 후반의 재현 근거와 CSV에 있다.')]
    for title,body in titles:
        paragraph(doc,title,10,True,color=TEAL,after=1)
        paragraph(doc,body,9.2,after=5)
    paragraph(doc,'공통 데이터 배포 및 평가 문서  https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation',8,color=TEAL)
    picture_counts={}
    for dataset,(name,domain,notes,source) in DATASETS.items():
        doc.add_page_break()
        paragraph(doc,f'{name} · {domain} · {len(manifests[dataset]):,}장',20,True,after=5)
        missing=len(audit[dataset].get('missing',[]))
        paragraph(doc,notes+f' 배포 파일 누락 {missing}장.',9,after=3)
        cam=cameras[dataset]
        spatial=' / '.join(f'{size} {count:,}장' for size,count in sorted(cam['sizes'].items()))
        def limits(key):
            a,_,b=cam[key]
            return f'{a:.1f}' if a==b else f'{a:.1f}–{b:.1f}'
        paragraph(doc,f'입력 RGB 원본 W×H {spatial}. 배포 내부표정 fx {limits("fx_px")} px, fy {limits("fy_px")} px. 수평 시야각 {limits("estimated_horizontal_fov_deg")}°.',8.4,after=2)
        paragraph(doc,source,8,color=TEAL,after=5)
        paragraph(doc,'↓ 낮을수록 우수   ↑ 높을수록 우수   |   절대는 원시 미터 깊이   |   정렬은 GT 기준 역깊이 정렬 후',9,True,after=4)
        add_table(doc,dataset,rows[dataset])
        paragraph(doc,'회색 행은 같은 이름의 데이터셋을 해당 가중치 학습에 사용한 것이 확인된 경우다. 다른 행은 미확인이다. 평가 프레임 자체의 학습 포함 여부는 별도 근거가 필요하다.',8.1,after=2)
        paragraph(doc,'- 는 상대 모델의 절대 지표, 측정 가능한 프레임 없음, 가중치 미확보 또는 6GB VRAM 부족에 사용한다. 표의 미계측 장수는 추론 기록이 없는 프레임 수다.',8.1,after=2)
        boundary_note=('과검출은 희소하거나 경계가 마스킹된 GT의 적용 영역에서 예측한 경계 픽셀 수를 유효 인접 쌍 1,000개로 나눈 값이다.' if dataset in EDGE_DENSITY else '경계 F1은 유효 인접 GT 1,000쌍 이상 프레임에만 적용했다.')
        paragraph(doc,boundary_note+' ms/장 ↓와 FPS ↑는 성공 프레임, batch 1, CUDA 동기화 계측이다.',8.1,after=2)
        picture_counts[dataset]=add_scene(doc,destination/'대표 장면',dataset,scenes[dataset],rows[dataset])
    for start in range(0,len(specs),5):
        doc.add_page_break()
        paragraph(doc,'모델별 출처와 재현 근거',20,True,after=7)
        for model in list(specs)[start:start+5]:
            spec=specs[model]
            evidence=training[model]
            selected=next((row['run'] for values in rows.values() for row in values if row['model']==model and row['run']),None)
            note=spec.get('notes') or spec.get('reason','')
            paragraph(doc,f'{model} · {STATE[status.get(model,{}).get("state","pending")]}',11,True,color=TEAL,after=1)
            if model=='Depth-Pro-2-S':
                note+=' 표는 깊이망 입력을 표시한다. 별도 시야각 추정망은 짧은 변을 최대 512로 낮추고 넓은 영상의 중앙을 사용한다.'
            paragraph(doc,f'{note} 카메라 {spec["camera"]}. 학습 근거는 {evidence["note"]}',8.5,after=2)
            paragraph(doc,evidence['source'],7.8,color=TEAL,after=1)
            if spec['source']!=evidence['source']:
                paragraph(doc,spec['source'],7.8,color=TEAL,after=1)
            if selected:
                run=runs[selected]
                line=f"공식 Git {run['code_revision'][:12]} · 실행 {selected}"
                paragraph(doc,line,8,after=1)
                for file,sha in run['checkpoints'].items():
                    paragraph(doc,f'{Path(file).name} SHA-256 {sha}',7.3,after=1)
            path=status.get(model,{}).get('log') or spec.get('proof')
            if path:
                paragraph(doc,'원격 로그 '+path,7.8,after=5)
    filename=destination/f'2025년 이후 경량 단안 깊이 모델 평가{label}.docx'
    doc.save(filename)
    return filename, picture_counts, tally


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--final',action='store_true')
    opts=args.parse_args()
    label='' if opts.final else ' 진행 현황'
    target=RESULTS/('delivery' if opts.final else 'progress')
    target.mkdir(exist_ok=True)
    (target/'CSV').mkdir(exist_ok=True)
    (target/'대표 장면').mkdir(exist_ok=True)
    snap=target/'audit.sqlite3'
    specs=read(SCRIPTS/'models.json')
    status=read(RESULTS/'status.json',{})
    snapshot(snap)
    training=read(SCRIPTS/'training.json')
    audit=read(RESULTS/'data-audit.json')
    cameras=read(RESULTS/'dataset-cameras.json')
    scenes=read(RESULTS/'scene-ids.json')
    manifests=read(RESULTS/'data-manifest.json')
    expected={name:{row['id'] for row in records} for name,records in manifests.items()}
    assert set(expected)==set(DATASETS) and all(len(expected[d])==len(manifests[d]) for d in expected)
    assert all(len(expected[d])==audit[d]['eligible']==cameras[d]['frames'] for d in expected)
    if opts.final:
        assert all(status.get(model,{}).get('state') in TERMINAL for model in specs)
    runs,selected,observations=records(snap,specs,expected)
    ooms=read_ooms(snap)
    data={dataset:combine(dataset,specs,status,training,selected,observations,ooms,expected[dataset]) for dataset in DATASETS}
    for dataset,rows in data.items():
        write_csv(target/'CSV',dataset,rows)
    word,pictures,tally=build(target,label,manifests,status,specs,training,runs,data,scenes,audit,cameras)
    summary={'final':opts.final,'docx':word.name,'data_manifest_sha256':digest(RESULTS/'data-manifest.json'),
             'model_count':len(specs),'families':len({s['family'] for s in specs.values()}),
             'rows':data,'pictures':pictures,'scenes':scenes,'tally':dict(tally),
             'snapshot_sha256':digest(snap),'checkpoints':{k:v['checkpoints'] for k,v in runs.items()}}
    (target/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(word)
    print(tally)


if __name__=='__main__':
    main()

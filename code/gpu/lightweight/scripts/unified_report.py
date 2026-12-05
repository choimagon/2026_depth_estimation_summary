"""Write the nine-page Korean benchmark with both generations of recorded attempts."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt
from docx.text.run import Run

from report import (ACCURACY, BLUE, DATASETS, EDGE_DENSITY, TEAL, TIME_HEADS, TRAINING_FILL, RESULTS, ROOT,
                    displayed, digest, fill_cell, font, no_split, paragraph, read, snapshot, tile)
from unified_data import CENSUS, CORE, OLD, profile, records_for, settle_sources, short_camera

TITLE='[최종] 단안 깊이 추정 모델 통합 비교'
SOURCE_SCENES=OLD/'results/word-scenes.s0nOZS'
RESULTS_FOLDER='unified-delivery'
COMMON='공통'
LEGACY='구규약†'
PROBE='예비‡'
WIDTHS=[7.0,1.15,1.52,2.55,3.22,2.80,2.0,3.45,3.56 ]+[2.42]*8+[2.12,2.25,2.25]
NEW_WEIGHTS={
    'FD-Depth-NYU':'https://github.com/starsleep/FD-Depth/tree/main/workspace/checkpoint/NYU',
    'FD-Depth-KITTI':'https://github.com/starsleep/FD-Depth/tree/main/workspace/checkpoint/KITTI',
    'Depth-Pro-2-S':'https://huggingface.co/apple/DepthPro2',
    'ZipDepth':'https://github.com/fabiotosi92/ZipDepth/tree/main/checkpoints',
    'FlexDepth-Nano':'https://huggingface.co/StarNew/flexdepth/tree/main/kitti/flex_n',
    'FlexDepth-Small':'https://huggingface.co/StarNew/flexdepth/tree/main/kitti/flex_s',
    'Distill-Any-Depth-Small':'https://huggingface.co/xingyang1/Distill-Any-Depth/tree/main/small',
    'Delta':'https://github.com/GitGud-f/Delta/tree/HEAD/model/checkpoints',
    'MG-Mono':'https://pan.baidu.com/s/14yiPeOKeerqIQITDTVxGCw?pwd=yqsa',
    'UniK3D-S':'https://huggingface.co/lpiccinelli/unik3d-vits',
    'LPCVC-Sailor-Moon':'https://github.com/chen7545/LPCVC2025_SailorMoon_Track3/tree/main/DepthAnythingV2/checkpoints',
}


def headers(dataset):
    return ['모델','연도','공식 GitHub','입력','H×W·설정','실행·정밀도','규약','상태',
            '유효/실패/미측정',*('절대 '+field for field in ACCURACY),*('정렬 '+field for field in ACCURACY),
            '과검출 ‰ ↓' if dataset in EDGE_DENSITY else 'F1 % ↑', *TIME_HEADS]


def protocol(run):
    if run['db']=='cpu':
        return 'CPU'
    if run['protocol'] is None:
        return LEGACY+'‡' if run['db']=='probe' else LEGACY
    return PROBE if run['db']=='probe' else COMMON


def shape_text(run,stats):
    if run['model']=='LPCVC-Sailor-Moon' and stats:
        return '480×640→322×434'
    values=(stats or {}).get('shapes',{})
    lookup=sorted(values,key=lambda x:(-values[x],x))
    if lookup:
        return lookup[0]+(f' 외 {len(lookup)-1}' if len(lookup)>1 else '')
    return run['shape']


def precision(run):
    env=profile(run['settings'])
    if run['db']=='cpu':
        return 'CPU'
    if run['model']=='UniK3D-S':
        return 'AMP FP16'
    if run['model'].startswith('DeepFactors') or run['model']=='Laina-NYU':
        return 'TF'
    return 'FP16 설정' if env.get('DEPTH_FP16')=='1' else '기본'


def format_score(value, run):
    if value is None:
        return '-'
    marks=('†' if run['protocol'] is None else '')+('‡' if run['db']=='probe' else '')
    return displayed(value)+marks


def data_values(dataset,run,row):
    stats=row['metrics'] or {}
    absolute=stats.get('absolute') or [None]*4
    relative=stats.get('relative') or [None]*4
    boundary=stats.get('density' if dataset in EDGE_DENSITY else 'f1')
    handle=run['run'].split('@')[-1][:6] if run['run'] else ('CPU' if run['db']=='cpu' else '-')
    mode=('신' if run['cohort']=='신규' else '구')+' '+handle
    precision_code={'FP16 설정':'16','AMP FP16':'A16','TF':'TF'}.get(precision(run))
    if precision_code:
        mode+=' '+precision_code
    brief={'공식 가중치 미확보':'가중치 미확보','예비·미측정':'예비·미측정'}.get(row['state'],row['state'])
    return [run['model'],run['year'],'GitHub',short_camera(run['camera']),shape_text(run,stats),mode,
            protocol(run),brief,f"{row['success']:,}/{row['failed']:,}/{row['unmeasured']:,}",
            *(format_score(x,run) for x in [*absolute,*relative,boundary,stats.get('ms'),stats.get('fps')])]


def weights_url(run):
    if run['cohort']=='신규':
        return NEW_WEIGHTS.get(run['model'],'https://huggingface.co/Fengxue93/DepthART')
    return run['weight_url']


def add_link(p,label,url,fontsize=8.5):
    link=OxmlElement('w:hyperlink')
    link.set(qn('r:id'),p.part.relate_to(url,RELATIONSHIP_TYPE.HYPERLINK,is_external=True))
    node=OxmlElement('w:r')
    link.append(node)
    p._p.append(link)
    run=Run(node,p)
    font(run,fontsize,False,TEAL)
    run.font.underline=True
    run.add_text(label)
    return p


def text(parent,label,size=10,after=3,bold=False,color=BLUE):
    p=paragraph(parent,label,size,bold,color,after)
    p.paragraph_format.space_before=Pt(0)
    p.paragraph_format.line_spacing=Pt(size+2)
    return p


def page(doc,title,index=None):
    p=text(doc,title,25,after=7,bold=True)
    if index:
        p.paragraph_format.page_break_before=True
    return p


def table_grid(doc,widths):
    table=doc.add_table(rows=0,cols=len(widths))
    table.alignment=WD_TABLE_ALIGNMENT.CENTER
    table.autofit=False
    margins=OxmlElement('w:tblCellMar')
    for edge in ('top','left','bottom','right'):
        margin=OxmlElement('w:'+edge)
        margin.set(qn('w:w'),'24' if edge in ('left','right') else '3')
        margin.set(qn('w:type'),'dxa')
        margins.append(margin)
    table._tbl.tblPr.insert_element_before(margins,'w:tblLook')
    for col,width in zip(table.columns,widths):
        col.width=Cm(width)
    return table


def tab_row(table,widths,values,background=None,header=False,links=None,size=8.8):
    row=table.add_row()
    no_split(row)
    if header:
        row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for i,(cell,width,value) in enumerate(zip(row.cells,widths,values)):
        cell.width=Cm(width)
        value=str(value)
        has_link=links and i in links
        fontsize=size-.45 if i==0 and len(value)>32 else size
        fill=background
        if header and len(widths)==20:
            fill=BLUE if i<13 else '245068' if i<17 else TEAL
        fill_cell(cell,'' if has_link else value,fontsize,fill,header or i==0,
                  'FFFFFF' if header else BLUE,left=i==0)
        props=cell._tc.get_or_add_tcPr()
        shading=props.find(qn('w:shd'))
        if shading is not None:
            props.remove(shading)
            props.insert_element_before(shading,'w:noWrap','w:tcMar','w:textDirection','w:tcFitText','w:vAlign','w:hideMark')
        p=cell.paragraphs[0]
        p.paragraph_format.line_spacing=Pt(size+1.15)
        p.paragraph_format.widow_control=False
        if has_link:
            add_link(p,value,links[i],size)
    return row


def context(doc,hardware,configs,rows,legacy):
    name=TITLE.removeprefix('[최종] ')
    page(doc,name)
    old_ids={r['id'] for r in configs if r['db'] in ('score','probe')}
    old_gpu=sum(r['db']=='score' for r in configs)
    old_cpu=sum(r['db']=='cpu' for r in configs)
    new_count=sum(r['cohort']=='신규' for r in configs)
    assert len(old_ids)==63 and old_gpu==38 and old_cpu==9 and new_count==15
    measured=sum(bool(row['metrics']) for values in rows.values() for row in values)
    text(doc,f'실내 4개 · 실외 4개  |  기존 본평가 {old_gpu}개 실행과 예비 전용 {len(old_ids)-old_gpu}개 실행 · CPU 진단 전용 {old_cpu}개 · 신규 {new_count}개  |  총 {len(configs)}행',14,after=5,bold=True,color=TEAL)
    text(doc,f'공통 평가 목록 4,689장. 집계표는 {len(configs)*8}개 조합으로 구성되며, DB 실측이 있는 조합은 {measured}개다. 기존 큐를 다시 실행하지 않고 보존된 기록을 읽었다.',10.4,after=7)
    text(doc,'실험 장비와 실제 실행 환경',11.4,bold=True,color=TEAL,after=1)
    ram=hardware['ram_bytes']/1024**3
    text(doc,f'{hardware["cpu"]} · {hardware["cores"]}코어/{hardware["threads"]}스레드 · RAM {ram:.2f} GiB (OS 가용 물리 메모리 기준) · {hardware["gpu"]} {hardware["vram_mib"]//1024} GiB VRAM · NVIDIA 드라이버 {hardware["driver"]}',10.1,after=2)
    text(doc,f'{hardware["os"]} · 커널 {hardware["kernel"]} · Python {hardware["python"]} · PyTorch {hardware["torch"]} · 빌드 CUDA {hardware["torch_cuda"]}. 기존 Laina-NYU와 DeepFactors는 Python 3.11.15, TensorFlow 2.14.1, 빌드 CUDA 11.8 경로를 사용했다.',10.1,after=2)
    text(doc,f'신규 {hardware["root"]}  |  실행 {hardware["python_path"]} -u scripts/runner.py  |  추론 scripts/bench.py, adapters.py, metrics.py  |  DB results/scores.sqlite3',9.4,after=2)
    text(doc,f'기존 {OLD}  |  실행 gpu-env/bin/python -u scripts/run_queue.py  |  추론 scripts/bench.py, adapters.py, metrics.py  |  DB results/scores.sqlite3, probes.sqlite3  |  TensorFlow legacy-env/bin/python',9.4,after=2)
    text(doc,'재현·검증 스크립트 scripts/unified_data.py, unified_report.py, verify_unified.py, verify_unified_render.py.  원격 대조 자료 results/legacy-snapshot/census.json과 provenance/hardware.json. 기존 대표 장면은 기존 루트의 results/word-scenes.s0nOZS.',9.4,after=6)
    text(doc,'공통 조건과 비교 표시',11.4,bold=True,color=TEAL,after=1)
    lines=[
        '단일 RGB 프레임 기준. 모델별 K 사용과 전처리는 표와 CSV에 기록했다. 프레임 목록·GT 마스크·지표 코드는 기존과 신규의 SHA-256을 대조했다. NYUv2는 배포 GT 상한 5 m, DIODE와 ETH3D는 원본 분류로 확인한 실외만, TUM은 fr3/walking_xyz 타임스탬프 매칭 827쌍이다.',
        'GT는 유한·양수 카메라 Z 깊이. 절대 AbsRel·δ1은 %, RMSE·MAE는 m이며 GT 정렬 없이 계산한다. 정렬은 프레임별 역깊이를 GT 역깊이에 비음수 기울기와 절편으로 최소제곱 적합하고 1/GT 최대깊이에서 바닥값을 적용한다. 성공 프레임을 동일 가중으로 평균했다.',
        '경계는 유효 인접 GT 쌍 1,000개 이상, 깊이비 1.10 이상을 사용한다. 7×7 타원 허용 오차로 F1을 집계한다. GT 양성 경계가 없는 NYUv2·DDAD·DIODE는 유효 인접 쌍 1,000개당 경계 오검출을 표시한다.',
        'CUDA batch 1. RGB·GT 파일 읽기 후 동기화부터 모델 전처리·장치 전송·추론·모델 후처리·CPU 복사 후 동기화까지 계측했다. 별도 워밍업은 두지 않았고 예비 실행을 본평가 시간에서 제외했다. 새 프로세스의 첫 성공 프레임을 포함한다. TensorFlow는 첫 프레임에 CUDA 연산 확인 비용이 포함된다. FPS는 1000/평균 ms다.',
        '† 초기 구규약 DB의 원래 값이다. 상대·경계 규칙이나 당시 타이밍 환경이 현재 공통 실행과 다르거나 미확인이다. ‡ 예비 실행 소수 표본이다. †와 ‡ 값은 공통 본평가 비교에서 제외한다. 일부 채점·부분 실행 행의 값은 해당 성공 프레임 평균이다. 기존 입력 크기는 기록된 경우를 제외하고 고정 크기나 실행 설정을 표시한다.',
        'FD-Depth NYU는 저자 인코더의 공개 커널 설정과 NYU 디코더를 조합해 체크포인트를 엄격 로드했다. Delta는 공통 시야를 유지하도록 전체 RGB를 384×384로 맞췄다. Depth Pro 2-S는 FP32와 저자 시야각 추정망을 사용했다.',
        '기존 Metric3D-V2-Giant2는 공개 모델 로드 중 학습 텐서 누락, UniDepth V1 ViT-L은 xFormers CUDA 연산자 불일치로 실패했다. Depth Pro RGB의 6GB OOM과 CPU 진단은 별도 상태로 남겼다.',
        '실행 열은 구(기존) 또는 신(신규)과 DB 실행 ID 앞 6자리다. 16은 FP16 설정, A16은 CUDA FP16 혼합 정밀도, TF는 TensorFlow다.',
        '명칭 별칭은 저자 배포 파일과 SHA-256이 확인된 파일에만 적용했다. 동일 실행 ID의 본평가와 예비 기록이 겹치면 본평가만 표시했다. 다른 해상도·정밀도·규약을 합치지 않았다. CSV의 실행 ID·전체 설정·로그와 회색 학습 근거로 각 행을 추적할 수 있다.',
    ]
    for line in lines:
        text(doc,'• '+line,9.6,after=2)
    p=text(doc,'데이터 출처  ',9.3,after=6)
    add_link(p,'MoGe 평가 배포','https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation')
    p.add_run('  ·  ')
    add_link(p,'TUM RGB-D 원본','https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download')
    text(doc,'모델별 코드·가중치 참조',11.4,bold=True,color=TEAL,after=2)
    text(doc,'아래 경로는 위의 기존 또는 신규 실험 루트를 기준으로 한다. 실행별 공식 저장소와 로그는 8개 CSV에도 있다.',8.9,after=4)
    cols=[6.5,1.25,1.20,2.08,7.25,30.0,3.63]
    table=table_grid(doc,cols)
    tab_row(table,cols,['모델','연도','구분','공식 코드','실행 시 코드 경로','가중치 파일·폴더','배포 참조'],BLUE,True,size=8.5)
    first={}
    for run in configs:
        first.setdefault(run['model'],run)
    for index,run in enumerate(first.values()):
        checkpoint='  /  '.join(run['weights']) or ('저자 링크 미확보' if run['model']=='MG-Mono' else '실행 설정·큐 근거 참조')
        link_title='공식 배포' if run['cohort']=='신규' or run['aliases'] else '저자 안내'
        tab_row(table,cols,[run['model'],run['year'],run['cohort'],'GitHub',run['code'],checkpoint,link_title],
                'F0F6F5' if index%2 else 'FFFFFF',links={3:run['source'],6:weights_url(run)},size=8.4)


def scene_inventory(dataset,configs,scene_id):
    original=RESULTS/'scenes'/dataset
    assert (original/'rgb.jpg').is_file() and (original/'gt.png').is_file(),dataset
    images=[('RGB',original/'rgb.jpg','rgb.jpg'),('GT [m]',original/'gt.png','gt.png')]
    old_cases=read(SOURCE_SCENES/'samples.json')[dataset]
    old_quant=read(SOURCE_SCENES/'quantitative.json')[dataset]
    core_runs={r['run'] for r in configs if r['db']=='score'}
    old_case=next((entry['case'] for entry in old_cases if entry['row']['id']==scene_id),None)
    if old_case:
        folder=SOURCE_SCENES/'images'/dataset/old_case
        for name in CORE:
            file=folder/(name+'.png')
            if file.is_file() and old_quant.get(name,{}).get('run') in core_runs:
                images.append((name,file,'기존-'+name+'.png'))
    for run in configs:
        if run['cohort']=='신규' and run['run']:
            src=original/(run['run']+'.png')
            if src.is_file():
                images.append((run['model'],src,'신규-'+run['model']+'.png'))
    return images


def add_gallery(doc,target,dataset,items,staging):
    directory=target/'대표 장면'/dataset
    directory.mkdir(parents=True,exist_ok=True)
    ncol=12
    column=52.85/ncol
    table=table_grid(doc,[column]*ncol)
    for i,(label,source,name) in enumerate(items):
        file=directory/name
        copyfile(source,file)
        if i%ncol==0:
            tr=table.add_row()
            no_split(tr)
        cell=tr.cells[i%ncol]
        cell.width=Cm(column)
        p=cell.paragraphs[0]
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after=Pt(0)
        preview=staging/f'{dataset}-{i}.jpg'
        tile(file,preview)
        p.add_run().add_picture(str(preview),width=Cm(4.12))
        label_p=text(cell,label,7.45,after=0,bold=True)
        label_p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return [{'name':name,'sha256':digest(directory/name)} for _,_,name in items]


def extra_notes(dataset,configs,rows):
    note=[]
    earlier={r['model'] for r in configs if r['db']=='probe' and not any(
        another['model']==r['model'] and another['db']=='score' for another in configs)}
    oom=[r for r in rows if r['oom']]
    if oom:
        active=sorted({run['model'] for run,row in zip(configs,rows) if row['oom']})
        note.append('6GB VRAM 부족 '+', '.join(active)+'. 로드와 데이터셋 추론을 상태 칸으로 구분했다.')
    missing=[run['model'] for run,row in zip(configs,rows) if row['state']=='가중치 미확보' or
             row['state']=='공식 가중치 미확보']
    if missing:
        note.append('MG-Mono 공식 Baidu 공유 오류 117로 가중치 미확보.')
    failed=[(run['model'],row['failed']) for run,row in zip(configs,rows)
            if run['cohort']=='신규' and row['failed'] and not row['oom']]
    if failed:
        note.append('신규 채점 실패 '+', '.join(f'{model} {n:,}장' for model,n in failed)+
                    '. 비유한 유효 영역 출력 및 그 외 상세 원인은 CSV에 기록했다.')
    if earlier:
        note.append('실패·미측정의 원본 로그와 중단·예비 전용 사유는 해당 CSV의 상태 옆에 있다.')
    return ' '.join(note)


def dataset_page(doc,dest,idx,dataset,configs,rows,manifests,audit,cameras,scene,staging):
    name,domain,description,source=DATASETS[dataset]
    page(doc,f'{idx}. {name} ({domain})',idx)
    gallery=scene_inventory(dataset,configs,scene)
    gallery_meta=add_gallery(doc,dest,dataset,gallery,staging)
    cam=cameras[dataset]
    sizes=' / '.join(f'{size} {n:,}장' for size,n in sorted(cam['sizes'].items()))
    selected=len(manifests[dataset])
    excluded=len(audit[dataset].get('excluded',[]))
    unavailable=len(audit[dataset].get('missing',[]))
    p=text(doc,f'• 대표 프레임 {scene}. RGB·GT와 확보한 기존·신규 예측을 같은 위치에서 비교했다. 기존 그림은 저장된 실행 ID를 대조했으며, 예측 그림은 GT 기준 역깊이 정렬 후이며, 깊이 색은 GT 2–98 백분위 기준이다.',9.4,after=2)
    text(doc,f'• {description} 이번 평가 {selected:,}장 · 원본 배포 RGB (W×H) {sizes} · 배포 누락 {unavailable}장'+
         (f' · 실내 제외 {excluded}장.' if excluded else '.'),9.4,after=2)
    fx=[round(v,1) for v in cam['fx_px']]
    fy=[round(v,1) for v in cam['fy_px']]
    p=text(doc,f'• 내부표정 fx {fx[0]:g}–{fx[-1]:g} px, fy {fy[0]:g}–{fy[-1]:g} px.  ',9.2,after=4)
    add_link(p,'데이터셋 원본',source)
    table=table_grid(doc,WIDTHS)
    tab_row(table,WIDTHS,headers(dataset),BLUE,True,size=8.8)
    for i,(run,row) in enumerate(zip(configs,rows)):
        fill=TRAINING_FILL if row['learned'] else ('F0F6F5' if i%2 else 'FFFFFF')
        tab_row(table,WIDTHS,data_values(dataset,run,row),fill,links={2:run['source']},size=8.6)
    p=text(doc,'↓ 낮을수록 좋음 · ↑ 높을수록 좋음  |  회색 행은 해당 데이터셋 학습 사용 확인. 그 밖의 학습 사용은 미확인. K는 카메라 내부표정이다.',9.1,after=1,bold=True)
    text(doc,'† 구규약 실측 · ‡ 예비 표본. 두 표시는 공통 본평가와 직접 비교하지 않는다. 시간은 CUDA batch 1 성공 프레임의 평균이며 FPS는 1000/평균 ms다.',8.9,after=1)
    text(doc,'- 는 해당 없음, 예비/본평가 미측정, 가중치 미확보 또는 6GB VRAM 부족이다. 유효/실패/미측정 장수는 이번 평가 분모 기준이며, 예비 행 숫자는 별도 예비 실행에서 기록됐다.',8.9,after=1)
    foot=extra_notes(dataset,configs,rows)
    if foot:
        text(doc,foot,8.9,after=0)
    return gallery_meta


def csv_write(dest,dataset,configs,rows):
    fields=headers(dataset)
    extras=['구분','행 ID','DB 실행 ID','출력','평가목록 장수','입력 크기 기록 여부','성공 입력 H×W별 장수',
            '경계 적용 장수','경계 GT 인접 쌍','GT 경계 픽셀','유효 GT 비율 %','피크 Torch MiB',
            '학습 확인','학습 근거','학습 출처','실행 상태 원문','실패/제외 사유','기록 범위','원본 DB',
            '공식 GitHub URL','공식 가중치 URL','코드 참조','가중치 파일','별칭 검증','실행 로그',
            '공통 목록 SHA-256','측정 설정 JSON','측정 규약','구규약·예비 별도 참고']
    with (dest/'CSV'/f'{dataset}.csv').open('w',encoding='utf-8-sig',newline='') as output:
        writer=csv.writer(output)
        writer.writerow(fields+extras)
        manifest_sha=digest(RESULTS/'data-manifest.json')
        for run,row in zip(configs,rows):
            score=row['metrics'] or {}
            shape=' / '.join(f'{k} {n}장' for k,n in sorted(score.get('shapes',{}).items()))
            cover=score.get('gt_support')
            root=ROOT if run['cohort']=='신규' else OLD
            database={'score':'results/scores.sqlite3','probe':'results/probes.sqlite3',
                      'new':'results/scores.sqlite3'}.get(run['db'])
            legacy_probe=(run['protocol'] is None or run['db']=='probe') and bool(score)
            writer.writerow(data_values(dataset,run,row)+[
                run['cohort'],run['id'], run['run'] or '-',run['kind'],row['count'],
                '프레임 계측' if score.get('shapes') else '고정/설정/미기록',shape or '-',
                score.get('edge_frames','-'),score.get('edge_pairs','-'),score.get('gt_edges','-'),
                displayed(cover*100 if cover is not None else None),displayed(score.get('vram'),1),
                '확인' if row['learned'] else '미확인',row['training_note'],row['training_source'],row['state'],
                row['reason'],run['db'],str(root/database) if database else '-',
                run['source'],weights_url(run),str(root/run['code']),
                ' / '.join(str(root/p) for p in run['weights']),
                json.dumps(run.get('aliases',[]),ensure_ascii=False),
                ' / '.join(str(root/p) for p in run['logs']),
                manifest_sha,json.dumps(run['settings'],ensure_ascii=False,sort_keys=True),
                run['protocol'] or '미기록 또는 CPU 진단',
                json.dumps({key:score.get(key) for key in ('absolute','relative','f1','density','ms','fps')},
                    ensure_ascii=False) if legacy_probe else ''])


def generate(final):
    dest=RESULTS/(RESULTS_FOLDER if final else 'unified-preview')
    dest.mkdir(exist_ok=True)
    (dest/'CSV').mkdir(exist_ok=True)
    (dest/'대표 장면').mkdir(exist_ok=True)
    new_snapshot=dest/'new-audit.sqlite3'
    snapshot(new_snapshot)
    legacy=read(CENSUS/'census.json') or settle_sources()
    hardware=read(ROOT/'provenance/hardware.json')
    manifests=read(RESULTS/'data-manifest.json')
    ids={name:{row['id'] for row in values} for name,values in manifests.items()}
    audit=read(RESULTS/'data-audit.json')
    cameras=read(RESULTS/'dataset-cameras.json')
    scenes=read(RESULTS/'scene-ids.json')
    configs,rows=records_for({'new':new_snapshot},ids,final)
    assert len(configs)==87
    doc=Document()
    section=doc.sections[0]
    section.orientation=WD_ORIENT.LANDSCAPE
    section.page_width,section.page_height=Cm(55.65),Cm(53.6)
    section.top_margin=section.bottom_margin=Cm(.95)
    section.left_margin=section.right_margin=Cm(1.15)
    doc.core_properties.title=TITLE
    doc.core_properties.subject='기존 및 신규 단안 깊이 추정 CUDA 평가'
    doc.core_properties.author='MCSLAM'
    context(doc,hardware,configs,rows,legacy)
    image_meta={}
    with TemporaryDirectory(prefix='report-tiles.',dir=dest) as scratch:
        for index,dataset in enumerate(DATASETS,1):
            csv_write(dest,dataset,configs,rows[dataset])
            image_meta[dataset]=dataset_page(doc,dest,index,dataset,configs,rows[dataset],manifests,audit,cameras,
                                                scenes[dataset],Path(scratch))
        filename=dest/((TITLE if final else '통합 비교 레이아웃 검증용')+'.docx')
        doc.save(filename)
    summary={'final':final,'docx':filename.name,'docx_sha256':digest(filename),'new_snapshot_sha256':digest(new_snapshot),
             'legacy_snapshots_sha256':legacy['snapshot_hashes'],'manifest_sha256':digest(RESULTS/'data-manifest.json'),
             'configs':configs,'rows':rows,'pictures':image_meta,'scenes':scenes,'hardware':hardware}
    (dest/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(filename)
    print({dataset:len(pics) for dataset,pics in image_meta.items()})
    return dest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--final',action='store_true')
    generate(parser.parse_args().final)

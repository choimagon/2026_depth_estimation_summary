"""Lay out the verified combined benchmark on nine ISO A4 pages."""
import argparse
import csv
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Mm, Pt, RGBColor
from docx.text.run import Run
from PIL import Image, ImageOps

TITLE = '[최종] 단안 깊이 추정 모델 통합 비교'
NAVY = '172F40'
TEAL = '065B55'
MUTED = '39525F'
LIGHT = 'F1F6F5'
GRAY = 'D9D9D9'
PAPER = 'FFFFFF'
RENDER_WIDTH = 194

DATASETS = (
    ('NYUv2', 'NYUv2', '실내', '가구가 놓인 실내. Kinect RGB-D. 배포 GT 상한 5 m.', 'https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html'),
    ('iBims-1', 'iBims-1', '실내', '실내 공간. RGB 영상에 지상 레이저 스캔을 정합했다.', 'https://www.asg.ed.tum.de/photogrammetrie/ibims1/'),
    ('HAMMER', 'HAMMER', '실내', '실내 이동 촬영. 다중 센서 장비의 RGB와 정합 깊이.', 'https://www.campar.in.tum.de/Chair/ProjectHammer'),
    ('TUM-fr3-walking_xyz', 'TUM RGB-D', '실내', '사람이 움직이는 실내 fr3/walking_xyz. Kinect RGB-D. 원본 RGB 859장·깊이 833장.', 'https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download'),
    ('KITTI', 'KITTI', '실외', '차량 주행. 정류 RGB와 투영 LiDAR. MoGe Eigen 목록.', 'https://www.cvlibs.net/datasets/kitti/'),
    ('DDAD', 'DDAD', '실외', '차량 주행. RGB와 투영 LiDAR. 검증 분할 배포 목록.', 'https://github.com/TRI-ML/DDAD'),
    ('DIODE', 'DIODE Outdoor', '실외', '실외 구조물과 지형. RGB와 FARO 스캔. 배포 771장 중 실외만 사용.', 'https://diode-dataset.org/'),
    ('ETH3D', 'ETH3D Outdoor', '실외', '실외 구조물과 지형. DSLR RGB와 스캔. 배포 454장 중 실외 6장면 사용.', 'https://www.eth3d.net/datasets'),
)

CODES = {
    'OOM·추론': 'O', 'OOM·로드': 'L', '공식 가중치 미확보': 'W',
    '예비·실패': 'E', '예비·미측정': 'P', 'CPU 진단': 'C', '미측정': 'U',
}
WIDTHS = [45, 14, 15, 11.7, 9.3, 9.3, 9.2, 13, 13, 11.7, 9.2, 9.4, 11.7, 12.5]


def decorative_font(run, size, color=NAVY, bold=False, latin='Arial'):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.bold = bold
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), 'Apple SD Gothic Neo')
    return run


def set_para(p, line, after=0, before=0, align=None):
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = Pt(line)
    pf.keep_with_next = False
    pf.widow_control = False
    if align is not None:
        p.alignment = align
    return p


def paragraph(parent, text, size=8.2, after=3, before=0, line=None, bold=False, color=NAVY):
    p = set_para(parent.add_paragraph(), line or size+2.5, after, before)
    decorative_font(p.add_run(text), size, color, bold)
    return p


def link(p, label, url, size, bold=False):
    node = OxmlElement('w:hyperlink')
    node.set(qn('r:id'), p.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    r = OxmlElement('w:r')
    p._p.append(node)
    node.append(r)
    run = decorative_font(Run(r, p), size, TEAL, bold)
    run.font.underline = True
    run.add_text(label)


def shade(cell, fill):
    prop = cell._tc.get_or_add_tcPr()
    node = OxmlElement('w:shd')
    node.set(qn('w:fill'), fill)
    prop.insert_element_before(node, 'w:noWrap', 'w:tcMar', 'w:textDirection', 'w:tcFitText', 'w:vAlign')


def grid(parent, widths, cell_margin=20):
    table = parent.add_table(rows=0, cols=len(widths))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for col, width in zip(table.columns, widths):
        col.width = Mm(width)
    margins = OxmlElement('w:tblCellMar')
    for edge in ('top','left','bottom','right'):
        item = OxmlElement('w:'+edge)
        item.set(qn('w:w'), str(cell_margin if edge in ('left','right') else 0))
        item.set(qn('w:type'), 'dxa')
        margins.append(item)
    table._tbl.tblPr.insert_element_before(margins, 'w:tblLook')
    return table


def new_row(table, widths):
    row = table.add_row()
    row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    for cell,width in zip(row.cells, widths):
        cell.width = Mm(width)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    return row


def contents(cell, text, size, line, align=WD_ALIGN_PARAGRAPH.CENTER, fill=None,
             bold=False, color=NAVY, url=None):
    p = set_para(cell.paragraphs[0], line, align=align)
    if url:
        link(p, text, url, size, bold)
    else:
        decorative_font(p.add_run(text), size, color, bold)
    if fill:
        shade(cell, fill)
    return p


def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader = csv.DictReader(stream)
        scores = reader.fieldnames[9:20]
        rows = list(reader)
    assert len(scores)==11 and len(rows)==87 and len({r['행 ID'] for r in rows})==87
    return scores, rows


def has_score(row,scores):
    return any(row[key]!='-' for key in scores)


def handle(row,marks=False):
    identifier = row['DB 실행 ID']
    if identifier=='-':
        return ''
    prefix = 'N' if row['구분']=='신규' else ''
    flags = ''.join(mark for mark in '†‡' if mark in row['규약']) if marks else ''
    return prefix+identifier.rsplit('@',1)[-1][:6]+flags


def unmeasured_tag(row):
    if row['실행 상태 원문'] not in CODES:
        raise ValueError((row['행 ID'],row['실행 상태 원문']))
    code=CODES[row['실행 상태 원문']]
    failed=int(row['유효/실패/미측정'].split('/')[1].replace(',',''))
    return code+(str(failed) if failed else '')


def score_table(doc, rows, scores):
    table = grid(doc,WIDTHS,14)
    group = new_row(table, WIDTHS)
    labels = ((0,'실측 설정'),(3,'절대 깊이'),(7,'정렬 후'),(11,'경계'),(12,'속도'))
    group.cells[0].merge(group.cells[2])
    group.cells[3].merge(group.cells[6])
    group.cells[7].merge(group.cells[10])
    group.cells[12].merge(group.cells[13])
    for index,name in labels:
        contents(group.cells[index],name,7.5,10,fill=NAVY,bold=True,color=PAPER)
    header=new_row(table,WIDTHS)
    heads=['모델','실행','유/실/미',
           'AR ↓','R ↓','M ↓','δ ↑','AR ↓','R ↓','M ↓','δ ↑',
           '과 ↓' if scores[8].startswith('과검출') else 'F1 ↑','ms ↓','FPS ↑']
    for i,(cell,title) in enumerate(zip(header.cells, heads)):
        contents(cell,title,7.3,9.7,fill=TEAL if i>=11 else MUTED,bold=True,color=PAPER)
    for index,row in enumerate(rows):
        fill=GRAY if row['학습 확인']=='확인' else (LIGHT if index%2 else PAPER)
        tr=new_row(table,WIDTHS)
        model=row['모델']
        name_size=6.75 if len(model)>29 else 7.3
        contents(tr.cells[0],model,name_size,9.15,WD_ALIGN_PARAGRAPH.LEFT,fill,bold=True,url=row['공식 GitHub URL'])
        contents(tr.cells[1],handle(row,True),6.9,9.15,fill=fill)
        contents(tr.cells[2],row['유효/실패/미측정'],6.85,9.15,fill=fill)
        for cell,key in zip(tr.cells[3:],scores):
            digits=row[key].rstrip('†‡')
            contents(cell,digits,7.25,9.15,WD_ALIGN_PARAGRAPH.RIGHT,fill)


def compact_list(doc, rows):
    widths=[RENDER_WIDTH/3]*3
    table=grid(doc,widths,12)
    for i,row in enumerate(rows):
        if i%3==0:
            tr=new_row(table,widths)
            for cell in tr.cells:
                set_para(cell.paragraphs[0],8.45)
        cell=tr.cells[i%3]
        p=set_para(cell.paragraphs[0],8.55,align=WD_ALIGN_PARAGRAPH.LEFT)
        label=row['모델']
        link(p,label,row['공식 GitHub URL'],6.9 if len(label)>29 else 7.1,True)
        suffix=' '.join(s for s in (handle(row,True),unmeasured_tag(row)) if s)
        decorative_font(p.add_run(' · '+suffix),6.75,MUTED)
        shade(cell,GRAY if row['학습 확인']=='확인' else PAPER)


def sources_for_gallery(root,dataset,domain):
    folder=root/'대표 장면'/dataset
    keys=[
        ('rgb.jpg','RGB'),('gt.png','GT [m]'),('기존-DA-V2-Small.png','DA-V2-Small'),
        ('기존-Metric3D-V2-Small.png','Metric3D-V2-S'),
        ('신규-ZipDepth.png','ZipDepth'),
        ('신규-DepthART-S-'+('indoor' if domain=='실내' else 'outdoor')+'.png','DepthART-S'),
    ]
    for file,caption in keys:
        path=folder/file
        assert path.is_file(),path
        yield path,caption


def add_gallery(doc,root,dataset,domain,scratch):
    widths=[RENDER_WIDTH/6]*6
    table=grid(doc,widths,12)
    pictures=new_row(table,widths)
    captions=new_row(table,widths)
    for index,(source,caption) in enumerate(sources_for_gallery(root,dataset,domain)):
        output=scratch/f'{dataset}-{index}.jpg'
        with Image.open(source) as image:
            image=ImageOps.contain(image.convert('RGB'),(600,305),Image.Resampling.LANCZOS)
            # Maintain the scene aspect ratio in a neutral tile without crop or stretch.
            tile=Image.new('RGB',(600,305),'#edf3f3')
            tile.paste(image,((600-image.width)//2,(305-image.height)//2))
            tile.save(output,quality=92,optimize=True)
        pic=set_para(pictures.cells[index].paragraphs[0],45.4,align=WD_ALIGN_PARAGRAPH.CENTER)
        pic.add_run().add_picture(str(output),width=Mm(30.25))
        contents(captions.cells[index],caption,7.1,9.5,bold=True)


def cover(doc,summary):
    paragraph(doc,'MCSLAM  /  단안 깊이 벤치마크',9.3,8,bold=True,color=TEAL)
    paragraph(doc,'단안 깊이 추정 모델 통합 비교',24,8,bold=True)
    paragraph(doc,'실내 4개 · 실외 4개  |  4,689장  |  데이터셋당 87개 설정',11.5,11,bold=True,color=TEAL)
    paragraph(doc,'기존 본평가 실행 38개, 예비 전용 25개, CPU 진단 전용 9개와 신규 15개 설정을 통합했다. 프레임 목록, 결과 DB 및 보존된 실행 로그를 대조했다.',9.2,10)
    paragraph(doc,'실행 장비와 환경',11.3,3,bold=True)
    hardware=summary['hardware']
    ram=hardware['ram_bytes']/1024**3
    paragraph(doc,f'{hardware["cpu"]} · {hardware["cores"]}코어/{hardware["threads"]}스레드 · 물리 메모리 {ram:.2f} GiB(OS 기록)',8.5,2)
    paragraph(doc,f'{hardware["gpu"]} · VRAM {hardware["vram_mib"]:,} MiB · NVIDIA 드라이버 {hardware["driver"]}',8.5,2)
    paragraph(doc,f'{hardware["os"]} · Linux {hardware["kernel"]} · Python {hardware["python"]} · PyTorch {hardware["torch"]} · CUDA {hardware["torch_cuda"]}',8.5,2)
    paragraph(doc,'기존 Laina-NYU·DeepFactors는 TensorFlow 2.14.1 및 빌드 CUDA 11.8 경로를 사용했다.',8.5,9)
    paragraph(doc,'실행·가중치 참조',11.3,3,bold=True)
    paragraph(doc,'신규 루트 ~/depth_est_light_2025 · gpu-env/bin/python -u scripts/runner.py',8.25,2)
    paragraph(doc,'기존 루트 ~/depth_est_test · gpu-env/bin/python -u scripts/run_queue.py',8.25,2)
    paragraph(doc,'두 루트 공통 scripts/bench.py, scripts/adapters.py, scripts/metrics.py, results/scores.sqlite3. 기존 예비 기록은 results/probes.sqlite3. 신규 대조 자료는 results/legacy-snapshot/census.json.',8.25,2)
    paragraph(doc,'동봉 CSV 8개의 DB 실행 ID로 발표 연도·입력 형태·크기·정밀도·코드 경로·공식 가중치 파일·실행 로그·학습 출처를 찾을 수 있다. 모델명 클릭 시 각 모델의 공식 GitHub를 연다.',8.25,8)
    paragraph(doc,'평가 조건과 약호',11.3,3,bold=True)
    lines=[
        '단일 RGB, batch 1. GT는 유한·양수 카메라 Z 깊이. 입력 크기와 카메라 내부표정 사용 여부는 설정별 CSV에 있다. TUM RGB-D는 타임스탬프 차 20 ms 미만의 일대일 매칭을 사용했다.',
        '절대 깊이는 GT 정렬 없이 계산. 정렬 후 깊이는 프레임별 역깊이를 GT 역깊이에 비음수 기울기·절편의 최소제곱으로 맞추고 최댓값의 역수 하한을 적용했다. 지표는 채점된 프레임의 산술평균이다.',
        'AR은 AbsRel(%), R은 RMSE(m), M은 MAE(m), δ는 δ1(깊이 비율 1.25 미만 %). F1은 깊이 경계 F1(%). 과는 GT 양성 경계가 없는 데이터의 유효 인접 쌍 1,000개당 경계 오검출 수다. 경계는 깊이비 1.10, 유효 인접 쌍 1,000개 이상과 7×7 타원 허용 오차를 사용했다.',
        'ms는 평균 장당 처리 시간이며 FPS는 1000/평균 ms다. 파일 읽기 후 CUDA 동기화부터 모델 전처리·전송·추론·후처리·CPU 복사와 종료 동기화까지 측정했다. 별도 워밍업 없이 첫 성공 프레임을 포함한다. 예비 실행은 본평가 평균에서 제외했다.',
        '실행 칸은 DB 실행 ID의 앞 6자리. N은 신규, †는 구규약 원값, ‡는 소수 프레임 예비 실측이다. †와 ‡는 공통 본평가와 직접 비교할 수 없다. 유/실/미는 유효·실패·미계측 장수다. 회색은 해당 데이터셋 학습 사용 확인이다.',
        'O/L은 6GB VRAM 부족(추론/로드), W는 공식 가중치 미확보, E는 예비 실패, P는 해당 데이터셋 예비 기록 없음, C는 CPU 진단, U는 본평가 미측정이다. 약호 뒤 숫자는 실패 장수다. 점수 칸의 -는 해당 없음 또는 미측정이다.',
    ]
    for i,line in enumerate(lines,1):
        paragraph(doc,f'{i}. {line}',8.4,4)
    paragraph(doc,'실행 결과와 비교 시 유의점',11.3,3,before=4,bold=True)
    paragraph(doc,'신규 14개 설정을 실제 CUDA에서 실행했다. 13개는 각각 4,689장 전부를 채점했고, Depth Pro 2-S는 유효 GT 영역에서 비유한 출력이 발생해 3,391장을 채점했다. MG-Mono는 저자 공유 오류 117로 가중치를 확보하지 못했다.',8.5,4)
    paragraph(doc,'FD-Depth NYU는 공개 인코더의 커널 설정과 NYU 디코더로 가중치를 엄격히 로드했다. Delta는 공통 평가 시야를 유지하도록 전체 RGB를 384×384로 맞췄다. 대표 그림의 예측은 GT 기준 역깊이 정렬을 적용했다. 제공한 대표 장면 폴더에는 189개 원본 비교 그림이 있다.',8.5,4)
    p=paragraph(doc,'데이터 출처  ',8.5,2,before=6,color=MUTED)
    link(p,'MoGe 평가 배포','https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation',8.5)
    decorative_font(p.add_run('  ·  '),8.5)
    link(p,'TUM RGB-D 원본','https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download',8.5)


def dataset_page(doc,source,record,number,summary,cameras,scratch):
    identifier,name,domain,desc,url=record
    title=paragraph(doc,f'{number}. {name} ({domain})',16.5,3,line=20,bold=True)
    title.paragraph_format.page_break_before=True
    add_gallery(doc,source,identifier,domain,scratch)
    scores,rows=read_rows(source/'CSV'/f'{identifier}.csv')
    frame=summary['scenes'][identifier]
    n=int(rows[0]['평가목록 장수'])
    sizes=cameras[identifier]['sizes']
    if 1<=len(sizes)<=3:
        span=' / '.join(sizes)
    else:
        elements=[tuple(map(int,s.split('×'))) for s in sizes]
        span=f'{min(x for x,y in elements)}–{max(x for x,y in elements)} × {min(y for x,y in elements)}–{max(y for x,y in elements)}'
    p=paragraph(doc,f'• {desc}  배포 RGB {span}px(W×H), 평가 {n:,}장.  ',7.4,1,before=1,line=9.25)
    link(p,'원본',url,7.4)
    paragraph(doc,f'• 대표 프레임 {frame}. GT와 정렬 예측은 같은 깊이 색 범위다.',7.4,2,line=9.25)
    subset=[row for row in rows if has_score(row,scores)]
    blank=[row for row in rows if not has_score(row,scores)]
    score_table(doc,subset,scores)
    paragraph(doc,f'수치 없는 설정 {len(blank)}개',7.65,1,before=2,line=9,bold=True)
    compact_list(doc,blank)
    paragraph(doc,'모델명 → 공식 GitHub  ·  회색은 학습 사용 확인  ·  ↓ 낮을수록, ↑ 높을수록 우수  ·  † 구규약, ‡ 예비 실측',7.05,0,before=2,line=8.8,bold=True)
    paragraph(doc,'O/L 6GB OOM(추론/로드) · W 가중치 미확보 · E 예비 실패 · P 예비 기록 없음 · C CPU 진단 · U 미측정',7.0,0,line=8.8)
    return dict(dataset=identifier, measured=len(subset), grouped=len(blank), pictures=6)


def generate(source,output,cameras):
    doc=Document()
    page=doc.sections[0]
    page.page_width,page.page_height=Mm(210),Mm(297)
    page.left_margin=page.right_margin=Mm(8)
    page.top_margin=Mm(8)
    page.bottom_margin=Mm(8)
    page.footer_distance=Mm(4)
    doc.core_properties.title=TITLE
    doc.core_properties.subject='실내외 8개 데이터셋의 단안 깊이 통합 비교'
    doc.core_properties.author='MCSLAM'
    footer=set_para(page.footer.paragraphs[0],8,align=WD_ALIGN_PARAGRAPH.RIGHT)
    field=OxmlElement('w:fldSimple')
    field.set(qn('w:instr'),'PAGE')
    footer._p.append(field)
    summary=json.loads((source/'summary.json').read_text())
    cover(doc,summary)
    proof=[]
    with TemporaryDirectory(prefix='integrated-a4-images.') as scratch:
        for number,record in enumerate(DATASETS,1):
            proof.append(dataset_page(doc,source,record,number,summary,cameras,Path(scratch)))
        doc.save(output)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('cameras',type=Path)
    opts=parser.parse_args()
    print(json.dumps(generate(opts.source,opts.output,json.loads(opts.cameras.read_text())),ensure_ascii=False))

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
from PIL import Image, ImageFont, ImageOps
from functools import lru_cache
import unicodedata

from result_labels import designation, name_counts, number_cells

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

WIDTHS = [59, 15, 11.7, 9.3, 9.3, 9.2, 13, 13, 11.7, 9.2, 9.4, 11.7, 12.5]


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


@lru_cache(maxsize=None)
def label_font(size,bold):
    variant='Bold' if bold else 'Regular'
    font=f'/usr/share/fonts/truetype/liberation2/LiberationSans-{variant}.ttf'
    if not Path(font).is_file():
        mac_font = Path('/System/Library/Fonts/Supplemental') / ('Arial Bold.ttf' if bold else 'Arial.ttf')
        font = str(mac_font) if mac_font.is_file() else ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    return ImageFont.truetype(font, round(size*12))


def text_width(value,size,bold=False):
    font=label_font(size,bold)
    wide=sum(unicodedata.east_asian_width(c) in ('W','F') for c in value)
    latin=''.join(c for c in value if unicodedata.east_asian_width(c) not in ('W','F'))
    return wide*size+font.getlength(latin)/12


def label_layout(row,names,width,size):
    model=row['모델']
    settings=designation(row,names)
    description=f'({settings})' if settings else ''
    total=text_width(model,size,True)+text_width(' '+description,size-.1)
    two_lines=bool(description) and total>width*72/25.4-4.2
    return model,description,two_lines


def label_paragraph(p,row,layout,size,line):
    model,description,two_lines=layout
    set_para(p,line,align=WD_ALIGN_PARAGRAPH.LEFT)
    link(p,model,row['공식 GitHub URL'],size,True)
    if description:
        run=decorative_font(p.add_run(),size-.1,MUTED)
        if two_lines:
            run.add_break()
        else:
            run.add_text(' ')
        run.add_text(description)


def score_table(doc, rows, scores, names):
    table = grid(doc,WIDTHS,14)
    group = new_row(table, WIDTHS)
    labels = ((0,'실측 설정'),(2,'절대 깊이'),(6,'정렬 후'),(10,'경계'),(11,'속도'))
    group.cells[0].merge(group.cells[1])
    group.cells[2].merge(group.cells[5])
    group.cells[6].merge(group.cells[9])
    group.cells[11].merge(group.cells[12])
    for index,name in labels:
        contents(group.cells[index],name,7.5,9.5,fill=NAVY,bold=True,color=PAPER)
    header=new_row(table,WIDTHS)
    heads=['모델 (설정)','유/실/미',
           'AR ↓','R ↓','M ↓','δ ↑','AR ↓','R ↓','M ↓','δ ↑',
           '과 ↓' if scores[8].startswith('과검출') else 'F1 ↑','ms ↓','FPS ↑']
    for i,(cell,title) in enumerate(zip(header.cells, heads)):
        contents(cell,title,7.3,9.4,fill=TEAL if i>=10 else MUTED,bold=True,color=PAPER)
    for index,row in enumerate(rows):
        fill=GRAY if row['학습 확인']=='확인' else (LIGHT if index%2 else PAPER)
        tr=new_row(table,WIDTHS)
        layout=label_layout(row,names,WIDTHS[0],7.2)
        label_paragraph(tr.cells[0].paragraphs[0],row,layout,7.2,8.7)
        shade(tr.cells[0],fill)
        for i,(cell,value) in enumerate(zip(tr.cells[1:],number_cells(row,scores))):
            contents(cell,value,6.85 if i==0 else 7.25,8.7,
                     WD_ALIGN_PARAGRAPH.CENTER if i==0 else WD_ALIGN_PARAGRAPH.RIGHT,fill)


def compact_list(doc,rows,names):
    widths=[RENDER_WIDTH/3]*3
    table=grid(doc,widths,14)
    tr=new_row(table,widths)
    plan=[label_layout(row,names,widths[0],7.0) for row in rows]
    lengths=[2 if parts[2] else 1 for parts in plan]
    best=min(((max(sum(lengths[:i]),sum(lengths[i:j]),sum(lengths[j:])),i,j)
              for i in range(1,len(rows)-1) for j in range(i+1,len(rows))))
    _,left,right=best
    for column,(start,end) in enumerate(zip([0,left,right],[left,right,len(rows)])):
        cell=tr.cells[column]
        cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
        for index in range(start,end):
            row=rows[index]
            p=cell.paragraphs[0] if index==start else cell.add_paragraph()
            label_paragraph(p,row,plan[index],7.0,8.05)
            if row['학습 확인']=='확인':
                props=p._p.get_or_add_pPr()
                marker=OxmlElement('w:shd')
                marker.set(qn('w:fill'),GRAY)
                props.insert_element_before(marker,'w:spacing','w:ind','w:contextualSpacing','w:jc','w:rPr')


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


METRIC_GUIDE = [
    ('평가 대상과 집계', '단일 RGB 한 장을 입력한다. GT는 카메라 광축 방향으로 잰 정답 깊이(m)다. 예측을 GT 크기에 맞춘 뒤 유한한 양수 GT 픽셀에서 채점한다. 깊이 정확도 네 지표는 각 프레임에서 먼저 계산하고, 채점에 성공한 프레임에 같은 가중치를 주어 평균한다. TUM RGB-D는 촬영 시각 차가 20 ms 미만인 RGB·깊이 쌍을 일대일로 연결했다.'),
    ('절대 깊이와 정렬 후 깊이', '절대 열은 미터를 출력하는 모델의 예측을 그대로 채점한다. 정렬 후 열은 프레임마다 예측 역깊이의 배율(0 이상)과 절편을 GT 역깊이에 최소제곱으로 맞춘 뒤 깊이로 환산한다. 이때 정렬 깊이의 상한은 그 프레임의 최대 GT 깊이다. 정렬 후 점수는 실제 거리의 배율이 달라도 장면의 앞뒤와 깊이 변화가 얼마나 잘 복원되는지 보여준다.'),
    ('AR ↓  ·  AbsRel (%)', '픽셀마다 절대 오차를 정답 깊이로 나눈 뒤 평균해 백분율로 표시한다. 예를 들어 2 m를 2.2 m로 예측하면 그 픽셀의 오차는 10%다. 같은 0.2 m 오차라도 가까운 물체에서 더 크게 반영된다.'),
    ('R ↓  ·  RMSE (m)', '픽셀 오차를 제곱해 평균한 뒤 제곱근을 취한다. 일부 영역에서 거리를 크게 빗나간 모델은 이 값이 특히 커진다.'),
    ('M ↓  ·  MAE (m)', '픽셀별 절대 오차를 평균한다. 예를 들어 절대 깊이 열의 M이 0.30 m라면 평균적으로 정답과 30 cm 차이가 난다.'),
    ('δ ↑  ·  δ1 (%)', '예측과 정답 중 큰 값을 작은 값으로 나눈 비율이 1.25 미만인 픽셀의 비율이다. 정답이 2 m이면 1.6 m 초과, 2.5 m 미만을 정답으로 센다. 양수가 아닌 예측은 기준을 통과하지 못한다.'),
    ('F1 ↑  ·  경계 일치도 (%)', '상하·좌우로 이웃한 두 유효 픽셀의 깊이비가 1.10 이상이면 경계로 잡는다. 정렬한 예측과 GT의 경계를 7×7 타원 범위에서 매칭한다. 예측 경계 중 GT와 맞은 비율(정밀도)과 GT 경계 중 찾아낸 비율(재현율)을 전체 평가 프레임의 경계 개수로 계산한 뒤 조화평균한다.'),
    ('과 ↓  ·  경계 오검출 (‰)', '경계 평가는 유효 인접 쌍이 1,000개 이상인 프레임만 사용한다. 이들에 GT 경계가 하나도 없으면 F1 대신 유효 인접 쌍 1,000개당 잘못 예측한 경계 픽셀 수를 표시한다. 0이면 해당 영역에 가짜 경계가 없었다는 뜻이다.'),
    ('ms ↓  ·  FPS ↑', '배치 1에서 GPU를 동기화하고 전처리·전송·추론·후처리·CPU 반환까지 잰다. 파일 읽기와 채점은 시간에서 제외한다. ms는 성공한 프레임의 평균 장당 시간이고 FPS는 1,000 ÷ 평균 ms다. 50 ms/장이면 20 FPS다. 본평가는 별도 워밍업 없이 첫 성공 프레임도 포함한다.'),
    ('표를 비교할 때', '유/실/미는 채점 성공·실패·미측정 장수다. 성공 장수가 다르면 점수의 비교 대상도 달라진다. 회색 행은 해당 데이터셋을 학습에 사용한 모델이고, 대시(–)는 해당 없음 또는 미측정이다. 괄호에는 입력 크기·정밀도·예비 여부 등 설정 차이를 적었다. 이전 규약과 예비 결과는 별도 참고값이다.'),
]


def metric_guide(doc):
    paragraph(doc, '평가지표와 표 읽는 법', 12, 4, bold=True)
    for label, description in METRIC_GUIDE:
        p = set_para(doc.add_paragraph(), 11.8, after=3)
        decorative_font(p.add_run(label + '   '), 9, TEAL, bold=True)
        decorative_font(p.add_run(description), 9)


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
    paragraph(doc,'동봉 CSV 8개의 DB 실행 ID로 발표 연도·입력 형태·크기·정밀도·코드 경로·공식 가중치 파일·실행 로그·학습 출처를 찾을 수 있다. 원시 실행 ID는 CSV에 있다. 모델명 클릭 시 공식 GitHub를 연다.',8.25,8)
    metric_guide(doc)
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
    names=name_counts(rows)
    labels=[(r['모델'],designation(r,names)) for r in rows]
    assert len(set(labels))==len(rows),(identifier,[item for item in labels if labels.count(item)>1])
    score_table(doc,subset,scores,names)
    paragraph(doc,f'수치 없는 설정 {len(blank)}개',7.65,1,before=2,line=9,bold=True)
    compact_list(doc,blank,names)
    paragraph(doc,'모델명 → 공식 GitHub  ·  회색은 학습 사용 확인  ·  ↓ 낮을수록, ↑ 높을수록 우수',7.05,0,before=2,line=8.8,bold=True)
    paragraph(doc,'이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정',7.0,0,line=8.8)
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

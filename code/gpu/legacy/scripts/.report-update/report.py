"""Create Korean results from complete, exact-manifest CUDA runs."""
from collections import defaultdict
from datetime import datetime
from fnmatch import fnmatchcase
import json
from pathlib import Path
import sqlite3
from statistics import mean, median
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Cm, Pt, RGBColor

from metrics import METRICS_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
DATASETS = {
    'NYUv2': ('실내', '공식 테스트 654장. 반사·투명 영역을 배포자 마스크로 제외. GT 상한 5m.',
              'RGB-D Kinect. 배포본의 프레임별 정규화 내부표정을 픽셀 좌표로 환산.',
              'https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html'),
    'iBims-1': ('실내', '공개 독립 깊이 벤치마크의 MoGe 공식 목록 전체.',
                'RGB 카메라 및 지상 레이저 스캔. 배포본 내부표정.',
                'https://www.asg.ed.tum.de/photogrammetrie/ibims1/'),
    'HAMMER': ('실내', 'MoGe 배포의 공식 평가 목록 전체.',
               '다중 센서 장비의 선택된 단일 RGB 프레임과 등록 GT. 프레임별 내부표정.',
               'https://www.campar.in.tum.de/Chair/ProjectHammer'),
    'TUM-fr3-walking_xyz': ('실내', '공개 fr3/walking_xyz 한 시퀀스의 RGB 및 깊이 목록을 타임스탬프로 짝지음.',
                            'Freiburg 3 Kinect. 사전 등록된 640×480 RGB-D와 공식 RGB 내부표정 fx 535.4, fy 539.2, cx 320.1, cy 247.6 px.',
                            'https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download'),
    'KITTI': ('실외', 'MoGe가 제공하는 Eigen 테스트 목록 652장.',
              '주행 RGB 카메라와 투영 LiDAR. 이미지별 내부표정. 유효 GT가 희소함.',
              'https://www.cvlibs.net/datasets/kitti/'),
    'DDAD': ('실외', 'MoGe가 원본 검증 분할에서 균등 선택한 공식 목록 1,000장. 차량 차체가 보이는 영역은 배포 단계에서 잘림.',
             '차량 다중 카메라 중 각 프레임은 개별 RGB 한 장. 유효 LiDAR GT와 잘림을 반영한 내부표정.',
             'https://github.com/TRI-ML/DDAD'),
    'DIODE': ('실외', '검증 분할의 패키지 771장 중 원본 devkit의 장면·스캔 분류로 확인한 실외 446장.',
              'FARO 스캔 기반 GT. MoGe의 FOV 보정 내부표정과 경계 마스크.',
              'https://diode-dataset.org/'),
    'ETH3D': ('실외', 'MoGe 공식 목록 454장 중 공식 사이트의 실외 장면으로 확인된 6개 장면 235장.',
              '고해상도 DSLR과 스캔 GT. 배포본의 다운샘플 해상도 및 내부표정.',
              'https://www.eth3d.net/datasets'),
}
STATE = {'waiting-for-files': '체크포인트·코드 준비 중', 'probing': 'GPU 시험 중',
         'running': '전체 GPU 평가 중', 'execution-failed': 'GPU 실행 실패',
         'incomplete': '프레임 누락으로 미완료', 'available-complete': '준비된 데이터 완료',
         'complete': '완료'}

def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default

def training_info(name, dataset, evidence):
    return next((row[dataset] for match, row in evidence.items()
                 if dataset in row and fnmatchcase(name, match)), ('미확인', '', ''))

def reading():
    live = OUT / 'scores.sqlite3'
    if not live.exists():
        return {}, {}
    # Keep the report and verifier on the same transactional snapshot while GPU jobs write.
    target = OUT / 'scores-report.sqlite3'
    temporary = OUT / 'scores-report.tmp'
    if temporary.exists():
        temporary.unlink()
    with sqlite3.connect(f'file:{live}?mode=ro', uri=True, timeout=30) as source:
        with sqlite3.connect(temporary) as destination:
            source.backup(destination)
    temporary.replace(target)
    grouped = defaultdict(dict)
    with sqlite3.connect(f'file:{target}?mode=ro', uri=True, timeout=30) as db:
        try:
            runs = {key: json.loads(config) for key, config in db.execute(
                "SELECT model, settings FROM runs WHERE json_extract(settings,'$.metrics_protocol')=?",
                (METRICS_PROTOCOL,)
            )}
            for key, dataset, frame, ms, memory, scores in db.execute('SELECT * FROM frames'):
                grouped[key, dataset][frame] = (json.loads(scores), ms, memory)
        except sqlite3.OperationalError as exc:
            if 'no such table' not in str(exc):
                raise
            return {}, {}
    return runs, grouped

def summarize(records, kind):
    scores = [row[0] for row in records]
    absolute = list(map(mean, zip(*(s['absolute'] for s in scores)))) if kind == 'metric' else None
    relative = list(map(mean, zip(*(s['relative'] for s in scores))))
    edges = [s['edge'] for s in scores if s['edge'] is not None]
    f1 = None
    if edges:
        tp_pred, n_pred, tp_gt, n_gt = map(sum, zip(*edges))
        if n_gt:
            precision = tp_pred / n_pred if n_pred else 0
            recall = tp_gt / n_gt
            f1 = 200 * precision * recall / (precision + recall) if precision + recall else 0.
    times_ms = [row[1] for row in records]
    if any(value is None or value <= 0 for value in times_ms):
        raise ValueError('A successful frame is missing its synchronized elapsed time')
    mean_ms = mean(times_ms)
    return dict(mean_ms=mean_ms, fps=1000 / mean_ms, absolute=absolute, relative=relative, edge_f1=f1, edge_frames=len(edges),
                gt_coverage=sum(s['valid'] for s in scores) / sum(s['pixels'] for s in scores),
                edge_pairs=sum(s['edge_pairs'] for s in scores),
                nonpositive_metric=sum(s.get('nonpositive_metric') or 0 for s in scores),
                nonpositive_aligned=sum(s['nonpositive_aligned'] for s in scores),
                median_ms=median(row[1] for row in records), max_mib=max(row[2] for row in records))

def dataset_results(dataset, rows, models, runs, grouped):
    ids = {row['id'] for row in rows}
    by_model = defaultdict(list)
    for key, config in runs.items():
        checked = grouped.get((key, dataset), {})
        ok = {frame: value for frame, value in checked.items() if frame in ids and 'error' not in value[0]}
        by_model[key.rsplit('@', 1)[0]].append((len(ok), key, config, ok))
    result = {}
    for name, spec in models.items():
        if name not in by_model:
            result[name] = dict(complete=False, n=0)
            continue
        n, key, config, ok = max(by_model[name], key=lambda option: option[0])
        item = dict(complete=bool(ids) and n == len(ids), n=n, settings=config, run=key)
        if item['complete']:
            assert ids == set(ok)
            item.update(summarize(list(ok.values()), spec['kind']))
        result[name] = item
    return result

def font(run, size, color=None, bold=False):
    run.font.name = 'Malgun Gothic'
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), '맑은 고딕')
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)

def source_link(paragraph, label, url):
    if label:
        paragraph.add_run(label + '   ')
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    props = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '1D5687')
    props.append(color)
    run.append(props)
    content = OxmlElement('w:t')
    content.text = url
    run.append(content)
    link.append(run)
    paragraph._p.append(link)


def cell_text(cell, text, head=False, fill=None):
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    font(p.add_run(text), 8, 'FFFFFF' if head else '202932', head)
    if fill:
        tag = OxmlElement('w:shd')
        tag.set(qn('w:fill'), fill)
        cell._tc.get_or_add_tcPr().append(tag)

def columns(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for index, width in enumerate(widths):
        table.columns[index].width = Cm(width)

def table_row(table, widths, values, header=False, gray=False):
    row = table.add_row()
    props = row._tr.get_or_add_trPr()
    props.append(OxmlElement('w:cantSplit'))
    if header:
        props.append(OxmlElement('w:tblHeader'))
    for cell, width, value in zip(row.cells, widths, values):
        cell.width = Cm(width)
        cell_text(cell, value, head=header, fill='243D54' if header else ('E2E4E7' if gray else None))
    return row

def f(value):
    return f'{value:.3f}' if value is not None else '—'

def profile(settings):
    return ' · '.join(f'{label} {settings[key]}' for key, label in
                      [('DEPTH_INPUT_SIZE','입력'),('DEPTH_SIZE_REFERENCE','변 기준'),('MOGE_RESOLUTION_LEVEL','해상도 단계'),
                       ('UNIDEPTH_RESOLUTION_LEVEL','해상도 단계')] if key in settings) or '공식 입력 크기'

def build():
    models = load(ROOT/'scripts/models.json', {})
    evidence = load(ROOT/'scripts/training_evidence.json', {})
    audit = load(OUT/'data-audit.json', {})
    manifests = load(OUT/'data-manifest.json', {})
    statuses = load(OUT/'queue-status.json', {})
    cameras = load(OUT/'dataset-cameras.json', {})
    timing_replays = load(OUT/'timing-replays.json', {})
    runs, grouped = reading()
    summaries = {key: dataset_results(key, manifests.get(key, []), models, runs, grouped) for key in DATASETS}
    names = list(models)
    all_rows = [name for name in names if all(summaries[key][name]['complete'] for key in DATASETS)]
    resolved = all(name in all_rows or models[name].get('status') or
                   statuses.get(name, {}).get('state') in ('execution-failed', 'incomplete')
                   for name in names)
    complete = len(manifests) == 8 and resolved and all(
        item['state'] == 'complete' for item in timing_replays.values()
    )
    document = Document()
    section= document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Cm(29.7), Cm(21)
    section.left_margin = section.right_margin = Cm(1.4)
    section.top_margin = section.bottom_margin = Cm(1.35)
    normal = document.styles['Normal']
    normal.font.name = 'Malgun Gothic'
    normal.font.size = Pt(10)
    normal._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), '맑은 고딕')
    document.core_properties.title = '단일 RGB 깊이 추정 GPU 평가'
    document.add_heading('단일 RGB 깊이 추정 GPU 평가', 0)
    document.add_paragraph(f'{datetime.now().astimezone():%Y-%m-%d %H:%M %Z} · '
                           f'전체 8개 데이터셋 완료 모델 {len(all_rows)}개 · '
                           + ('검증 결과' if complete else '진행 스냅샷'))
    document.add_paragraph('MCSLAM 관련 단안 깊이 모델 조사 문서의 SLAM별 깊이 사용 방식, 단독 정확도 비교, '
                           '모델 교체 실험 및 권장 비교 목록을 바탕으로 단일 RGB 입력을 처리하는 공개 모델을 평가했다. '
                           '추론 입력은 모델별 RGB 및 해당 카메라 조건으로 제한했다.')
    document.add_heading('평가 조건', level=1)
    document.add_paragraph('원격 장비의 NVIDIA GeForce GTX 1660 SUPER 6 GiB에서 모델을 한 개씩 실행했다. '
                           '체크포인트와 입력 크기, 정밀도, 내부표정 사용을 실행별로 기록했다. '
                           'FP16으로 실행한 행에는 메모리 절약 설정을 표시했다. TUM은 매 프레임을 개별 추론했다.')
    document.add_paragraph('Metric3D는 모델 입력으로 환산한 fx를 1000px로 나눠 정규 카메라 깊이를 '
                           '미터로 변환했다. DA3Metric은 같은 입력 좌표계의 fx와 fy 평균을 300px로 '
                           '나눠 적용했다. 이 두 변환의 입력은 카메라 내부표정이다.')
    document.add_paragraph('GT는 유효하고 양수인 카메라 Z 깊이만 사용했다. MoGe 배포 PNG의 로그 저장값을 미터로 복원했다. '
                           'TUM 깊이 PNG는 5000으로 나눴다. TUM은 절대 타임스탬프 차가 20ms 미만인 후보를 '
                           '시간차 순서로 일대일 매칭했다. 모델별 예측을 원래 GT 픽셀 좌표에 맞춰 평가했다.')
    document.add_paragraph('속도는 batch=1 기준이다. RGB·GT를 읽은 후 GPU를 동기화하고 타이머를 시작했다. '
                           '모델 입력 전처리, 장치 전송, 추론, 모델 출력 후처리와 CPU로의 결과 전송을 거친 뒤 '
                           'GPU를 다시 동기화하고 타이머를 종료했다. 평가용 크기 조정, GT 점수 계산과 DB 저장은 계측 구간 밖에서 수행했다. '
                           '별도 GPU 시험 프레임은 집계에서 제외했고, 본평가의 첫 성공 프레임을 포함했다. '
                           '시간은 정확도와 동일한 성공 프레임의 산술평균이며 FPS는 1000을 평균 ms로 나눈 값이다.')
    if any(item['state'] != 'complete' for item in timing_replays.values()):
        document.add_paragraph('진행 현황에는 현재 DB의 실측 시간이 표시된다. 초기 실행 전환 중 GPU 작업이 '
                               '겹친 일부 조합은 동일 프레임 전체를 단독으로 재계측한다.')
    document.add_paragraph('절대 지표는 GT 스케일·시프트 정렬 없이 산출했다. 상대 지표는 각 이미지에서 '
                           '예측 역깊이와 GT 역깊이를 비음수 스케일을 사용하는 최소제곱 스케일·시프트로 정렬했다. '
                           '정렬 역깊이에 그 프레임의 최대 유효 GT 깊이의 역수를 하한으로 적용한 뒤 깊이로 변환했다. '
                           '네 지표는 이미지별 값을 계산한 후 동일 가중 평균했다. '
                           'δ₁은 예측값과 GT의 양방향 비율 중 큰 값이 1.25 미만인 픽셀의 비율이다.')
    source_link(document.add_paragraph(), '상대 역깊이 하한 근거',
                'https://arxiv.org/html/2507.02546#A1.SS3')
    document.add_paragraph('경계 F1은 정렬된 깊이에서 인접한 유효 GT 픽셀 쌍의 로그 깊이 차가 log(1.10) 이상인 경계를 사용했다. '
                           '가로·세로 쌍이 합계 1,000개 이상인 프레임에서 3px 허용 거리로 정밀도와 재현율을 구했다. '
                           '모든 해당 프레임에서 경계 픽셀 수를 합산한 뒤 F1을 계산했다. 경계 후보를 측정된 유효 GT 픽셀 쌍으로 제한했다.')
    document.add_paragraph('모델과 데이터셋 조합의 프레임 ID가 해당 평가 목록과 모두 일치할 때 수치가 표시된다. '
                           '절대 깊이 단위가 없는 모델의 절대 지표는 —로 표시한다. '
                           '회색 표시는 같은 원천 데이터셋을 학습에 사용했다는 공개 근거를 뜻한다. '
                           '개별 테스트 프레임의 학습 포함 여부는 별도 확인 대상이다.')
    document.add_paragraph('초기 검증에서 상대 깊이의 역변환 상한을 수정했다. 표는 수정한 평가 규칙으로 GPU에서 '
                           '다시 평가한 실측값을 표시한다. 초기 평가는 원격 원본 데이터베이스에 남겨 두었다.')
    source_link(document.add_paragraph(), '배포본 및 깊이 형식 근거',
                'https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation')
    document.add_paragraph('TUM 원본과 미러의 파일 길이 및 원본 지정 구간 바이트를 비교했다. '
                           '미러 전체 해시와 gzip 무결성 검사를 기록했다. '
                           'MoGe 배포 페이지의 DIODE 실외 수는 458장으로 안내되며, '
                           '이 평가의 446장은 다운로드 패키지와 원본 devkit를 대조한 결과다. '
                           '패키지 771장 모두 원본 장면·스캔과 대조되며 개별 프레임 ID 완전 일치는 612장이다.')
    for dataset, (where, split, camera, source) in DATASETS.items():
        document.add_page_break()
        document.add_heading(f'{dataset} · {where}', level=1)
        document.add_paragraph(f'{split} {camera}')
        a = audit.get(dataset, {})
        eligible = len(manifests.get(dataset, []))
        if a:
            extra = ''
            if dataset.startswith('TUM'):
                extra = (f' · 미매칭 RGB {len(a.get("rgb_unpaired", []))}장 · 미매칭 깊이 '
                         f'{len(a.get("gt_unpaired", []))}장')
            document.add_paragraph(f'원본 평가 목록 {a.get("listed", 0):,}장 · 사용 {eligible:,}장 · '
                                   f'실내 제외 {len(a.get("excluded", []))}장 · 누락 파일 프레임 '
                                   f'{len(a.get("missing", []))}장{extra}')
        camera_stats = cameras.get(dataset)
        if camera_stats and not camera_stats['errors']:
            shapes = ', '.join(f'{size} {number:,}장' for size, number in
                               sorted(camera_stats['sizes'].items(), key=lambda pair: -pair[1]))
            fx, fy = camera_stats['fx_px'], camera_stats['fy_px']
            document.add_paragraph(f'배포 RGB 규격 {shapes} · fx {fx[0]:.1f}–{fx[-1]:.1f}px · '
                                   f'fy {fy[0]:.1f}–{fy[-1]:.1f}px')
        source_link(document.add_paragraph(), '출처', source)
        document.add_paragraph('↓ 낮을수록 좋음 (오차·평균 처리 시간)    ↑ 높을수록 좋음 (δ₁·경계 F1·FPS)')
        widths = [4.05, 3.35, 1.65, 1.45, 1.45, 1.4, 1.65, 1.45, 1.45, 1.4, 1.4, 1.9, 1.75, 1.75]
        t = document.add_table(rows=0, cols=len(widths))
        caption = OxmlElement('w:tblCaption')
        caption.set(qn('w:val'), dataset)
        t._tbl.tblPr.append(caption)
        columns(t, widths)
        table_row(t, widths, ['모델', '입력·상태', '절대 AbsRel (%) ↓', '절대 RMSE (m) ↓',
                              '절대 MAE (m) ↓','절대 δ₁ (%) ↑', '정렬 AbsRel (%) ↓',
                              '정렬 RMSE (m) ↓', '정렬 MAE (m) ↓','정렬 δ₁ (%) ↑',
                              '경계 F1 (%) ↑', '평균 한 장 처리 시간 (ms/장) ↓', 'FPS (장/초) ↑', '평가 장수'], header=True)
        sources = set()
        edge_notes = []
        for name, spec in models.items():
            speed = [None, None]
            result = summaries[dataset][name]
            use, evidence_text, evidence_url = training_info(name, dataset, evidence)
            complete_here = result['complete']
            if complete_here:
                settings = result['settings']
                mode = ('FP16' if settings.get('DEPTH_FP16')=='1' else 'FP32')
                status = f'{spec["camera"]}\n{profile(settings)} · {mode}'
                metrics = [*(result['absolute'] or [None]*4), *result['relative'], result['edge_f1']]
                edge_notes.append(result)
                speed = [result['mean_ms'], result['fps']]
            else:
                state = statuses.get(name, {}).get('state')
                status = spec.get('status') or STATE.get(state, '대기')
                metrics = [None]*9
            table_row(t, widths, [name, status, *(f(value) for value in [*metrics, *speed]),
                                  f'{result["n"]:,}/{eligible:,}'], gray=use=='사용 확인')
            if evidence_url:
                sources.add((evidence_text,evidence_url))
        if edge_notes:
            edge_frames = min(row['edge_frames'] for row in edge_notes)
            gt_coverage = min(row['gt_coverage'] for row in edge_notes)
            document.add_paragraph(f'유효 GT 픽셀 비율 {gt_coverage:.1%} · 경계 계산 대상 {edge_frames:,}/{eligible:,}장.')
        legend = document.add_paragraph('회색 행은 학습 사용 확인. 공개 학습·평가 목록 근거는 아래에 표시. 그 외 학습 사용은 미확인.')
        shade = OxmlElement('w:shd')
        shade.set(qn('w:fill'), 'E2E4E7')
        legend._p.get_or_add_pPr().append(shade)
        for desc, url in sorted(sources):
            source_link(document.add_paragraph(), desc, url)
    document.add_page_break()
    document.add_heading('체크포인트 및 실행 기록', level=1)
    for name, item in models.items():
        status = statuses.get(name, {})
        if name in all_rows:
            label = '8개 데이터셋 전체 평가 완료'
        else:
            label = item.get('status') or STATE.get(status.get('state'), '대기')
        n_full = sum(summaries[dataset][name]['complete'] for dataset in DATASETS)
        details = [name, label, f'완료 데이터셋 {n_full}/8']
        if 'reason' in item:
            details.append(item['reason'])
        if status.get('log'):
            details.append(status['log'])
        if status.get('state') in {'execution-failed','incomplete'} and status.get('tail'):
            lines = [line for line in status['tail'].splitlines() if line.strip()]
            if lines:
                details.append(lines[-1].replace(';', ' ').replace('；',' '))
        source_link(document.add_paragraph(), ' · '.join(details), item['source'])
    document.add_heading('조사 문서의 적용 범위', level=1)
    document.add_paragraph('원본의 다섯 절과 SLAM 시스템 29건을 대조했다. 시스템별 깊이 prior의 모델 행 또는 '
                           '시계열 평가 조건은 원문 링크와 함께 survey-scope.json에 기록했다.')
    document.add_heading('별도 시계열·복원 계열', level=1)
    document.add_paragraph('DROID-SLAM, NeRF-SLAM, GO-SLAM의 대응점·시차 깊이와 MGS-SLAM의 Fast MVS는 '
                           '프레임 간 기하에 의존한다. ORB-SLAM3와 MonoGS 단안 모드에는 독립 밀집 깊이 체크포인트가 없다. '
                           'Replica 지도에서 렌더링하거나 메시에서 구한 깊이 오차는 이 평가와 별도다.')
    document.add_paragraph('Video Depth Anything의 시계열·스트리밍 입력은 별도 조건이다. 공식 모델에서 '
                           '1프레임 정적 입력이 성립하는 변형만 이 표에 포함했다. VGGT는 공식 단일 뷰 모드, '
                           'MASt3R는 공식 데모의 동일 RGB 복제 모드를 사용한다.')
    document.add_paragraph('원격 경로   ~/depth_est_test/results · 프레임별 SQLite · 평가 목록과 감사 JSON · '
                           '체크포인트 출처 및 실행 로그. 보고서의 프레임별 계측 스냅샷은 scores-report.sqlite3에, 집계값은 summary.json에 기록된다.')
    temporary = OUT/'report.tmp'
    target = OUT/('단안 깊이 모델 GPU 평가.docx' if complete else '단안 깊이 모델 GPU 평가 진행 현황.docx')
    document.save(temporary)
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert 'word/document.xml' in archive.namelist()
    temporary.replace(target)
    stats = {'metrics_protocol': METRICS_PROTOCOL, 'models_all_8': all_rows, 'complete': complete,
             'datasets': summaries, 'manifest_counts': {k:len(v) for k,v in manifests.items()}}
    temporary = OUT/'summary.tmp'
    temporary.write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    temporary.replace(OUT/'summary.json')
    print(target, len(all_rows), flush=True)

if __name__ == '__main__':
    build()

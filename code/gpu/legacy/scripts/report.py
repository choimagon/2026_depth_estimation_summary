"""Create Korean results from complete, exact-manifest CUDA runs."""
from collections import Counter, defaultdict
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

from delivery import add_scenes, coverage_counts, current_queue_status, disposition, write_dataset_csv
from metrics import METRICS_PROTOCOL
from oom_policy import OOM_PLACEHOLDER, oom_for, read_ooms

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
         'repair-queued': '복구 후 재검증 대기',
         'incomplete': '프레임 누락으로 미완료', 'available-complete': '준비된 데이터 완료',
         'complete': '완료', 'gpu-oom-load': '6GB VRAM 부족 · 모델 로드',
         'gpu-oom-dataset': '6GB VRAM 부족 · 일부 또는 전체 데이터셋'}
EDGE_DENSITY_DATASETS = {'NYUv2', 'DDAD', 'DIODE'}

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
            source_rows = db.execute(
                "SELECT frames.* FROM frames JOIN runs ON runs.model=frames.model "
                "WHERE json_extract(runs.settings,'$.metrics_protocol')=?", (METRICS_PROTOCOL,))
            for key, dataset, frame, ms, memory, scores in source_rows:
                grouped[key, dataset][frame] = (json.loads(scores), ms, memory)
        except sqlite3.OperationalError as exc:
            if 'no such table' not in str(exc):
                raise
            return {}, {}
    return runs, grouped

def probe_failures(exclude_runs):
    database = OUT/'probes.sqlite3'
    failures = defaultdict(set)
    if database.exists():
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True, timeout=30) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {'frames', 'runs'} <= tables:
                return failures
            records = db.execute("""SELECT DISTINCT frames.model, json_extract(scores, '$.error')
                                    FROM frames JOIN runs ON runs.model = frames.model
                                    WHERE json_type(scores, '$.error') IS NOT NULL
                                      AND json_extract(settings, '$.metrics_protocol') = ?""",
                                 (METRICS_PROTOCOL,))
            for run, message in records:
                if run not in exclude_runs:
                    model = run.rsplit('@', 1)[0]
                    if message == 'ValueError: empty GT or non-finite prediction on GT support':
                        message = '유효 GT 부재 또는 유효 GT 영역의 비유한 예측'
                    failures[model].add(message.replace(';', ' ').replace('；', ' ')[:220])
    return failures

def summarize(records, kind):
    scores = [row[0] for row in records]
    absolute = list(map(mean, zip(*(s['absolute'] for s in scores)))) if kind == 'metric' else None
    relative = list(map(mean, zip(*(s['relative'] for s in scores))))
    edge_scores = [s for s in scores if s['edge'] is not None]
    eligible_pairs = sum(s['edge_pairs'] for s in edge_scores)
    n_gt = 0
    f1 = None
    false_edge_density = None
    if edge_scores:
        tp_pred, n_pred, tp_gt, n_gt = map(sum, zip(*(s['edge'] for s in edge_scores)))
        if n_gt:
            precision = tp_pred / n_pred if n_pred else 0
            recall = tp_gt / n_gt
            f1 = 200 * precision * recall / (precision + recall) if precision + recall else 0.
        else:
            false_edge_density = 1000 * n_pred / eligible_pairs
    times_ms = [row[1] for row in records]
    if any(value is None or value <= 0 for value in times_ms):
        raise ValueError('A successful frame is missing its synchronized elapsed time')
    mean_ms = mean(times_ms)
    return dict(mean_ms=mean_ms, fps=1000 / mean_ms, absolute=absolute, relative=relative, edge_f1=f1,
                false_edge_density=false_edge_density, edge_frames=len(edge_scores), gt_edge_pixels=n_gt,
                eligible_edge_pairs=eligible_pairs,
                gt_coverage=sum(s['valid'] for s in scores) / sum(s['pixels'] for s in scores),
                edge_pairs=sum(s['edge_pairs'] for s in scores),
                nonpositive_metric=sum(s.get('nonpositive_metric') or 0 for s in scores),
                nonpositive_aligned=sum(s['nonpositive_aligned'] for s in scores),
                median_ms=median(row[1] for row in records), max_mib=max(row[2] for row in records))

def completed_profiles(manifests, runs, grouped):
    if set(manifests) != set(DATASETS):
        return {}
    expected_ids = {dataset: {row['id'] for row in frames} for dataset, frames in manifests.items()}
    profiles = {}
    for key in runs:
        if all(ids <= {frame for frame, result in grouped.get((key, dataset), {}).items()
                       if 'error' not in result[0]} for dataset, ids in expected_ids.items()):
            profiles[key.rsplit('@', 1)[0]] = key
    return profiles


def dataset_results(dataset, rows, models, runs, grouped, profiles):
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
        n, key, config, ok = max(by_model[name],
                                 key=lambda option: (option[1] == profiles.get(name), option[0]))
        item = dict(complete=bool(ids) and n == len(ids), n=n, settings=config, run=key)
        if item['complete']:
            assert ids == set(ok)
            item.update(summarize(list(ok.values()), spec['kind']))
        else:
            failed = Counter(value[0]['error'] for frame, value in grouped.get((key, dataset), {}).items()
                             if frame in ids and 'error' in value[0])
            if failed:
                item['frame_errors'] = failed.most_common(3)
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
    model = settings['model']
    fixed_unidepth = model.get('adapter') == 'unidepth' and model['args'][0] == 'v1'
    parts = [f'{label} {settings[key]}' for key, label in
             [('DEPTH_INPUT_SIZE','입력'),('DEPTH_SIZE_REFERENCE','변 기준'),('MOGE_RESOLUTION_LEVEL','해상도 단계'),('MOGE_NUM_TOKENS','입력 토큰'),
              ('UNIDEPTH_RESOLUTION_LEVEL','해상도 단계'),('DEPTH_PATCH_BATCH','내부 패치 분할'),
              ('DEPTH_ADABINS_MIN_HEIGHT','최소 높이')]
             if key in settings and (key != 'UNIDEPTH_RESOLUTION_LEVEL' or not fixed_unidepth)]
    if fixed_unidepth:
        parts.append('고정 입력 462×616')
    if settings.get('UNIDEPTH_USE_TORCH_SDPA') == '1':
        parts.append('PyTorch SDPA')
    return ' · '.join(parts) or '공식 입력 크기'

def build(delivery_preview=False):
    models = load(ROOT/'scripts/models.json', {})
    evidence = load(ROOT/'scripts/training_evidence.json', {})
    audit = load(OUT/'data-audit.json', {})
    manifests = load(OUT/'data-manifest.json', {})
    queue = load(ROOT/'scripts/queue.json', {})
    statuses = current_queue_status(load(OUT/'queue-status.json', {}), queue)
    cameras = load(OUT/'dataset-cameras.json', {})
    timing_replays = load(OUT/'timing-replays.json', {})
    handoff = load(OUT/'gpu-visualization-handoff-audit.json', {})
    runs, grouped = reading()
    profiles = completed_profiles(manifests, runs, grouped)
    summaries = {key: dataset_results(key, manifests.get(key, []), models, runs, grouped, profiles)
                 for key in DATASETS}
    oom_records = read_ooms(OUT/'scores-report.sqlite3')
    probe_errors = probe_failures({details['run'] for details in oom_records.values()})
    for dataset, entries in summaries.items():
        for name, item in entries.items():
            oom = oom_for(oom_records, name, dataset)
            if oom is not None and not item['complete']:
                item['oom'] = oom
    names = list(models)
    all_rows = [name for name in names if name in profiles]
    resolved = all(name in all_rows or models[name].get('status') or
                   all(rows[name]['complete'] or 'oom' in rows[name] for rows in summaries.values()) or
                   statuses.get(name, {}).get('state') in ('execution-failed', 'incomplete')
                   for name in names)
    complete = len(manifests) == 8 and resolved and all(
        item['state'] == 'complete' for item in timing_replays.values()
    )
    export_delivery = complete or delivery_preview
    coverage = coverage_counts(summaries, models, statuses, queue, all_rows)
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
                           f'8개 데이터셋 완료 체크포인트 {coverage["complete_checkpoints"]:,}개 · '
                           f'실행 설정 {len(all_rows):,}개 · '
                           + ('검증 결과' if complete else '진행 스냅샷'))
    if export_delivery:
        totals = coverage['totals']
        measured = totals.get('평가 완료', 0)
        combinations = sum(totals.values())
        document.add_paragraph(f'8개 데이터셋 전체 완료 체크포인트 {coverage["complete_checkpoints"]:,}/{coverage["total_checkpoints"]:,}개 · '
                               f'전체 완료 실행 설정 {coverage["complete_runs"]:,}/{coverage["scheduled_runs"]:,}개 · '
                               f'실측 조합 {measured:,}/{combinations:,}개 · 미측정 조합 {combinations-measured:,}개.')
        document.add_paragraph('미측정 조합 · ' + ' · '.join(f'{label} {count:,}개' for label, count in totals.items()
                                                            if label != '평가 완료'))
    document.add_paragraph('MCSLAM 관련 단안 깊이 모델 조사 문서의 SLAM별 깊이 사용 방식, 단독 정확도 비교, '
                           '모델 교체 실험 및 권장 비교 목록을 바탕으로 단일 RGB 입력을 처리하는 공개 모델을 평가했다. '
                           '추론 입력은 모델별 RGB 및 해당 카메라 조건으로 제한했다.')
    document.add_heading('평가 조건', level=1)
    document.add_paragraph('원격 장비의 NVIDIA GeForce GTX 1660 SUPER 6 GiB에서 모델을 한 개씩 실행했다. '
                           '체크포인트와 입력 크기, 정밀도, 내부표정 사용을 실행별로 기록했다. '
                           'FP16 설정의 행에는 모델 또는 자동 혼합 정밀도 사용을 표시했다. TUM은 매 프레임을 개별 추론했다.')
    document.add_paragraph('Metric3D는 모델 입력으로 환산한 fx를 1000px로 나눠 정규 카메라 깊이를 '
                           '미터로 변환했다. DA3Metric은 같은 입력 좌표계의 fx와 fy 평균을 300px로 '
                           '나눠 적용했다. 이 두 변환의 입력은 카메라 내부표정이다.')
    document.add_paragraph('GT는 유효하고 양수인 카메라 Z 깊이만 사용했다. MoGe 배포 PNG의 로그 저장값을 미터로 복원했다. '
                           'TUM 깊이 PNG는 5000으로 나눴다. TUM은 절대 타임스탬프 차가 20ms 미만인 후보를 '
                           '시간차 순서로 일대일 매칭했다. 모델별 예측을 원래 GT 픽셀 좌표에 맞춰 평가했다. '
                           '모든 모델의 유효 평가 픽셀은 같은 GT 마스크로 정했다. MoGe는 전체 예측 맵을 사용했다.')
    document.add_paragraph('속도는 batch=1 기준이다. RGB·GT를 읽은 후 GPU를 동기화하고 타이머를 시작했다. '
                           '모델 입력 전처리, 장치 전송, 추론, 모델 출력 후처리와 CPU로의 결과 전송을 거친 뒤 '
                           'GPU를 다시 동기화하고 타이머를 종료했다. 평가용 크기 조정, GT 점수 계산과 DB 저장은 계측 구간 밖에서 수행했다. '
                           '별도 워밍업은 두지 않았다. GPU 시험 프레임은 집계에서 제외했고, 본평가의 첫 성공 프레임을 포함했다. '
                           '본평가를 재시작하면 새 프로세스의 첫 성공 프레임도 포함한다. '
                           'TensorFlow 모델의 첫 프레임은 CUDA 연산 위치 확인에 쓰인 추적 비용을 포함한다. '
                           '시간은 정확도와 동일한 성공 프레임의 산술평균이며 FPS는 1000을 평균 ms로 나눈 값이다.')
    document.add_paragraph('batch=1 예정 설정에서 CUDA 메모리 부족이 확인되면 해당 조합의 정확도·경계·속도 칸을 -로 표시한다. '
                           '모델 로드 중 부족은 해당 모델 전체에 적용한다. 추론 중 부족은 해당 데이터셋에 적용한다. '
                           '이미 완료되어 검증된 데이터셋의 실측값을 유지한다.')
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
                           '가로·세로 쌍이 합계 1,000개 이상인 프레임에서 반경 3px의 7×7 타원 근방을 사용해 정밀도와 재현율을 구했다. '
                           '모든 해당 프레임에서 경계 픽셀 수를 합산한 뒤 F1을 계산했다. 경계 후보를 측정된 유효 GT 픽셀 쌍으로 제한했다.')
    document.add_paragraph('NYUv2, DDAD, DIODE는 배포된 유효 GT에서 이 기준의 경계 픽셀이 0개여서 F1이 정의되지 않는다. '
                           '세 표에는 유효 인접쌍 1,000개당 경계로 예측된 픽셀 수를 표시한다. '
                           '이 값은 GT가 있는 영역의 경계 오검출 밀도다.')
    document.add_paragraph('모델과 데이터셋 조합의 프레임 ID가 해당 평가 목록과 모두 일치할 때 수치가 표시된다. '
                           '절대 깊이 단위가 없는 모델의 절대 지표는 —로 표시한다. '
                           '회색 표시는 같은 원천 데이터셋을 학습에 사용했다는 공개 근거를 뜻한다. '
                           '개별 테스트 프레임의 학습 포함 여부는 별도 확인 대상이다.')
    document.add_paragraph('초기 검증에서 상대 깊이의 역변환 상한을 수정했다. 표는 수정한 평가 규칙으로 GPU에서 '
                           '다시 평가한 실측값을 표시한다. 초기 평가는 원격 원본 데이터베이스에 남겨 두었다.')
    source_link(document.add_paragraph(), '배포본 및 깊이 형식 근거',
                'https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation/tree/574610d77c0cc14d911a1ff46ec529ba934c8960')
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
        if dataset == 'TUM-fr3-walking_xyz':
            document.add_paragraph('TUM 원본과 미러의 길이와 지정 구간 바이트를 대조했다. '
                                   '미러 전체 SHA-256과 gzip 무결성 검사를 기록했다.')
        if dataset == 'DIODE':
            document.add_paragraph('MoGe 배포 페이지의 실외 안내 수량은 458장이다. '
                                   '이 평가의 446장은 패키지와 원본 devkit 장면·스캔 목록을 대조한 결과다. '
                                   '패키지 771장 중 원본과 개별 프레임 ID까지 완전히 일치한 것은 612장이다.')
            source_link(document.add_paragraph(), '배포본의 DIODE 화각 보정 근거',
                        'https://github.com/diode-dataset/diode-devkit/issues/20')
        source_link(document.add_paragraph(), '출처', source)
        show_edge_density = dataset in EDGE_DENSITY_DATASETS
        if show_edge_density:
            document.add_paragraph('↓ 낮을수록 좋음 (오차·평균 처리 시간·경계 오검출)    ↑ 높을수록 좋음 (δ₁·FPS)')
            edge_column = '경계 오검출 (픽셀/천 쌍) ↓'
        else:
            document.add_paragraph('↓ 낮을수록 좋음 (오차·평균 처리 시간)    ↑ 높을수록 좋음 (δ₁·경계 F1·FPS)')
            edge_column = '경계 F1 (%) ↑'
        widths = [4.05, 3.35, 1.65, 1.45, 1.45, 1.4, 1.65, 1.45, 1.45, 1.4, 1.75, 2.2, 1.75, 1.75]
        t = document.add_table(rows=0, cols=len(widths))
        caption = OxmlElement('w:tblCaption')
        caption.set(qn('w:val'), dataset)
        t._tbl.tblPr.append(caption)
        columns(t, widths)
        headers = ['모델', '입력·상태', '절대 AbsRel (%) ↓', '절대 RMSE (m) ↓',
                   '절대 MAE (m) ↓','절대 δ₁ (%) ↑', '정렬 AbsRel (%) ↓',
                   '정렬 RMSE (m) ↓', '정렬 MAE (m) ↓','정렬 δ₁ (%) ↑',
                   edge_column, '평균 한 장 처리 시간 (ms/장) ↓', 'FPS (장/초) ↑', '평가 장수']
        table_row(t, widths, headers, header=True)
        sources = defaultdict(list)
        edge_notes = []
        csv_rows = []
        for name, spec in models.items():
            speed = [None, None]
            result = summaries[dataset][name]
            use, evidence_text, evidence_url = training_info(name, dataset, evidence)
            complete_here = result['complete']
            if complete_here:
                settings = result['settings']
                mode = ('FP16' if settings.get('DEPTH_FP16')=='1' else 'FP32')
                status = f'{spec["camera"]}\n{profile(settings)} · {mode}'
                if show_edge_density and result['gt_edge_pixels']:
                    raise ValueError(f'{dataset} has GT edges in the evaluated support')
                edge_value = result['false_edge_density'] if show_edge_density else result['edge_f1']
                metrics = [*(result['absolute'] or [None]*4), *result['relative'], edge_value]
                edge_notes.append(result)
                speed = [result['mean_ms'], result['fps']]
            elif 'oom' in result:
                status = '6GB VRAM 부족 · 모델 로드' if result['oom']['scope'] == 'load' else '6GB VRAM 부족 · 데이터셋'
                metrics = [None]*9
            else:
                state = statuses.get(name, {}).get('state')
                status = spec.get('status') or STATE.get(state, '대기')
                metrics = [None]*9
            cells = [OOM_PLACEHOLDER]*11 if 'oom' in result else [f(value) for value in [*metrics, *speed]]
            values = [name, status, *cells, f'{result["n"]:,}/{eligible:,}']
            table_row(t, widths, values, gray=use=='사용 확인')
            if export_delivery:
                queue_status = statuses.get(name, {})
                fallback = result.get('oom', {})
                proof = queue_status.get('log', '') or spec.get('reason', '')
                if fallback:
                    proof = f'{fallback["stage"]} · {fallback["run"]} · {fallback["message"]}'
                csv_rows.append([*values, disposition(result, spec, queue_status), result['n'], eligible,
                                 eligible-result['n'], result.get('run', ''), use, evidence_text, evidence_url,
                                 spec['source'], source, proof])
            if evidence_url:
                sources[(use, evidence_text, evidence_url)].append(name)
        if export_delivery:
            write_dataset_csv(OUT/'final-tables', dataset, headers, csv_rows)
        if edge_notes:
            edge_frames = min(row['edge_frames'] for row in edge_notes)
            gt_coverage = min(row['gt_coverage'] for row in edge_notes)
            gt_edges = min(row['gt_edge_pixels'] for row in edge_notes)
            edge_pairs = min(row['eligible_edge_pairs'] for row in edge_notes)
            document.add_paragraph(f'유효 GT 픽셀 비율 {gt_coverage:.1%} · 경계 계산 대상 {edge_frames:,}/{eligible:,}장 · '
                                   f'대상 유효 인접쌍 {edge_pairs:,}개 · GT 경계 픽셀 합계 {gt_edges:,}개.')
        legend = document.add_paragraph('회색 행은 학습 사용 확인. 공개 학습·평가 목록 근거는 아래에 표시. 그 외 학습 사용은 미확인.')
        document.add_paragraph('-는 6GB VRAM 부족(CUDA OOM)이다. —는 미측정 또는 해당 없음이다.')
        shade = OxmlElement('w:shd')
        shade.set(qn('w:fill'), 'E2E4E7')
        legend._p.get_or_add_pPr().append(shade)
        for (use, desc, url), model_names in sorted(sources.items()):
            models_with_evidence = ', '.join(model_names)
            source_link(document.add_paragraph(), f'{use} · {models_with_evidence} · {desc}', url)
    document.add_page_break()
    document.add_heading('체크포인트 및 실행 기록', level=1)
    if (OUT/'checkpoint-aliases.json').is_file():
        document.add_paragraph('DPT와 MiDaS의 배포명 중 파일 크기와 저자 공개 SHA-256 접두사가 같은 가중치는 '
                               '해당 모델에 한 번 집계했다. 원격 checkpoint-aliases.json에 대조 결과를 기록했다.')
    document.add_paragraph('ZoeDepth, Depth Anything V1 미터 모델, AdaBins는 원본과 좌우 반전 입력을 사용했다. '
                           '두 번의 추론과 출력 결합이 한 장 처리 시간에 포함된다. '
                           '일부 DA3 배포본은 보조 광선 가중치가 빠져 있다. 해당 실행에서는 기본 깊이 헤드를 사용했다.')
    if resumed := handoff.get('verified_after_resume'):
        model_name = handoff['model_run'].rsplit('@', 1)[0]
        document.add_paragraph(f'{model_name}는 시각화 작업에 GPU를 넘긴 뒤 같은 설정으로 재개했다. '
                               f'이전에 저장된 {resumed["preserved_frames"]:,}개 프레임의 시간과 점수 기록을 해시로 대조했다. '
                               '감사 기록은 원격 gpu-visualization-handoff-audit.json에 있다.')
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
        affected = {dataset: rows[name]['oom'] for dataset, rows in summaries.items() if 'oom' in rows[name]}
        if affected:
            if any(info['scope'] == 'load' for info in affected.values()):
                details.append('CUDA OOM 모델 로드')
            else:
                details.append('CUDA OOM 데이터셋 ' + ', '.join(affected))
        if status.get('state') in {'execution-failed','incomplete','repair-queued'}:
            messages = Counter()
            for rows in summaries.values():
                messages.update(dict(rows[name].get('frame_errors', [])))
            if not messages and status.get('tail'):
                messages.update(line for line in status['tail'].splitlines()
                                if 'Error:' in line or 'Exception:' in line)
            for message, _ in messages.most_common(2):
                details.append(message.replace(';', ' ').replace('；', ' ')[:250])
        if problems := probe_errors.get(name):
            details.extend('예비 실행 오류 · ' + message for message in sorted(problems)[:2])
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
    if export_delivery:
        add_scenes(document, OUT, DATASETS, manifests, summaries, source_link)
    temporary = OUT/'report.tmp'
    target = OUT/('단안 깊이 모델 GPU 평가.docx' if complete else '단안 깊이 모델 GPU 평가 진행 현황.docx')
    document.save(temporary)
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert 'word/document.xml' in archive.namelist()
    temporary.replace(target)
    stats = {'metrics_protocol': METRICS_PROTOCOL, 'models_all_8': all_rows, 'complete': complete,
             'coverage': coverage, 'delivery_preview': delivery_preview,
             'datasets': summaries, 'manifest_counts': {k:len(v) for k,v in manifests.items()}}
    temporary = OUT/'summary.tmp'
    temporary.write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    temporary.replace(OUT/'summary.json')
    print(target, len(all_rows), flush=True)

if __name__ == '__main__':
    build()

"""Export full dataset tables and reuse verified benchmark scene images."""
from collections import Counter
import csv
import json
from pathlib import Path

from docx.shared import Cm, Pt

SCENES = 'word-scenes.s0nOZS'
PICTURES = (
    ('RGB', 'rgb.jpg'), ('정답 깊이', 'gt.png'),
    ('Depth Anything V2 Small', 'DA-V2-Small.png'), ('DA3Metric Large', 'DA3METRIC-LARGE.png'),
    ('Metric3D V2 Small', 'Metric3D-V2-Small.png'), ('UniDepth V2 Small', 'unidepth-v2-vits14.png'),
    ('MoGe-2 Small', 'moge-2-vits-normal.png'), ('Omnidata v2', 'Omnidata-v2.png'),
)
CSV_EXTRA = ('조합 분류', '성공 프레임', '평가 대상 프레임', '미완료 프레임', '실행 ID',
             '학습 사용', '학습 근거', '학습 근거 URL', '체크포인트 URL', '데이터셋 URL', '실행 근거')


def current_queue_status(statuses, queue):
    statuses = statuses.copy()
    for name, entry in queue.items():
        previous = statuses.get(name, {})
        if previous.get('state') in {'execution-failed', 'incomplete'} and previous.get('revision') != entry.get('revision', 0):
            statuses[name] = {**previous, 'state': 'repair-queued'}
    return statuses


def disposition(item, spec, status):
    if item['complete']:
        return '평가 완료'
    if oom := item.get('oom'):
        return '6GB VRAM 부족(모델 로드)' if oom['scope'] == 'load' else '6GB VRAM 부족(데이터셋)'
    if publication := spec.get('status'):
        return '공식 가중치 접근 제한' if '접근 제한' in publication else '공식 가중치 미공개·미확인'
    if status.get('state') in {'execution-failed', 'incomplete'}:
        return '기타 재현 실패'
    return '대기·진행 중'


def coverage_counts(datasets, models, statuses, queue, complete_models):
    totals = Counter(disposition(item, models[name], statuses.get(name, {}))
                     for rows in datasets.values() for name, item in rows.items())
    scheduled = Counter(disposition(rows[name], models[name], statuses.get(name, {}))
                         for rows in datasets.values() for name in queue)
    checkpoints = {tuple(queue[name]['requires']) for name in complete_models}
    return dict(complete_runs=len(complete_models), complete_checkpoints=len(checkpoints),
                total_checkpoints=len({tuple(item['requires']) for item in queue.values()}),
                scheduled_runs=len(queue), totals=dict(totals), scheduled=dict(scheduled))


def write_dataset_csv(directory, dataset, headers, rows):
    directory.mkdir(exist_ok=True)
    target = directory / f'{dataset}.csv'
    temporary = target.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow([*headers, *CSV_EXTRA])
        writer.writerows(rows)
    temporary.replace(target)


def scene_inputs(directory, dataset, frames, complete_runs):
    root = directory/SCENES
    samples = json.loads((root/'samples.json').read_text())
    values = json.loads((root/'quantitative.json').read_text())
    sample = next(item for item in samples[dataset] if item['case'] == 'mid')
    frame = next(frame for frame in frames if frame['id'] == sample['row']['id'])
    assert sample['row']['rgb'] == frame['rgb'] and sample['row']['gt'] == frame['gt']
    for _, name in PICTURES[2:]:
        model = Path(name).stem
        assert values[dataset][model]['run'] == complete_runs[model]['run']
    pictures = [(label, root/'images'/dataset/'mid'/name) for label, name in PICTURES]
    assert all(path.is_file() for _, path in pictures)
    return sample, pictures


def add_scenes(document, directory, datasets, manifests, results, source_link):
    for dataset, (_, _, _, source) in datasets.items():
        sample, pictures = scene_inputs(directory, dataset, manifests[dataset], results[dataset])
        document.add_page_break()
        document.add_heading(f'{dataset} · 대표 장면', level=1)
        low, high = sample['bounds']
        document.add_paragraph(f'프레임 {sample["row"]["id"]} · 기존 비교의 평균 정렬 AbsRel 50분위 · '
                               f'깊이 색상 범위 {low:.2f}–{high:.2f}m. 회색은 유효 깊이가 없는 픽셀이다.')
        document.add_paragraph('같은 프레임의 원본 RGB, 정답 깊이와 기존 GPU 예측을 사용했다. '
                               '예측은 정답과 역깊이 정렬 후 같은 범위로 표시했다.')
        source_link(document.add_paragraph(), '원천 데이터셋', source)
        for start in (0, 4):
            labels = document.add_paragraph()
            labels.paragraph_format.space_after = Cm(.08)
            for offset in (6.5, 13.0, 19.5):
                labels.paragraph_format.tab_stops.add_tab_stop(Cm(offset))
            for index, (label, _) in enumerate(pictures[start:start+4], 1):
                if index > 1:
                    labels.add_run('\t')
                labels.add_run(f'{start+index}. {label}').font.size = Pt(8)
            row = document.add_paragraph()
            row.paragraph_format.space_after = Cm(.16)
            for _, path in pictures[start:start+4]:
                row.add_run().add_picture(str(path), width=Cm(6.35))
                row.add_run(' ')

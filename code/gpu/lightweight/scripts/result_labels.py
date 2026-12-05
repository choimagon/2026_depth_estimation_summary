"""Use the documented run settings as human-readable row labels."""
from collections import Counter
import json


def designation(row, names):
    name = row['모델']
    repeated = names[name] > 1
    config = json.loads(row['측정 설정 JSON'])
    scope = row['기록 범위']
    state = row['실행 상태 원문']
    probe = scope == 'probe'
    earlier = '구규약' in row['규약']
    execution = {
        '예비·채점': '예비',
        '예비·실패': '예비 실패',
        '예비·미측정': '예비 미측정',
        'OOM·추론': '추론 메모리 부족',
        'OOM·로드': '로드 메모리 부족',
        'CPU 진단': 'CPU 진단',
        '미측정': '미실측',
        '공식 가중치 미확보': '가중치 미확보',
    }.get(state, '예비' if probe else '')
    failed = int(row['유효/실패/미측정'].split('/')[1].replace(',',''))
    if failed and execution:
        execution += f' {failed}장' if execution=='예비 실패' else f', 실패 {failed}장'

    details = []
    shape = config.get('DEPTH_INPUT_SIZE')
    if name == 'AdaBins-nyu' and config.get('DEPTH_ADABINS_MIN_HEIGHT'):
        details.append('최소 높이 '+config['DEPTH_ADABINS_MIN_HEIGHT'])
    if name == 'DA-V2-Small':
        shape = shape or '518'
        axis = '긴 변' if config.get('DEPTH_SIZE_REFERENCE')=='longest' else '짧은 변'
        details.append(f'{axis} {shape}')
    if name.startswith('Metric3D-') and repeated and shape:
        details.append(shape.replace('x','×'))
    if name == 'moge-2-vits-normal':
        details.append('해상도 단계 '+config['MOGE_RESOLUTION_LEVEL'])
    if name == 'unidepth-v1-vitl14' and config.get('UNIDEPTH_RESOLUTION_LEVEL'):
        details.append('해상도 단계 '+config['UNIDEPTH_RESOLUTION_LEVEL'])
    if config.get('DEPTH_PATCH_BATCH'):
        details.append('패치 배치 '+config['DEPTH_PATCH_BATCH'])
    if probe and config.get('DEPTH_FP16')=='1' and name not in ('DA-V2-Small','Metric3D-V2-Small'):
        details.append('FP16')
    if earlier:
        details.append('이전 규약')
    if name == 'DA-V2-Small-hypersim' and not earlier:
        details.append('현행 규약')
    if execution:
        details.append(execution)
    if repeated and not details:
        details.append('본평가')
    return ', '.join(details)


def name_counts(rows):
    return Counter(row['모델'] for row in rows)


def number_cells(row, columns):
    values = [row['유효/실패/미측정']]
    for key in columns:
        value = row[key].rstrip('†‡')
        values.append('–' if value=='-' else value)
    return values

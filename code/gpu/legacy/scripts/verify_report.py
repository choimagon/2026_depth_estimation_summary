"""Verify frame coverage and the rendered timing cells in the Korean report."""
import argparse
from collections import Counter
import csv
import fcntl
from fnmatch import fnmatchcase
from hashlib import file_digest, sha256
import json
from math import fsum, isclose
from pathlib import Path
import sqlite3
from zipfile import ZipFile
from xml.etree import ElementTree

from delivery import CSV_EXTRA, PICTURES, SCENES, current_queue_status, disposition
from metrics import METRICS_PROTOCOL
from oom_policy import OOM_PLACEHOLDER, oom_for, read_ooms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
MEAN_COL = '평균 한 장 처리 시간 (ms/장) ↓'
FPS_COL = 'FPS (장/초) ↑'
F1_COL = '경계 F1 (%) ↑'
FALSE_EDGE_COL = '경계 오검출 (픽셀/천 쌍) ↓'

def read(path):
    return json.loads(path.read_text())

def table_cells(row):
    return [''.join(node.text or '' for node in cell.findall('.//w:t', NS))
            for cell in row.findall('./w:tc', NS)]

def displayed(value):
    return '—' if value is None else f'{value:.3f}'


def file_sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify_delivery(archive, summary, tables, data, entries, evidence, statuses, queue):
    exported = OUT/'final-tables'
    assert {path.stem for path in exported.glob('*.csv')} == set(data)
    totals, scheduled = Counter(), Counter()
    verified_scenes = read(OUT/SCENES/'samples.json')
    files = {}
    media = {sha256(archive.read(name)).hexdigest() for name in archive.namelist()
             if name.startswith('word/media/')}
    document = ElementTree.fromstring(archive.read('word/document.xml'))
    paragraphs = {''.join(node.text or '' for node in paragraph.findall('.//w:t', NS))
                  for paragraph in document.findall('./w:body/w:p', NS)}
    assert sum('· 대표 장면' in paragraph for paragraph in paragraphs) == 8
    expected_media = set()
    for (dataset, rows), table in zip(summary['datasets'].items(), tables):
        expected = len(data[dataset])
        sample, = (item for item in verified_scenes[dataset] if item['case']=='mid')
        assert sample['row'] in data[dataset], (dataset, sample['row'])
        assert any(paragraph.startswith(f'프레임 {sample["row"]["id"]} · ') for paragraph in paragraphs)
        for _, filename in PICTURES:
            expected_media.add(file_sha(OUT/SCENES/'images'/dataset/'mid'/filename))
        path = exported/f'{dataset}.csv'
        assert path.read_bytes().startswith(b'\xef\xbb\xbf')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            csv_header, *csv_rows = list(csv.reader(stream))
        header, *table_rows = map(table_cells, table.findall('./w:tr', NS))
        assert csv_header == [*header, *CSV_EXTRA]
        assert len(csv_rows) == len(table_rows) == len(entries)
        for record, word in zip(csv_rows, table_rows):
            assert len(record) == len(csv_header)
            assert [value.replace('\n', '') for value in record[:len(header)]] == word
            name = record[0]
            item = rows[name]
            outcome = disposition(item, entries[name], statuses.get(name, {}))
            training = next((values[dataset] for pattern, values in evidence.items()
                             if dataset in values and fnmatchcase(name, pattern)), ['미확인', '', ''])
            assert record[len(header):len(header)+8] == [outcome, str(item['n']), str(expected),
                                                        str(expected-item['n']), item.get('run', ''), *training]
            assert record[-3] == entries[name]['source'] and record[-2].startswith('https://')
            totals[outcome] += 1
            if name in queue:
                scheduled[outcome] += 1
        files[path.name] = {'path': str(path.relative_to(OUT)), 'sha256': file_sha(path)}
    assert media == expected_media
    assert len(document.findall('.//w:drawing', NS)) == 8*len(PICTURES)
    coverage = summary['coverage']
    full = {name for name in entries if all(rows[name]['complete'] for rows in summary['datasets'].values())}
    assert full == set(summary['models_all_8'])
    assert coverage['complete_runs'] == len(full) and coverage['scheduled_runs'] == len(queue)
    assert coverage['complete_checkpoints'] == len({tuple(queue[name]['requires']) for name in full})
    assert coverage['total_checkpoints'] == len({tuple(item['requires']) for item in queue.values()})
    assert coverage['totals'] == dict(totals) and coverage['scheduled'] == dict(scheduled)
    assert sum(totals.values()) == 8*len(entries)
    assert sum(scheduled.values()) == 8*len(queue)
    counter_paragraph, = (paragraph for paragraph in paragraphs if paragraph.startswith('8개 데이터셋 전체 완료 체크포인트 '))
    assert f'{coverage["complete_checkpoints"]:,}/{coverage["total_checkpoints"]:,}개' in counter_paragraph
    assert f'전체 완료 실행 설정 {len(full):,}/{len(queue):,}개' in counter_paragraph
    assert f'실측 조합 {totals["평가 완료"]:,}/{sum(totals.values()):,}개' in counter_paragraph
    assert f'미측정 조합 {sum(totals.values())-totals["평가 완료"]:,}개' in counter_paragraph
    absent_paragraph, = (paragraph for paragraph in paragraphs if paragraph.startswith('미측정 조합 · '))
    assert all(f'{label} {count:,}개' in absent_paragraph for label, count in totals.items() if label != '평가 완료')
    if summary['complete']:
        assert totals['대기·진행 중'] == 0
    return files

def score_columns(records, use_false_edge_density):
    def average(field):
        return [fsum(values) / len(records) for values in zip(*(score[field] for score in records))]
    absolute = average('absolute') if records[0]['absolute'] is not None else [None] * 4
    relative = average('relative')
    edges = [score for score in records if score['edge'] is not None]
    boundary = None
    if edges:
        predicted_match, predicted, gt_match, gt = map(sum, zip(*(score['edge'] for score in edges)))
        if use_false_edge_density:
            assert gt == 0
            boundary = predicted / sum(score['edge_pairs'] for score in edges) * 1000
        elif gt:
            precision = predicted_match / predicted if predicted else 0
            recall = gt_match / gt
            boundary = 200 * precision * recall / (precision + recall) if precision + recall else 0.
    return [*absolute, *relative, boundary]


def verify(progress):
    summary = read(OUT/'summary.json')
    assert summary.get('metrics_protocol') == METRICS_PROTOCOL
    if not summary['complete'] and not progress:
        return
    file = OUT / ('단안 깊이 모델 GPU 평가.docx' if summary['complete']
                  else '단안 깊이 모델 GPU 평가 진행 현황.docx')
    data = read(OUT/'data-manifest.json')
    entries = read(ROOT/'scripts/models.json')
    queue = read(ROOT/'scripts/queue.json')
    evidence = read(ROOT/'scripts/training_evidence.json')
    raw_status = read(OUT/'queue-status.json') if (OUT/'queue-status.json').exists() else {}
    status = current_queue_status(raw_status, queue)
    expected = {name: len(frames) for name, frames in data.items()}
    for name in summary['models_all_8']:
        verified_runs = {rows[name]['run'] for rows in summary['datasets'].values() if rows[name]['complete']}
        assert len(verified_runs) == 1
        assert all(rows[name]['complete'] for rows in summary['datasets'].values())
    if summary['complete']:
        verified = read(ROOT/'data/provenance/verified_counts.json')
        audit = read(OUT/'data-audit.json')
        provenance = {name: item['selected'] for name, item in verified.items()}
        provenance['TUM-fr3-walking_xyz'] = audit['TUM-fr3-walking_xyz']['eligible']
        if len(provenance) != 8 or expected != provenance:
            raise ValueError('Manifest and provenance coverage differ')
    with ZipFile(file) as archive:
        assert archive.testzip() is None
        document = ElementTree.fromstring(archive.read('word/document.xml'))
        tables = document.findall('.//w:tbl', NS)
        assert len(tables) == 8
        words = ''.join(node.text or '' for node in document.findall('.//w:t', NS))
        assert ';' not in words and '；' not in words
        assert 'batch=1' in words and '별도 워밍업은 두지 않았다' in words
        assert '본평가의 첫 성공 프레임을 포함' in words
        assert words.count('↓ 낮을수록 좋음 (오차·평균 처리 시간') == len(tables)
        assert words.count('↑ 높을수록 좋음 (δ₁·경계 F1·FPS)') == 5
        assert words.count('·경계 오검출)    ↑ 높을수록 좋음 (δ₁·FPS)') == 3
        legends = [paragraph for paragraph in document.findall('.//w:p', NS)
                   if '회색 행은 학습 사용 확인' in ''.join(node.text or '' for node in paragraph.findall('.//w:t', NS))]
        assert len(legends) == len(tables)
        assert words.count('-는 6GB VRAM 부족(CUDA OOM)') == len(tables)
        for legend in legends:
            shade = legend.find('./w:pPr/w:shd', NS)
            assert shade is not None and shade.attrib[f'{{{NS["w"]}}}fill'] == 'E2E4E7'
        for table in tables:
            columns = table_cells(table.findall('./w:tr', NS)[0])
            assert MEAN_COL in columns and FPS_COL in columns
        files = verify_delivery(archive, summary, tables, data, entries, evidence, status, queue) if (
            summary['complete'] or summary.get('delivery_preview')) else {}
    count = 0
    dbfile = OUT/'scores-report.sqlite3'
    if dbfile.exists():
        oom_records = read_ooms(dbfile)
        with sqlite3.connect(f'file:{dbfile}?mode=ro', uri=True, timeout=30) as db:
            assert db.execute('PRAGMA quick_check').fetchall() == [('ok',)]
            for (dataset, scores), table in zip(summary['datasets'].items(), tables):
                word_rows = table.findall('./w:tr', NS)
                caption = table.find('./w:tblPr/w:tblCaption', NS)
                assert caption is not None and caption.attrib[f'{{{NS["w"]}}}val'] == dataset
                header, *rows = map(table_cells, word_rows)
                use_false_edge_density = dataset in ('NYUv2', 'DDAD', 'DIODE')
                assert header[10] == (FALSE_EDGE_COL if use_false_edge_density else F1_COL), dataset
                by_name = {texts[0]: (texts, element) for texts, element in zip(rows, word_rows[1:])}
                assert set(by_name) == set(entries)
                for name, item in scores.items():
                    row, element = by_name[name]
                    shades = element.findall('./w:tc/w:tcPr/w:shd', NS)
                    fill = {tag.attrib.get(f'{{{NS["w"]}}}fill') for tag in shades}
                    trained = any(dataset in values and values[dataset][0] == '사용 확인' and fnmatchcase(name, pattern)
                                  for pattern, values in evidence.items())
                    assert ('E2E4E7' in fill) == trained, (name, dataset)
                    if not item['complete']:
                        database_oom = oom_for(oom_records, name, dataset)
                        assert item.get('oom') == database_oom, (name, dataset)
                        if database_oom:
                            assert row[2:13] == [OOM_PLACEHOLDER]*11, (name, dataset)
                            assert '6GB VRAM 부족' in row[1], (name, dataset)
                            scope = '모델 로드' if database_oom['scope'] == 'load' else '데이터셋'
                            assert scope in row[1], (name, dataset, scope)
                            if summary['complete']:
                                logs = list((ROOT/'logs/runs').glob(f'{name}.*.log'))
                                assert any(database_oom['run'] in content and 'CUDA OOM' in content
                                           and (scope == '모델 로드' or f'{dataset}: CUDA OOM' in content)
                                           for path in logs if (content := path.read_text(errors='replace'))), (name, dataset)
                        else:
                            if summary['complete']:
                                resolved = entries[name].get('status') or status.get(name,{}).get('state')
                                if not resolved or resolved in {'running', 'probing', 'repair-queued', 'waiting-for-files'}:
                                    raise ValueError(f'Unresolved result {name} on {dataset}')
                                if resolved in {'execution-failed', 'incomplete'}:
                                    log = ROOT/status[name]['log']
                                    assert log.is_file() and log.stat().st_size, (name, resolved)
                                    assert status[name].get('tail') or item.get('frame_errors'), (name, resolved)
                            assert row[2:13] == ['—']*11, (name, dataset)
                        seen = db.execute("""SELECT frames.model, frame FROM frames JOIN runs ON runs.model=frames.model
                                             WHERE frames.model GLOB ? AND dataset=?
                                             AND json_extract(settings,'$.metrics_protocol')=?
                                             AND json_type(scores,'$.error') IS NULL""",
                                          (name+'@*', dataset, METRICS_PROTOCOL))
                        valid_ids = {frame['id'] for frame in data[dataset]}
                        counts = Counter(run for run, frame in seen if frame in valid_ids)
                        assert item['n'] == max(counts.values(), default=0), (name, dataset, counts)
                        continue
                    assert 'oom' not in item and OOM_PLACEHOLDER not in row[2:13]
                    stored = db.execute("SELECT settings FROM runs WHERE model=?", (item['run'],)).fetchone()
                    assert json.loads(stored[0])['metrics_protocol'] == summary['metrics_protocol']
                    expected_ids = {frame['id'] for frame in data[dataset]}
                    source_rows = db.execute("""SELECT frame, ms, scores FROM frames
                                                 WHERE model=? AND dataset=?
                                                 AND json_type(scores,'$.error') IS NULL""",
                                              (item['run'], dataset)).fetchall()
                    assert {frame for frame, _, _ in source_rows} == expected_ids, (name, dataset)
                    reconstructed = score_columns([json.loads(value) for _, _, value in source_rows], use_false_edge_density)
                    assert row[2:11] == [displayed(value) for value in reconstructed], (name, dataset, row[2:11])
                    n, average, positive = db.execute("""SELECT COUNT(*), AVG(ms), SUM(ms > 0) FROM frames
                                                          WHERE model=? AND dataset=?
                                                          AND json_type(scores,'$.error') IS NULL""",
                                                       (item['run'],dataset)).fetchone()
                    assert n == positive == len(expected_ids)
                    expected_fps = 1000 / average
                    assert isclose(item['mean_ms'], average, rel_tol=1e-12)
                    assert isclose(item['fps'], expected_fps, rel_tol=1e-12)
                    assert row[header.index(MEAN_COL)] == f'{average:.3f}', (name, dataset, average)
                    assert row[header.index(FPS_COL)] == f'{expected_fps:.3f}', (name, dataset, expected_fps)
                    count += 1
    assert count == summary['coverage']['totals'].get('평가 완료', 0)
    digest = file_sha(file)
    if summary['complete']:
        files[file.name] = {'path': file.name, 'sha256': digest}
        temporary = OUT/'report-verified.tmp'
        temporary.write_text(json.dumps(dict(sha256=digest, datasets=expected, checked_speed_rows=count,
                                            evaluated=summary['models_all_8'], counts=summary['coverage'],
                                            files=files), ensure_ascii=False, indent=2))
        temporary.replace(OUT/'report-verified')
    print(file, count, digest, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--progress', action='store_true')
    options = parser.parse_args()
    if options.progress:
        verify(progress=True)
    else:
        with (OUT/'report.lock').open('a') as lockfile:
            fcntl.flock(lockfile, fcntl.LOCK_EX)
            verify(progress=False)

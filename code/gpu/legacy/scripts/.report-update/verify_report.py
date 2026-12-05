"""Verify frame coverage and the rendered timing cells in the Korean report."""
import argparse
import fcntl
from fnmatch import fnmatchcase
from hashlib import file_digest
import json
from math import fsum, isclose
from pathlib import Path
import sqlite3
from zipfile import ZipFile
from xml.etree import ElementTree

from metrics import METRICS_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
MEAN_COL = '평균 한 장 처리 시간 (ms/장) ↓'
FPS_COL = 'FPS (장/초) ↑'

def read(path):
    return json.loads(path.read_text())

def table_cells(row):
    return [''.join(node.text or '' for node in cell.findall('.//w:t', NS))
            for cell in row.findall('./w:tc', NS)]

def displayed(value):
    return '—' if value is None else f'{value:.3f}'

def score_columns(records):
    def average(field):
        return [fsum(values) / len(records) for values in zip(*(score[field] for score in records))]
    absolute = average('absolute') if records[0]['absolute'] is not None else [None] * 4
    relative = average('relative')
    edge_counts = [score['edge'] for score in records if score['edge'] is not None]
    edge_f1 = None
    if edge_counts:
        predicted_match, predicted, gt_match, gt = map(sum, zip(*edge_counts))
        if gt:
            precision = predicted_match / predicted if predicted else 0
            recall = gt_match / gt
            edge_f1 = 200 * precision * recall / (precision + recall) if precision + recall else 0.
    return [*absolute, *relative, edge_f1]


def verify(progress):
    summary = read(OUT/'summary.json')
    assert summary.get('metrics_protocol') == METRICS_PROTOCOL
    if not summary['complete'] and not progress:
        return
    file = OUT / ('단안 깊이 모델 GPU 평가.docx' if summary['complete']
                  else '단안 깊이 모델 GPU 평가 진행 현황.docx')
    data = read(OUT/'data-manifest.json')
    entries = read(ROOT/'scripts/models.json')
    evidence = read(ROOT/'scripts/training_evidence.json')
    status = read(OUT/'queue-status.json') if (OUT/'queue-status.json').exists() else {}
    expected = {name: len(frames) for name, frames in data.items()}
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
        assert 'batch=1' in words and '본평가의 첫 성공 프레임을 포함' in words
        legends = [paragraph for paragraph in document.findall('.//w:p', NS)
                   if '회색 행은 학습 사용 확인' in ''.join(node.text or '' for node in paragraph.findall('.//w:t', NS))]
        assert len(legends) == len(tables)
        for legend in legends:
            shade = legend.find('./w:pPr/w:shd', NS)
            assert shade is not None and shade.attrib[f'{{{NS["w"]}}}fill'] == 'E2E4E7'
        for table in tables:
            columns = table_cells(table.findall('./w:tr', NS)[0])
            assert MEAN_COL in columns and FPS_COL in columns
    count = 0
    dbfile = OUT/'scores-report.sqlite3'
    if dbfile.exists():
        with sqlite3.connect(f'file:{dbfile}?mode=ro', uri=True, timeout=30) as db:
            assert db.execute('PRAGMA quick_check').fetchall() == [('ok',)]
            for (dataset, scores), table in zip(summary['datasets'].items(), tables):
                word_rows = table.findall('./w:tr', NS)
                caption = table.find('./w:tblPr/w:tblCaption', NS)
                assert caption is not None and caption.attrib[f'{{{NS["w"]}}}val'] == dataset
                header, *rows = map(table_cells, word_rows)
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
                        if summary['complete']:
                            resolved = entries[name].get('status') or status.get(name,{}).get('state')
                            if not resolved or resolved in {'running', 'probing', 'waiting-for-files'}:
                                raise ValueError(f'Unresolved result {name} on {dataset}')
                        assert row[header.index(MEAN_COL)] == row[header.index(FPS_COL)] == '—'
                        continue
                    stored = db.execute("SELECT settings FROM runs WHERE model=?", (item['run'],)).fetchone()
                    assert json.loads(stored[0])['metrics_protocol'] == summary['metrics_protocol']
                    expected_ids = {frame['id'] for frame in data[dataset]}
                    source_rows = db.execute("""SELECT frame, ms, scores FROM frames
                                                 WHERE model=? AND dataset=?
                                                 AND json_type(scores,'$.error') IS NULL""",
                                              (item['run'], dataset)).fetchall()
                    assert {frame for frame, _, _ in source_rows} == expected_ids, (name, dataset)
                    reconstructed = score_columns([json.loads(value) for _, _, value in source_rows])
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
    with file.open('rb') as stream:
        digest = file_digest(stream,'sha256').hexdigest()
    if summary['complete']:
        temporary = OUT/'report-verified.tmp'
        temporary.write_text(json.dumps(dict(sha256=digest, datasets=expected, checked_speed_rows=count,
                                            evaluated=summary['models_all_8']),indent=2))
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

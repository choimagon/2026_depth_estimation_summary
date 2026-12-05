"""Independently verify DOCX layout values and corresponding SQLite/CSV records."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from zipfile import ZipFile

from docx import Document
from docx.oxml.ns import qn
from PIL import Image
from lxml import etree

from report import DATASETS, EDGE_DENSITY, ROOT, SCRIPTS, TERMINAL, TIME_HEADS, TRAINING_FILL

RESULTS = ROOT/'results'

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def check_db(db, row, dataset, ids, line, score_columns):
    run=row['run']
    query=(run,dataset)
    membership={item[0] for item in db.execute(
        'SELECT frame FROM frames WHERE model=? AND dataset=?',query)}
    assert membership<=ids,(run,dataset,membership-ids)
    cur=db.execute("""SELECT COUNT(*), COUNT(ms), MIN(ms), AVG(ms), MAX(vram_mib),
                 SUM(json_extract(scores,'$.valid')), SUM(json_extract(scores,'$.pixels'))
                 FROM frames WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL""",query)
    good,timed,shortest,avg,peak,valid,pixels=cur.fetchone()
    bad=len(membership)-good
    assert (good,bad,len(ids)-len(membership))==(row['success'],row['errors'],row['unmeasured'])
    assert line['성공/실패/미계측']==f'{good:,}/{bad:,}/{len(ids)-len(membership):,}'
    score=row['metrics']
    if row['oom'] or not good:
        assert not score and all(line[column]=='-' for column in score_columns)
        return
    assert good==timed and shortest>0
    assert math.isclose(score['ms'],avg,rel_tol=1e-12)
    assert line[TIME_HEADS[0]]==f'{avg:.3f}'
    assert line[TIME_HEADS[1]]==f'{1000/avg:.3f}'
    assert line['피크 Torch MiB']==f'{peak:.1f}'
    assert line['유효 GT 비율 %']==f'{100*valid/pixels:.3f}'
    shape_rows=db.execute("""SELECT json_extract(scores,'$.input_shape[0]'),
                         json_extract(scores,'$.input_shape[1]'),COUNT(*) FROM frames
                         WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL
                         GROUP BY 1,2""",query)
    shapes={f'{h}×{w}':count for h,w,count in shape_rows}
    assert set(shapes) and all(re.fullmatch(r'\d+×\d+',shape) for shape in shapes)
    assert line['성공 입력 H×W별 장수']==' / '.join(f'{k} {n}장' for k,n in sorted(shapes.items()))
    fields=('AbsRel % ↓','RMSE m ↓','MAE m ↓','δ1 % ↑')
    for col,path in [('절대','absolute'),('정렬','relative')]:
        for index,field in enumerate(fields):
            value=db.execute("""SELECT AVG(json_extract(scores,?)) FROM frames WHERE model=?
                             AND dataset=? AND json_type(scores,'$.error') IS NULL""",
                             (f'$.{path}[{index}]',*query)).fetchone()[0]
            assert line[f'{col} {field}']==('-' if value is None else f'{value:.3f}'), (run,dataset,col,field)
    pairs,tp,pred,matched,gt,edge_n=db.execute("""SELECT SUM(json_extract(scores,'$.edge_pairs')),
            SUM(json_extract(scores,'$.edge[0]')), SUM(json_extract(scores,'$.edge[1]')),
            SUM(json_extract(scores,'$.edge[2]')), SUM(json_extract(scores,'$.edge[3]')), COUNT(*)
            FROM frames WHERE model=? AND dataset=? AND json_type(scores,'$.edge')='array'""",query).fetchone()
    assert line['경계 적용 장수']==str(edge_n)
    assert line['경계 인접 GT 쌍']==str(pairs or 0)
    detail = '과검출 ‰ ↓' if dataset in EDGE_DENSITY else 'F1 % ↑'
    edge = None
    if edge_n:
        if dataset in EDGE_DENSITY:
            assert gt==0
            edge=1000*pred/pairs
        elif gt:
            precision=tp/pred if pred else 0
            recall=matched/gt
            edge=200*precision*recall/(precision+recall) if precision+recall else 0
    assert line[detail]==('-' if edge is None else f'{edge:.3f}'),(run,dataset,edge)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('path',type=Path)
    args=ap.parse_args()
    path=args.path.resolve()
    summary=json.loads((path/'summary.json').read_text())
    db_path=path/'audit.sqlite3'
    assert sha(db_path)==summary['snapshot_sha256']
    manifests=json.loads((RESULTS/'data-manifest.json').read_text())
    manifest_sha=sha(RESULTS/'data-manifest.json')
    assert manifest_sha==summary['data_manifest_sha256']
    status=json.loads((RESULTS/'status.json').read_text())
    specs=json.loads((SCRIPTS/'models.json').read_text())
    training=json.loads((SCRIPTS/'training.json').read_text())
    filename=path/summary['docx']
    with ZipFile(filename) as zipfile:
        assert zipfile.testzip() is None
        for member in zipfile.namelist():
            if member.endswith(('.xml','.rels')):
                etree.fromstring(zipfile.read(member))
    doc=Document(filename)
    assert not any(ch in p.text for ch in (';', '；') for p in doc.paragraphs)
    tables=[table for table in doc.tables if len(table.columns)==15]
    assert len(tables)==8 and len(summary['rows'])==8
    assert len(list((path/'CSV').glob('*.csv')))==8
    counts=Counter()
    checked_runs=set()
    with sqlite3.connect(f'file:{db_path}?mode=ro',uri=True) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
        for dataset,table in zip(DATASETS,tables):
            ids={frame['id'] for frame in manifests[dataset]}
            with (path/'CSV'/f'{dataset}.csv').open(encoding='utf-8-sig',newline='') as source:
                reader=csv.DictReader(source)
                title=[cell.text for cell in table.rows[0].cells]
                assert tuple(title[-2:])==TIME_HEADS and title==reader.fieldnames[:len(title)]
                lines=list(reader)
            assert len(lines)==len(table.rows)-1==len(specs)
            for row,tr,line in zip(summary['rows'][dataset],table.rows[1:],lines):
                assert row['model']==line['모델']
                assert [cell.text for cell in tr.cells]==[line[column] for column in title]
                expected_gray=dataset in training[row['model']]['confirmed']
                for cell in tr.cells:
                    color=cell._tc.get_or_add_tcPr().find(qn('w:shd')).get(qn('w:fill'))
                    assert (color==TRAINING_FILL)==expected_gray
                counts[row['state']]+=1
                if row['run']:
                    raw=db.execute('SELECT settings FROM runs WHERE model=?',(row['run'],)).fetchone()
                    assert raw
                    if row['run'] not in checked_runs:
                        settings=json.loads(raw[0])
                        spec=specs[row['model']]
                        assert settings['model']==spec and settings['manifest_sha256']==manifest_sha
                        expected_revision=(ROOT/'provenance'/f"{spec['repo']}.revision").read_text().strip()
                        assert settings['code_revision']==expected_revision
                        assert settings['checkpoints']==summary['checkpoints'][row['run']]
                        if summary['final']:
                            for checkpoint,checksum in settings['checkpoints'].items():
                                assert sha(ROOT/checkpoint)==checksum,checkpoint
                        checked_runs.add(row['run'])
                    check_db(db,row,dataset,ids,line,title[4:])
                else:
                    assert (row['success'],row['errors'],row['unmeasured'])==(0,0,len(ids))
                    assert all(line[column]=='-' for column in title[4:])
                if row['oom']:
                    oom=db.execute('SELECT message FROM gpu_oom WHERE model=? AND dataset=?',
                                    (row['model'],dataset if row['oom']['scope']=='dataset' else '')).fetchone()
                    assert oom== (row['oom']['message'],)
                if summary['final']:
                    assert row['state'] in TERMINAL
                    assert status[row['model']]['state'] in TERMINAL
                    if row['state'] in {'missing-weights','failed','incompatible','oom'}:
                        assert row['reason'] or row['log']
                    if row['state']=='missing-weights':
                        assert (ROOT/row['log']).is_file()
            found=list((path/'대표 장면'/dataset).glob('*'))
            assert len(found)==summary['pictures'][dataset]
            if summary['final']:
                scene=summary['scenes'][dataset]
                expected_images={'rgb.jpg','gt.png'}
                for row in summary['rows'][dataset]:
                    if row['state']=='completed':
                        assert (row['success'],row['errors'],row['unmeasured'])==(len(ids),0,0)
                    if row['state']=='completed-with-errors':
                        assert 0<row['success']<len(ids) and row['errors']>0 and row['unmeasured']==0
                    if row['metrics'] and db.execute(
                        'SELECT 1 FROM frames WHERE model=? AND dataset=? AND frame=? '
                        "AND json_type(scores,'$.error') IS NULL", (row['run'],dataset,scene)).fetchone():
                        expected_images.add(row['run']+'.png')
                assert {file.name for file in found}==expected_images,(dataset,expected_images)
            for file in found:
                with Image.open(file) as image:
                    image.verify()
            assert not summary['final'] or (len(found)>=3 and summary['scenes'][dataset] in ids)
    assert dict(counts)==summary['tally']
    assert len(doc.inline_shapes)==sum(summary['pictures'].values())
    checks={'datasets':len(tables),'variants':len(specs),'families':summary['families'],
            'images':len(doc.inline_shapes),'combinations':sum(counts.values()),
            'cuda_checkpoints':len(checked_runs),
            'dispositions':dict(counts),'docx_sha256':sha(filename),'snapshot_sha256':summary['snapshot_sha256']}
    (path/'검증.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

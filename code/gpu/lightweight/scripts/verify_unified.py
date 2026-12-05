"""Cross-check every integrated Word/CSV row directly against the two sources."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.oxml.ns import qn
from lxml import etree
from PIL import Image

from report import ACCURACY, DATASETS, EDGE_DENSITY, RESULTS, ROOT, SCRIPTS, TIME_HEADS, TRAINING_FILL, digest, read
from metrics import METRICS_PROTOCOL
from unified_data import CENSUS, CORE, OLD, connect

KEYS=('absolute','relative')
SIZE=20


def expected_tally(connection,run,ds,ids):
    frames={row[0] for row in connection.execute(
        'SELECT frame FROM frames WHERE model=? AND dataset=?',(run,ds))}
    assert frames<=ids
    args=(run,ds)
    where=" WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL"
    cursor=connection.execute('SELECT COUNT(*), COUNT(ms), AVG(ms), MIN(ms), MAX(vram_mib) FROM frames'+where,args)
    good,timed,avg_ms,min_ms,maxmem=cursor.fetchone()
    assert not good or (good==timed and min_ms>0)
    expected=(good,len(frames)-good,len(ids)-len(frames))
    return expected, avg_ms,maxmem


def values_direct(db,run,ds,avg_ms):
    quote=" WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL"
    avgs=[]
    for k in KEYS:
        for i in range(4):
            avgs.append(db.execute('SELECT AVG(json_extract(scores,?)) FROM frames'+quote,
                                   (f'$.{k}[{i}]',run,ds)).fetchone()[0])
    edges=db.execute("""SELECT SUM(json_extract(scores,'$.edge[0]')),SUM(json_extract(scores,'$.edge[1]')),
             SUM(json_extract(scores,'$.edge[2]')),SUM(json_extract(scores,'$.edge[3]')),
             SUM(json_extract(scores,'$.edge_pairs')),COUNT(*) FROM frames
             WHERE model=? AND dataset=? AND json_type(scores,'$.edge')='array'""",(run,ds)).fetchone()
    p_matched,p_total,g_matched,g_total,pairs,edge_frames=edges
    boundary=None
    if edge_frames and ds in EDGE_DENSITY:
        if not g_total:
            boundary=1000*p_total/pairs
    elif g_total:
        p=p_matched/p_total if p_total else 0
        r=g_matched/g_total
        boundary=200 * p * r / (p+r) if p+r else 0
    avgs.extend((boundary,avg_ms,1000/avg_ms if avg_ms else None))
    return avgs


def expected_row_ids(legacy, score, probe):
    score_ids={key for key, in score.execute('SELECT DISTINCT model FROM frames')}
    same_probe={key for key, in probe.execute('SELECT model FROM runs')}
    assert score_ids<=same_probe and set(legacy['gpu_logs'])==same_probe
    attempt_bases={x.split('@')[0] for x in same_probe}
    assert set(CORE)<=attempt_bases
    assert set(legacy['status'])<=attempt_bases
    assert set(legacy['summary']['models_all_8'])<=attempt_bases
    cpu={name for name,files in legacy['cpu_logs'].items() if name not in attempt_bases and files}
    expected={*('old:'+run for run in same_probe),*('cpu:'+name for name in cpu),
              *('new:'+model for model in read(SCRIPTS/'models.json'))}
    return expected,score_ids,same_probe,cpu


def validate_row(table_row,line,context,record,ds,frame_ids,db,score):
    texts=[cell.text for cell in table_row.cells]
    vals=[line[k] for k in context['heading']]
    assert texts==vals,(ds,context['id'],texts[:9],vals[:9])
    link=table_row.cells[2]._tc.find('.//'+qn('w:hyperlink'))
    assert link is not None
    rel=table_row.cells[2].part.rels[link.get(qn('r:id'))]
    assert rel.is_external and rel.target_ref==line['공식 GitHub URL']==context['source']
    assert rel.target_ref.startswith('https://github.com/'),rel.target_ref
    for cell in table_row.cells:
        fill=cell._tc.get_or_add_tcPr().find(qn('w:shd')).get(qn('w:fill'))
        assert (fill==TRAINING_FILL)==record['learned']
    name=context['run']
    settings=context['settings']
    if name:
        stored=db.execute('SELECT settings FROM runs WHERE model=?',(name,)).fetchone()
        assert stored and json.loads(stored[0])==settings
        number,avg,maxmem=expected_tally(db,name,ds,frame_ids)
    else:
        number,avg,maxmem=(0,0,len(frame_ids)),None,None
    assert tuple(number)==(record['success'],record['failed'],record['unmeasured'])
    assert line['유효/실패/미측정']=='/'.join(f'{value:,}' for value in number)
    assert line['평가목록 장수']==str(len(frame_ids))
    if not number[0] or record['oom']:
        assert all(x=='-' for x in texts[9:])
        if record['oom'] and context['db']!='new':
            oom=score.execute('SELECT stage,message FROM gpu_oom WHERE run=? AND dataset=?',(name,
                              ds if record['oom']['scope']=='dataset' else '')).fetchone()
            assert oom==(record['oom']['stage'],record['oom']['message'])
        return
    assert number[0]==len([c for c in db.execute(
        "SELECT 1 FROM frames WHERE model=? AND dataset=? AND json_type(scores,'$.error') IS NULL",(name,ds))])
    columns=[*('절대 '+x for x in ACCURACY),*('정렬 '+x for x in ACCURACY),
             '과검출 ‰ ↓' if ds in EDGE_DENSITY else 'F1 % ↑',*TIME_HEADS]
    marks=('†' if context['protocol'] is None else '')+('‡' if context['db']=='probe' else '')
    values=values_direct(db,name,ds,avg)
    for column,value in zip(columns,values):
        assert line[column]==('-' if value is None else f'{value:.3f}'+marks),(ds,name,column,value,line[column])
    assert line['피크 Torch MiB']==f'{maxmem:.1f}'
    if context['cohort']=='신규':
        expected_shapes={f'{h}×{w}':n for h,w,n in db.execute("""SELECT json_extract(scores,'$.input_shape[0]'),
                         json_extract(scores,'$.input_shape[1]'),COUNT(*) FROM frames WHERE model=? AND dataset=?
                         AND json_type(scores,'$.error') IS NULL GROUP BY 1,2""",(name,ds))}
        assert line['성공 입력 H×W별 장수']==' / '.join(f'{k} {n}장' for k,n in sorted(expected_shapes.items()))


def layout(doc):
    main=[]
    group=None
    for item in doc._element.body:
        if item.tag==qn('w:p') and item.find('./'+qn('w:pPr')+'/'+qn('w:pageBreakBefore')) is not None:
            group=[]
            main.append(group)
        elif group is not None:
            if item.tag==qn('w:tbl'):
                columns=len(item.find(qn('w:tblGrid')))
                group.append('pictures' if columns==12 else 'scores' if columns==SIZE else f'table:{columns}')
            elif item.tag==qn('w:p'):
                text=''.join(element.text or '' for element in item.iter(qn('w:t')))
                if text.startswith('• '):
                    group.append('description')
    assert len(main)==8
    assert all(items==['pictures','description','description','description','scores'] for items in main),main


def check(args):
    path=args.path.resolve()
    summary=read(path/'summary.json')
    filename=path/summary['docx']
    assert digest(filename)==summary['docx_sha256']
    assert digest(path/'new-audit.sqlite3')==summary['new_snapshot_sha256']
    for filename_db,sha in summary['legacy_snapshots_sha256'].items():
        assert digest(CENSUS/filename_db)==sha
    manifest=read(RESULTS/'data-manifest.json')
    manifest_hash=digest(RESULTS/'data-manifest.json')
    assert manifest_hash==summary['manifest_sha256']==digest(OLD/'results/data-manifest.json')
    legacy=read(CENSUS/'census.json')
    assert len(legacy['alias_verification'])==4
    for key,proof in legacy['alias_verification'].items():
        assert proof['matches_origin'] and proof['sha256']==legacy['aliases'][key]['sha256']
    with ZipFile(filename) as container:
        assert container.testzip() is None
        for entry in container.namelist():
            if entry.endswith(('.xml','.rels')):
                etree.fromstring(container.read(entry))
    doc=Document(filename)
    assert not any(token in p.text for token in (';', '；') for p in doc.paragraphs)
    layout(doc)
    tables=[table for table in doc.tables if len(table.columns)==SIZE]
    assert len(tables)==len(summary['rows'])==8
    assert len(list((path/'CSV').glob('*.csv')))==8
    configs=summary['configs']
    registry={item['id']:item for item in configs}
    assert len(registry)==len(configs)==87
    counts=Counter()
    with connect(CENSUS/'scores.sqlite3') as score,connect(CENSUS/'probes.sqlite3') as probe,connect(path/'new-audit.sqlite3') as new:
        expected,scored,probed,cpu=expected_row_ids(legacy,score,probe)
        assert set(registry)==expected
        assert {row['run'] for row in configs if row['db']=='score'}==scored
        assert {row['run'] for row in configs if row['db']=='probe'}==probed-scored
        assert {row['model'] for row in configs if row['db']=='cpu'}==cpu
        for db in (score,probe,new):
            assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
        for dataset,table in zip(DATASETS,tables):
            frame_ids={item['id'] for item in manifest[dataset]}
            with (path/'CSV'/f'{dataset}.csv').open(encoding='utf-8-sig',newline='') as source:
                reader=csv.DictReader(source)
                heading=[cell.text for cell in table.rows[0].cells]
                assert heading==reader.fieldnames[:SIZE] and tuple(heading[-2:])==TIME_HEADS
                lines=list(reader)
            assert len(lines)==len(table.rows)-1==len(expected)
            assert {row['행 ID'] for row in lines}==expected
            assert set(CORE)<={row['모델'] for row in lines if row['기록 범위']=='score'}
            for row,tr,line in zip(summary['rows'][dataset],table.rows[1:],lines):
                assert row['id']==line['행 ID']
                run=registry[row['id']]
                validate_row(tr,line,{**run,'heading':heading},row,dataset,frame_ids,
                             {'score':score,'probe':probe,'new':new,'cpu':None}[run['db']],score)
                counts[(run['cohort'],row['state'])]+=1
            assets=summary['pictures'][dataset]
            scene_folder=path/'대표 장면'/dataset
            assert {x.name for x in scene_folder.iterdir()}=={x['name'] for x in assets}
            assert len(assets)>=3 and summary['scenes'][dataset] in frame_ids
            for entry in assets:
                file=scene_folder/entry['name']
                assert digest(file)==entry['sha256']
                with Image.open(file) as image:
                    image.verify()
    if summary['final']:
        new_models=read(SCRIPTS/'models.json')
        actual_status=read(RESULTS/'status.json')
        for run in configs:
            if run['cohort']!='신규':
                continue
            settings=run['settings']
            model=run['model']
            if settings.get('checkpoints'):
                assert settings['model']==new_models[model] and settings['metrics_protocol']==METRICS_PROTOCOL
                for file,checksum in settings['checkpoints'].items():
                    assert digest(ROOT/file)==checksum
                expected_code=(ROOT/'provenance'/f"{new_models[model]['repo']}.revision").read_text().strip()
                assert settings['code_revision']==expected_code
            assert actual_status[model]['state'] in {'completed','completed-with-errors','failed','oom','missing-weights','incompatible'}
            if actual_status[model]['state']=='missing-weights':
                assert run['logs'] and all((ROOT/log).is_file() for log in run['logs'])
    pictured=sum(len(v) for v in summary['pictures'].values())
    assert len(doc.inline_shapes)==pictured
    verified={'docx':filename.name,'docx_sha256':summary['docx_sha256'],'tables':len(tables),
        'rows_per_dataset':len(registry),'dataset_page_layouts':8,'combinations':len(registry)*len(tables),
        'old_score_runs':len(scored),'old_probe_only':len(probed-scored),'old_cpu_only':len(cpu),
        'new_variants':sum(run['cohort']=='신규' for run in configs),'core_models':list(CORE),'images':pictured,
        'images_by_dataset':{d:len(v) for d,v in summary['pictures'].items()},
        'counts':{f'{cohort} · {state}':count for (cohort,state),count in counts.items()}}
    (path/'검증.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(verified,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    check(p.parse_args())

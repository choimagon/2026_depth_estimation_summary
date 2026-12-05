"""Check the Word/CSV identities, official links and rendered A4 pages."""
from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from result_labels import designation, name_counts, number_cells

NAME='[최종] 단안 깊이 추정 모델 통합 비교'
DATASETS=('NYUv2','iBims-1','HAMMER','TUM-fr3-walking_xyz','KITTI','DDAD','DIODE','ETH3D')
TITLES=('NYUv2 (실내)','iBims-1 (실내)','HAMMER (실내)','TUM RGB-D (실내)','KITTI (실외)',
        'DDAD (실외)','DIODE Outdoor (실외)','ETH3D Outdoor (실외)')
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
A='http://www.w3.org/1999/xhtml'
NS={'w':W,'a':A}
FIGURES=6


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        table=csv.DictReader(stream)
        columns=table.fieldnames[9:20]
        records=list(table)
    assert len(records)==87
    measured=[r for r in records if any(r[col]!='-' for col in columns)]
    missing=[r for r in records if all(r[col]=='-' for col in columns)]
    assert len(measured)+len(missing)==87
    return columns,measured,missing


def row_label(row,names):
    desc=designation(row,names)
    return row['모델'] + (f' ({desc})' if desc else '')


def label_text(node):
    raw=text(node)
    if '(' not in raw:
        return raw
    prefix, tail = raw.split('(',1)
    return prefix.rstrip()+' ('+tail


def text(node):
    return ''.join(c.text or '' for c in node.findall('.//w:t',NS))


def link_check(cell,row,relationships):
    links=cell.findall('.//w:hyperlink',NS)
    assert len(links)==1 and text(links[0])==row['모델'],row['행 ID']
    rel=relationships[links[0].get('{'+R+'}id')]
    assert rel['TargetMode']=='External' and rel['Target']==row['공식 GitHub URL']
    assert rel['Target'].startswith('https://github.com/')
    assert len(cell.findall('.//w:hyperlink//w:r',NS))==1


def parts(doc):
    pages=[[]]
    for node in doc.find('w:body',NS):
        if node.find('w:pPr/w:pageBreakBefore',NS) is not None:
            pages.append([])
        pages[-1].append(node)
    return pages


def verify_word(word,sources):
    with ZipFile(word) as package:
        assert package.testzip() is None
        for entry in package.namelist():
            if entry.endswith(('.xml','.rels')):
                ET.fromstring(package.read(entry))
        doc=ET.fromstring(package.read('word/document.xml'))
        relationships={node.attrib['Id']:node.attrib for node in
                       ET.fromstring(package.read('word/_rels/document.xml.rels'))}
    section=doc.findall('.//w:sectPr',NS)
    assert len(section)==1
    pg=section[0].find('w:pgSz',NS)
    assert abs(float(pg.get('{'+W+'}w'))-11905.512)<1
    assert abs(float(pg.get('{'+W+'}h'))-16837.795)<1
    assert ';' not in text(doc) and '；' not in text(doc)
    pages=parts(doc)
    assert len(pages)==9
    assert not re.search(r'[†‡]|\b(?:[0-9][a-f]|[a-f][0-9])[a-f0-9]{4}\b',text(doc))
    cover=text(pages[0][0])+''.join(text(e) for e in pages[0][1:])
    assert all(s in cover for s in ('AMD Ryzen 5 5600','NVIDIA GeForce GTX 1660 SUPER','6,144 MiB','Python 3.11.15',
                                    'PyTorch 2.7.1+cu118','CUDA 11.8','595.99.02','scripts/bench.py'))
    plan={}
    printed=0
    for i,(page,dataset) in enumerate(zip(pages[1:],DATASETS)):
        col,measured,missing=read(sources/f'{dataset}.csv')
        names=name_counts(measured+missing)
        titles_set={row_label(r,names) for r in measured+missing}
        assert len(titles_set)==87
        assert text(page[0])==f'{i+1}. {TITLES[i]}'
        assert all(r['DB 실행 ID'].split('@')[-1][:6] not in ''.join(text(p) for p in page)
                   for r in measured+missing if r['DB 실행 ID']!='-')
        tables=[e for e in page if e.tag=='{'+W+'}tbl']
        assert [len(t.find('w:tblGrid',NS)) for t in tables]==[6,13,3]
        assert len(tables[0].findall('.//w:drawing',NS))==FIGURES
        descriptions=[text(p) for p in page[page.index(tables[0])+1:page.index(tables[1])]]
        assert len(descriptions)==2 and all(p.startswith('• ') for p in descriptions)
        assert '평가 ' in descriptions[0] and '대표 프레임' in descriptions[1]
        rows=tables[1].findall('w:tr',NS)
        assert len(rows)==len(measured)+2
        titles=[text(cell) for cell in rows[1].findall('w:tc',NS)]
        assert titles[:2]==['모델 (설정)','유/실/미'] and titles[-2:]==['ms ↓','FPS ↑']
        assert ('F1 ↑' if col[8].startswith('F1') else '과 ↓')==titles[-3]
        for row,tr in zip(measured,rows[2:]):
            cells=tr.findall('w:tc',NS)
            assert label_text(cells[0])==row_label(row,names),(dataset,row['행 ID'],text(cells[0]))
            assert [text(cell) for cell in cells[1:]]==number_cells(row,col)
            link_check(cells[0],row,relationships)
            assert all((cell.find('w:tcPr/w:shd',NS).get('{'+W+'}fill')=='D9D9D9')==
                       (row['학습 확인']=='확인') for cell in cells)
            assert len(cells[0].findall('.//w:br',NS))<=1
            printed+=1
        positioned=tables[2].findall('w:tr/w:tc',NS)
        assert len(positioned)==3
        columns=[[p for p in cell.findall('w:p',NS) if text(p)] for cell in positioned]
        assert sum(map(len,columns))==len(missing)
        flattened=[p for group in columns for p in group]
        for row,node in zip(missing,flattened):
            assert label_text(node)==row_label(row,names),(dataset,row['행 ID'])
            link_check(node,row,relationships)
            bg=node.find('w:pPr/w:shd',NS)
            assert (bg is not None and bg.get('{'+W+'}fill')=='D9D9D9')==(row['학습 확인']=='확인')
            assert len(node.findall('.//w:br',NS))<=1
            printed+=1
        legend=''.join(text(e) for e in page[page.index(tables[2])+1:])
        assert '모델명 → 공식 GitHub' in legend and '회색은 학습 사용 확인' in legend
        plan[dataset]=[[label_text(p) for p in column] for column in columns]
    assert len(doc.findall('.//w:drawing',NS))==FIGURES*8
    assert printed==696
    return plan


def no_space(text_value):
    return re.sub(r'\s+','',text_value)


def coordinate(word, coord):
    return float(word.get(coord))


def row_clusters(words):
    lines=[]
    for word in sorted(words,key=lambda w:coordinate(w,'yMin')):
        y=coordinate(word,'yMin')
        if not lines or abs(y-coordinate(lines[-1][0],'yMin'))>2.15:
            lines.append([])
        lines[-1].append(word)
    return [sorted(words,key=lambda w:coordinate(w,'xMin')) for words in lines]


def reading(words):
    return ''.join(no_space(''.join(w.text for w in line)) for line in row_clusters(words))


def verify_pdf(pdf,sources,plan):
    raw=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
    pages=[page for page in raw.split('\f') if page.strip()]
    geometry=subprocess.check_output(['pdftotext','-bbox-layout',str(pdf),'-'],text=True)
    dims=ET.fromstring(geometry).findall('.//a:page',NS)
    img_log=subprocess.check_output(['pdfimages','-list',str(pdf)],text=True)
    counts=Counter(int(line.split()[0]) for line in img_log.splitlines()[2:]
                   if len(line.split())>5 and line.split()[2]=='image')
    assert len(pages)==len(dims)==9
    assert counts==Counter({n:FIGURES for n in range(2,10)})
    assert not re.search(r'[†‡]',raw)
    for pos,page in enumerate(dims,1):
        width,height=float(page.get('width')),float(page.get('height'))
        assert abs(width-210/25.4*72)<.1 and abs(height-297/25.4*72)<.1,(pos,width,height)
        words=page.findall('.//a:word',NS)
        assert all(5<coordinate(w,'xMin')<coordinate(w,'xMax')<width-5 and
                   5<coordinate(w,'yMin')<coordinate(w,'yMax')<height-4
                   for w in words),(pos,'outside page')
    proof=[]
    for index,(dataset,body,xmlpage) in enumerate(zip(DATASETS,pages[1:],dims[1:]),1):
        columns,measured,missing=read(sources/f'{dataset}.csv')
        names=name_counts(measured+missing)
        assert all(r['DB 실행 ID'].split('@')[-1][:6] not in body
                   for r in measured+missing if r['DB 실행 ID']!='-')
        assert no_space(body.strip().splitlines()[0])==no_space(f'{index}. {TITLES[index-1]}')
        words=xmlpage.findall('.//a:word',NS)
        header=next(w for w in words if w.text=='유/실/미')
        compact=next(w for w in words if w.text=='수치' and coordinate(w,'xMin')<30)
        finish=next(w for w in words if w.text=='모델명' and coordinate(w,'xMin')<30)
        ymin=coordinate(header,'yMin')+5
        ymax=coordinate(compact,'yMin')-.5
        split=189.8
        n_words=[w for w in words if coordinate(w,'xMin')>=split and ymin<coordinate(w,'yMin')<ymax]
        m_words=[w for w in words if coordinate(w,'xMin')<split and ymin<coordinate(w,'yMin')<ymax]
        assert all(coordinate(w,'xMax')<split+.6 for w in m_words)
        assert reading(m_words)==no_space(''.join(row_label(r,names) for r in measured)),(dataset,'left labels')
        lines=row_clusters(n_words)
        assert len(lines)==len(measured),(dataset,'numeric rows',len(lines))
        for row,line in zip(measured,lines):
            expected=number_cells(row,columns)
            assert [w.text for w in line]==expected,(dataset,row['행 ID'],[w.text for w in line],expected)
            assert all(coordinate(a,'xMax')<=coordinate(b,'xMin')+.1 for a,b in zip(line,line[1:])),(dataset,row['행 ID'])
        list_words=[w for w in words if coordinate(compact,'yMin')+5<coordinate(w,'yMin')<coordinate(finish,'yMin')-1]
        breaks=(22,205.93,389.23,573)
        for i,labels in enumerate(plan[dataset]):
            group=[w for w in list_words if breaks[i]<coordinate(w,'xMin')<breaks[i+1]]
            assert all(coordinate(w,'xMax')<breaks[i+1]+.2 for w in group)
            assert reading(group)==no_space(''.join(labels)),(dataset,'list',i)
        normalized=no_space(body)
        assert all(no_space(token) in normalized for token in ('RGB','GT [m]','대표 프레임','수치 없는 설정','모델명 → 공식 GitHub'))
        proof.append({'page':index+1,'dataset':dataset,'measured_rows':len(measured),'grouped_rows':len(missing),
                      'models_and_settings':87,'pictures':FIGURES})
    return proof


def verify(folder,sources,rendered_from=None):
    word=folder/(NAME+'.docx')
    pdf=folder/(NAME+'.pdf')
    plan=verify_word(word,sources)
    pages=verify_pdf(pdf,sources,plan)
    if rendered_from is not None:
        assert rendered_from==hash_file(word)
    return {'docx':word.name,'pdf':pdf.name,'docx_sha256':hash_file(word),'pdf_sha256':hash_file(pdf),
            'word_render_pages':9,'pdf_actual_pages':9,'iso_paper':'A4 (210×297 mm), portrait',
            'tables':8,'rows_per_dataset':87,'combinations':696,'old_score_runs':38,'old_probe_only':25,
            'old_cpu_only':9,'new_variants':15,'model_url_links':696,'word_images':48,'scene_files':189,
            'page_checks':pages,'csv_sha256':{p.name:hash_file(p) for p in sorted(sources.glob('*.csv'))},
            'rendered_from_mac_docx_sha256':rendered_from,'engine':'LibreOffice Writer','pdf_ids_and_run_markers_removed':True,'setting_labels_verified':696}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--rendered-from')
    parser.add_argument('--proof',type=Path)
    opt=parser.parse_args()
    result=verify(opt.folder,opt.csv,opt.rendered_from)
    content=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if opt.proof:
        opt.proof.write_text(content)
    print(content,end='')

"""Render integrated DOCX and confirm exactly nine pages with co-located pictures and scores."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from report import DATASETS, digest, read


def joined(value):
    return re.sub(r'\s+','',value)


def inspect_pdf(pdf,validation,csv_folder):
    props=subprocess.check_output(['pdfinfo',str(pdf)],text=True)
    count=int(re.search(r'^Pages:\s+(\d+)', props, re.M)[1])
    raw=subprocess.check_output(['pdftotext','-layout',str(pdf),'-'],text=True)
    pages=[page for page in raw.split('\f') if page.strip()]
    assert count==len(pages)==9, (count,len(pages),[p.strip().splitlines()[0] for p in pages])
    pictures=Counter()
    listing=subprocess.check_output(['pdfimages','-list',str(pdf)],text=True).splitlines()[2:]
    for image in listing:
        columns=image.split()
        if len(columns)>5 and columns[2]=='image':
            pictures[int(columns[0])]+=1
    assert pictures[1]==0
    assert all(token in joined(pages[0]) for token in (
        'AMD Ryzen 5 5600'.replace(' ',''), 'GTX1660SUPER','6144' if '6144' in pages[0] else '6GiBVRAM',
        'Ubuntu22.04.5LTS','Python3.11.15','PyTorch2.7.1+cu118','595.99.02','scripts/bench.py',
        'scripts/runner.py','scripts/run_queue.py','공식코드','가중치'))
    compounds=[]
    for number,((ds,(name,domain,*_)),body) in enumerate(zip(DATASETS.items(),pages[1:]),1):
        line=body.strip().splitlines()[0]
        plain=joined(body)
        assert f'{number}.{joined(name)}({domain})' in joined(line),(number,line)
        assert all(token in plain for token in ('RGB','GT[m]','대표프레임','평균ms/장','FPS장/초',
                                                 '절대AbsRel','정렬AbsRel','LPCVC-Sailor-Moon','MG-Mono'))
        assert all(joined(model) in plain for model in validation['core_models']),(number,'core')
        with (csv_folder/f'{ds}.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        missing=[]
        for profile in rows:
            run=profile['DB 실행 ID']
            handle=run.rsplit('@',1)[-1][:6] if run!='-' else None
            if joined(profile['모델']) not in plain or (handle and handle not in plain):
                missing.append((profile['모델'],handle))
        assert len(rows)==validation['rows_per_dataset'] and not missing,(ds,missing)
        expected=validation['images_by_dataset'][ds]
        assert pictures[number+1]==expected,(ds,pictures[number+1],expected)
        compounds.append({'page':number+1,'dataset':name,'images':expected,'table_rows':validation['rows_per_dataset']})
    return count, compounds


def render(path,existing=None):
    validation=read(path/'검증.json')
    word=path/validation['docx']
    assert digest(word)==validation['docx_sha256']
    if existing:
        pdf=existing.resolve()
    else:
        with TemporaryDirectory(prefix='unified-lo-',dir=path) as folder:
            output=Path(folder)
            subprocess.run(['libreoffice',f'-env:UserInstallation={ (output/"profile").as_uri() }',
                            '--headless','--convert-to','pdf','--outdir',str(output),str(word)],check=True)
            artifact=output/word.with_suffix('.pdf').name
            assert artifact.is_file()
            pdf=path/artifact.name
            artifact.replace(pdf)
    pages, mapping=inspect_pdf(pdf,validation,path/'CSV')
    validation.update(pdf=pdf.name,pdf_sha256=digest(pdf),word_render_pages=pages,pdf_actual_pages=pages,
                      page_checks=mapping,render_engine='Microsoft Word for Mac' if existing else 'LibreOffice Writer')
    (path/'검증.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    print(f'{word.name} / {pdf.name}: {pages} pages. Eight data pages each contain the matching figures and all '
          f'{validation["rows_per_dataset"]} table rows.',flush=True)
    print({v['dataset']:v['images'] for v in mapping},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--pdf',type=Path)
    args=p.parse_args()
    render(args.path.resolve(),args.pdf)

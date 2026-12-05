"""Inventory recorded legacy trials and aggregate both benchmark databases."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics

from report import DATASETS, EDGE_DENSITY, RESULTS, ROOT, SCRIPTS, TERMINAL, digest, read
from metrics import METRICS_PROTOCOL

OLD=ROOT.parent/'depth_est_test'
CENSUS=RESULTS/'legacy-snapshot'
CORE=('DA-V2-Small','DA-V2-Small-hypersim','Metric3D-V2-Small','moge-2-vits-normal',
      'unidepth-v2-vits14','DA3METRIC-LARGE','DA3-SMALL','Omnidata-v2')
OLD_CODE={
    'dav2':('DAV2-inference','2024'), 'dav1':('DAV1-inference','2024'),
    'da3':('DA3','2025'), 'adabins':('AdaBins','2021'), 'deepfactors':('DeepFactors','2020'),
    'laina':('Laina','2016'), 'metric3d':('Metric3D','2024'), 'midas':('MiDaS','2023'),
    'moge':('MoGe','2025'), 'unidepth':('UniDepth','2025'), 'hf_depth':('ZoeDepth','2023'),
    'omnidata':('omnidata-inference','2022'), 'dpt_metric':('DPT','2021'),
    'depth_pro':('DepthPro','2025'), 'video_depth':('VideoDepthAnything','2025'),
}
NEW_YEAR={
    'FD-Depth':'2026','Depth Pro 2-S':'2026','ZipDepth':'2026','FlexDepth':'2026',
    'DepthART-S':'2026','Distill Any Depth Small':'2025','Delta':'2026','MG-Mono':'2025',
    'UniK3D':'2025','LPCVC Sailor Moon':'2025',
}
SHORT_ERRORS={
    'missing-weights':'공식 가중치 미확보','incompatible':'재현 실패',
    'failed':'재현 실패','running':'진행 중','probing':'예비 실행 중','preparing':'준비 중',
    'pending':'대기',
}


def connect(path):
    return sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=30)


def copy_snapshot(source, output):
    temporary=output.with_suffix('.tmp')
    temporary.unlink(missing_ok=True)
    with connect(source) as before, sqlite3.connect(temporary) as after:
        before.backup(after)
    temporary.replace(output)


def inventory_db(path,include_frames=True):
    runs={}
    grouped=defaultdict(list)
    ooms={}
    with connect(path) as db:
        for run,raw in db.execute('SELECT model,settings FROM runs ORDER BY rowid'):
            runs[run]=json.loads(raw)
        if include_frames:
            for run,dataset,frame,ms,vram,raw in db.execute('SELECT model,dataset,frame,ms,vram_mib,scores FROM frames'):
                grouped[run,dataset].append((frame,ms,vram,json.loads(raw)))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpu_oom'").fetchone():
            for name,dataset,run,stage,message in db.execute('SELECT * FROM gpu_oom'):
                ooms[run,dataset]={'stage':stage,'message':message,'scope':'dataset' if dataset else 'load'}
    return runs,grouped,ooms


def settle_sources():
    CENSUS.mkdir(exist_ok=True)
    for name in ('scores','probes'):
        copy_snapshot(OLD/'results'/f'{name}.sqlite3',CENSUS/f'{name}.sqlite3')
    old_manifest=OLD/'results/data-manifest.json'
    assert digest(old_manifest)==digest(RESULTS/'data-manifest.json')
    assert digest(OLD/'scripts/metrics.py')==digest(SCRIPTS/'metrics.py')
    old_sources={
        'models':OLD/'scripts/models.json', 'queue':OLD/'scripts/queue.json',
        'status':OLD/'results/queue-status.json','summary':OLD/'results/summary.json',
        'aliases':OLD/'results/checkpoint-aliases.json','training':OLD/'scripts/training_evidence.json',
        'timing':OLD/'results/timing-replays.json','model_versions':OLD/'results/model-versions.txt',
    }
    data={name:read(file) for name,file in old_sources.items() if file.suffix=='.json'}
    data['source_hashes']={str(file):digest(file) for file in old_sources.values()}
    data['model_versions']=old_sources['model_versions'].read_text()
    data['snapshot_hashes']={file.name:digest(file) for file in (CENSUS/'scores.sqlite3',CENSUS/'probes.sqlite3')}
    scored,_,ooms=inventory_db(CENSUS/'scores.sqlite3',False)
    probed,_,_=inventory_db(CENSUS/'probes.sqlite3',False)
    log_index=defaultdict(list)
    cpu_diagnostics=defaultdict(list)
    for file in sorted((OLD/'logs').rglob('*.log')):
        relative=str(file.relative_to(OLD))
        for line in file.read_text(errors='replace').splitlines():
            word=line.split(maxsplit=1)[0] if line.strip() else ''
            if word in scored or word in probed:
                if relative not in log_index[word]:
                    log_index[word].append(relative)
            if ' CPU diagnostics ' in line and word in data['models']:
                cpu_diagnostics[word].append(relative)
    data['gpu_logs']=dict(log_index)
    data['cpu_logs']=dict(cpu_diagnostics)
    data['alias_verification']={}
    for name,entry in data['aliases'].items():
        path=OLD/'checkpoints'/name
        if path.is_file():
            checksum=digest(path)
            data['alias_verification'][name]={'sha256':checksum,'matches_origin':checksum==entry['sha256'],
                                             'source':entry['alias_url']}
    assert all(v['matches_origin'] for v in data['alias_verification'].values())
    with connect(CENSUS/'scores.sqlite3') as db:
        frame_runs={run for run, in db.execute('SELECT DISTINCT model FROM frames')}
    assert frame_runs==set(scored) and set(scored)<=set(probed)
    assert {(run,d) for run,d in ooms} <= {(run,d) for run in probed for d in (*DATASETS,'')}
    attempted={run.rsplit('@',1)[0] for run in probed}
    assert set(data['status'])<=attempted
    assert set(data['summary']['models_all_8'])<=attempted
    assert set(CORE)<=attempted
    (CENSUS/'census.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(f'Legacy intake {len(frame_runs)} score runs, {len(probed)} distinct CUDA run IDs, '
          f'{len(set(cpu_diagnostics)-attempted)} CPU-only diagnostic checkpoints, {len(ooms)} scoped OOM records.',flush=True)
    return data


def repo_url(model, spec):
    if spec['adapter']=='laina':
        return 'https://github.com/irolaina/FCRN-DepthPrediction'
    if spec['adapter']=='omnidata':
        return 'https://github.com/EPFL-VILAB/omnidata'
    url=spec['source']
    if url.startswith('https://github.com/'):
        return '/'.join(url.rstrip('/').split('/')[:5])
    return url


def old_version(model,spec):
    adapter=spec['adapter']
    repo,year=OLD_CODE[adapter]
    if model.startswith(('Metric3D-V1','unidepth-v1')):
        year='2023' if adapter=='metric3d' else '2024'
    if model=='Omnidata-v1':
        year='2021'
    if model.startswith('MiDaS-midas_v21'):
        year='2020'
    if model=='MiDaS-v2-MIX5':
        year='2019'
    return f'models/{repo}',year


def old_weights(model,data):
    if model=='Laina-NYU':
        return ['checkpoints/Laina-NYU/','checkpoints/Laina-NYU-TF.zip']
    if model=='Laina-Make3D':
        return ['checkpoints/Laina-Make3D/Make3D_ResNet-UpProj.mat']
    if model.startswith('DeepFactors-'):
        return ['checkpoints/DeepFactors/']
    return [path for path in data['queue'].get(model,{}).get('requires',[])
            if path.startswith('checkpoints/') and not path.endswith('.ready')]


def profile(settings):
    return {k:v for k,v in settings.items() if k.startswith(('DEPTH_', 'MOGE_', 'UNIDEPTH_'))}


def old_shape(model,spec,settings):
    adapter=spec['adapter']
    size=settings.get('DEPTH_INPUT_SIZE')
    if adapter=='metric3d':
        return (size or ('616x1064' if spec['args'][-1]=='v2' else '544x1216')).replace('x','×')
    if adapter=='dav2':
        value=size or '518'
        return ('긴변 목표 ' if settings.get('DEPTH_SIZE_REFERENCE')=='longest' else '짧은 변 목표 ')+value
    if adapter in ('dav1','da3','video_depth'):
        return '목표 '+(size or ('504' if adapter=='da3' else '518'))
    if adapter=='moge':
        return '가변 · 단계 '+settings.get('MOGE_RESOLUTION_LEVEL','9')
    if adapter=='unidepth':
        return '가변 · 단계 '+settings.get('UNIDEPTH_RESOLUTION_LEVEL','기본')
    if adapter=='adabins':
        return f'W {size or "640"} · H 가변'
    if adapter=='depth_pro':
        return '1536×1536'
    if adapter=='midas':
        return '목표 '+(size or spec['args'][0].rsplit('_',1)[-1])
    if adapter=='omnidata':
        return '384×384'
    if adapter=='laina':
        return '173×230' if model.endswith('Make3D') else '228×304'
    if adapter=='deepfactors':
        return '192×256'
    if adapter=='hf_depth':
        return '가변 · 저자 전처리'
    if adapter=='dpt_metric':
        return '목표 384'
    return '가변'


def short_camera(value):
    if '회색조' in value:
        return 'RGB→회색조'
    if '반전' in value:
        return 'RGB·반전 평균'
    if any(x in value for x in ('제공','배포 카메라')):
        return 'RGB + K'
    if any(x in value for x in ('자체','FOV')):
        return 'RGB·자체 보정'
    if '정적' in value:
        return 'RGB·정적 모드'
    return 'RGB'


def summarize(good,kind):
    if not good:
        return None
    scores=[item[3] for item in good]
    ms=[item[1] for item in good]
    assert all(value is not None and value>0 for value in ms)
    mean_ms=statistics.mean(ms)
    edges=[score for score in scores if score.get('edge') is not None]
    pairs=sum(score['edge_pairs'] for score in edges)
    f1,density=None,None
    edge_gt=0
    if edges:
        tp,predicted,matched,edge_gt=map(sum,zip(*(s['edge'] for s in edges)))
        if edge_gt:
            p=tp/predicted if predicted else 0
            r=matched/edge_gt
            f1=200*p*r/(p+r) if p+r else 0.
        elif pairs:
            density=1000*predicted/pairs
    out={
        'absolute': list(map(statistics.mean,zip(*(s['absolute'] for s in scores)))) if kind=='metric' else None,
        'relative':list(map(statistics.mean,zip(*(s['relative'] for s in scores)))),
        'ms':mean_ms,'fps':1000/mean_ms,'f1':f1,'density':density,
        'shapes':dict(Counter('×'.join(map(str,s['input_shape'])) for s in scores if s.get('input_shape'))),
        'edge_frames':len(edges),'edge_pairs':pairs,'gt_edges':edge_gt,
        'vram':max(item[2] for item in good),'gt_support':sum(s['valid'] for s in scores)/sum(s['pixels'] for s in scores),
    }
    return out


def records_for(paths, dataset_expected, final):
    legacy=read(CENSUS/'census.json')
    full,full_rows,ooms=inventory_db(CENSUS/'scores.sqlite3')
    probes,probe_rows,_=inventory_db(CENSUS/'probes.sqlite3')
    new,new_rows,new_oom=inventory_db(paths['new'])
    for records in (full_rows,probe_rows,new_rows):
        for (_,dataset),observations in records.items():
            assert {r[0] for r in observations}<=dataset_expected[dataset]
    config=read(SCRIPTS/'models.json')
    new_status=read(RESULTS/'status.json',{})
    if final:
        assert all(new_status.get(name,{}).get('state') in TERMINAL for name in config)
    training=read(SCRIPTS/'training.json')
    aliases=legacy['alias_verification']
    configs=[]
    for run,settings in sorted(probes.items(),key=lambda item:(item[0].split('@')[0].lower(),
                              item[0] not in full,item[1].get('metrics_protocol')!=METRICS_PROTOCOL,item[0])):
        name=run.rsplit('@',1)[0]
        source=full if run in full else probes
        assert source[run]==settings
        spec=settings['model']
        code,year=old_version(name,spec)
        weights=old_weights(name,legacy)
        known_alias=[aliases[Path(file).name] for file in weights if Path(file).name in aliases]
        log=legacy['gpu_logs'].get(run,[])
        queue_log=legacy['status'].get(name,{}).get('log')
        if queue_log and queue_log in log:
            log=[queue_log]+[p for p in log if p!=queue_log]
        configs.append(dict(id='old:'+run,run=run,model=name,cohort='기존',db='score' if run in full else 'probe',
            source=repo_url(name,spec),year=year, code=code, weights=weights, aliases=known_alias,
            kind=spec['kind'], camera=spec['camera'], shape=old_shape(name,spec,settings), settings=settings,
            logs=log, weight_url=known_alias[0]['source'] if known_alias else repo_url(name,spec),
            protocol=settings.get('metrics_protocol'), remarks=spec.get('reason','')))
    gpu_bases={r['model'] for r in configs}
    for name,logs in sorted(legacy['cpu_logs'].items()):
        if name in gpu_bases:
            continue
        spec=legacy['models'][name]
        code,year=old_version(name,spec)
        weights=old_weights(name,legacy)
        known_alias=[aliases[Path(file).name] for file in weights if Path(file).name in aliases]
        configs.append(dict(id='cpu:'+name,run=None,model=name,cohort='기존',db='cpu',source=repo_url(name,spec),
            year=year,code=code,weights=weights,aliases=known_alias,kind=spec['kind'],camera=spec['camera'],
            shape='GPU 미측정',settings={},logs=logs,protocol=None, remarks='CPU 진단만 기록',
            weight_url=known_alias[0]['source'] if known_alias else repo_url(name,spec)))
    for name,spec in config.items():
        ids=[run for run,cfg in new.items() if run.rsplit('@',1)[0]==name and cfg['model']==spec]
        assert len(ids)<=1,ids
        run=ids[0] if ids else None
        status=new_status.get(name,{})
        log=status.get('log') or spec.get('proof')
        configs.append(dict(id='new:'+name,run=run,model=name,cohort='신규',db='new',source=spec['source'],
            year=NEW_YEAR[spec['family']],code='models/'+spec['repo'],weights=spec['checkpoint'],
            kind=spec['kind'],camera=spec['camera'],shape='192×640 예정' if name=='MG-Mono' else '-',
            settings=new.get(run,{}),logs=[log] if log else [],protocol=METRICS_PROTOCOL,
            remarks=spec.get('notes') or spec.get('reason',''),new_state=spec.get('excluded') or status.get('state','pending'),
            reason=spec.get('reason') or status.get('reason',''),weight_url=spec['source']))
    rows={}
    for dataset,ids in dataset_expected.items():
        selected=[]
        for item in configs:
            model,run,source=item['model'],item['run'],item['db']
            frames={'score':full_rows,'probe':probe_rows,'new':new_rows}.get(source,{})
            obs=frames.get((run,dataset),[])
            candidates=new_oom if source=='new' else ooms
            oom=candidates.get((run,dataset)) or candidates.get((run,''))
            # Loading OOM can terminate before a benchmark run row exists.
            if not run and source=='new' and item.get('new_state')=='oom':
                scope=[detail for (r,d),detail in new_oom.items() if r.split('@')[0]==model and d in (dataset,'')]
                oom=scope[0] if scope else None
            errors=Counter(r[3]['error'] for r in obs if 'error' in r[3])
            good=[item for item in obs if 'error' not in item[3]]
            reason=' / '.join(f'{k} ({v}장)' for k,v in errors.most_common(3))
            kind=item['kind']
            metrics=summarize(good,kind) if not oom else None
            unmeasured=len(ids)-len(obs)
            if oom:
                state='OOM·로드' if oom['scope']=='load' else 'OOM·추론'
                reason=oom['message']
            elif source=='cpu':
                state='CPU 진단'
                reason='CPU 진단 로그만 확인. 공통 CUDA 평가의 프레임·시간 기록 없음.'
            elif source=='probe':
                state='예비·채점' if good else '예비·실패' if obs else '예비·미측정'
                if not obs and model=='Metric3D-V2-Giant2':
                    reason='저장된 예비 실행은 모델 로드 중 학습 텐서 누락 오류로 중단.'
                elif not obs and model=='unidepth-v1-vitl14':
                    reason='이 데이터셋 예비 기록 없음. xFormers CUDA 연산자 불일치 로그 참조.'
                else:
                    reason=reason or ('정해진 소수 프레임 예비 실행.' if obs else
                            '이 데이터셋 예비 프레임 기록 없음. 실행·실패 로그를 참조.')
            elif source=='new' and item.get('new_state') in {'missing-weights','failed','incompatible'} and not good:
                state=SHORT_ERRORS[item['new_state']]
                reason=reason or item['reason'] or '실행 로그 참조.'
            elif len(obs)==len(ids) and good:
                state='완료' if not errors else '일부 실패'
            elif obs:
                state='부분' if good else '실패'
                if source=='score' and unmeasured:
                    reason=(reason+' / ' if reason else '')+'기존 중단 또는 전체 목록 미수행.'
            elif source=='new':
                state=SHORT_ERRORS.get(item['new_state'],'미측정')
                reason=reason or item['reason']
            else:
                state='미측정'
                reason='이 설정의 기존 본평가 프레임 기록 없음.'
            if source=='new':
                learned=dataset in training[model]['confirmed']
                learn_source=training[model]['source']
                learn_note=training[model]['note']
            else:
                evidence=legacy['training'].get(model,{}).get(dataset)
                learned=bool(evidence and evidence[0]=='사용 확인')
                learn_note=evidence[1] if evidence else '미확인'
                learn_source=evidence[2] if evidence else ''
            selected.append({'id':item['id'],'count':len(ids),'success':len(good),'failed':sum(errors.values()),
                'unmeasured':unmeasured,'state':state,'reason':reason,'metrics':metrics,
                'learned':learned,'training_source':learn_source,'training_note':learn_note,
                'oom':oom,'scene_eligible':None})
        rows[dataset]=selected
    return configs,rows

from pathlib import Path
import json
models = json.loads(Path('models.json').read_text())
queue = {}
def add(name, required, *settings, **extra):
    queue[name] = dict(requires=[path if path.startswith('models/') else f'checkpoints/{path}' for path in required],
                       settings=list(settings) or [{}], **extra)
fp16 = dict(DEPTH_FP16='1')
def reduced(size):
    return dict(DEPTH_FP16='1', DEPTH_INPUT_SIZE=str(size))
for variant, size in [('vits','Small'),('vitb','Base'),('vitl','Large')]:
    for domain in ['', 'hypersim', 'vkitti']:
        kind = f'-{domain}' if domain else ''
        name = f'DA-V2-{size}{kind}'
        ckpt = f'depth_anything_v2_{"metric_"+domain+"_" if domain else ""}{variant}.pth'
        size_cap = 448 if variant == 'vits' else 392
        add(name,[ckpt],{**reduced(size_cap),'DEPTH_SIZE_REFERENCE':'longest'},
            {'DEPTH_INPUT_SIZE':str(size_cap),'DEPTH_SIZE_REFERENCE':'longest'})
for name, row in models.items():
    if row.get('status'):
        continue
    adapter, args = row['adapter'], row['args']
    if adapter == 'moge':
        add(name,[args[1]],dict(DEPTH_FP16='1',MOGE_RESOLUTION_LEVEL='0'),
            dict(DEPTH_FP16='1',MOGE_NUM_TOKENS='784'),dict(MOGE_RESOLUTION_LEVEL='0'))
    if adapter == 'metric3d':
        sizes = ('448x784','336x588') if args[-1]=='v2' else ('384x864','320x704')
        add(name,['models/Metric3D/hubconf.py',args[1]],*(reduced(size) for size in sizes),
            {'DEPTH_INPUT_SIZE':sizes[-1]})
    if adapter == 'unidepth':
        add(name,[args[1]+'/config.json',args[1]+'/model.safetensors'],
            dict(DEPTH_FP16='1',UNIDEPTH_RESOLUTION_LEVEL='2'),dict(UNIDEPTH_RESOLUTION_LEVEL='1'))
    if adapter == 'hf_depth':
        add(name,[args[0]+'/'+suffix for suffix in ('config.json','model.safetensors','preprocessor_config.json')],fp16,{})
    if adapter == 'da3':
        add(name,[args[0]+'/config.json',args[0]+'/model.safetensors'],reduced(392),reduced(280))
    if adapter == 'midas':
        add(name,[args[1] if len(args)>1 else args[0]+'.pt'],fp16,{})
    if adapter == 'omnidata':
        add(name,['models/omnidata-inference/omnidata_tools/torch/demo.py',f'omnidata_dpt_depth_{args[0]}.ckpt'],fp16,{})
    if adapter == 'depth_pro':
        add(name,['depth_pro.pt'],fp16,{**fp16,'DEPTH_PATCH_BATCH':'8'},
            {**fp16,'DEPTH_PATCH_BATCH':'4'})
    if adapter == 'dpt_metric':
        add(name,[f'DPT_{args[0]}.ready'],fp16,{})
        queue[name]['requires']=[f'checkpoints/dpt_hybrid_{args[0]}-{"2ce69ec7" if args[0]=="nyu" else "cb926ef4"}.pt']
    if adapter == 'video_depth':
        add(name,[f'{"metric_" if args[1] else ""}video_depth_anything_{args[0]}.pth'],reduced(350),reduced(280))
    if adapter == 'vggt':
        add(name,['models/VGGT/vggt/models/vggt.py','vggt-1b.pt'],
            *({**reduced(size),'DEPTH_SIZE_REFERENCE':'longest'} for size in (350,280)))
    if adapter == 'adabins':
        add(name,['models/gen-efficientnet/hubconf.py',f'AdaBins_{args[0]}.pt'],reduced(512),{'DEPTH_INPUT_SIZE':'512'})
    if adapter == 'mast3r':
        add(name,['models/MASt3R/mast3r/model.py','models/MASt3R/dust3r/dust3r/model.py','naver--MASt3R-metric/model.safetensors'],fp16,{})
    if adapter == 'deepfactors':
        add(name,['DeepFactors.ready'],{}, environment='legacy-env')
    if adapter == 'dav1':
        add(name,['models/DAV1-inference/depth_anything/dpt.py',args[0]+'/pytorch_model.bin'],reduced(350),reduced(280))
    if adapter == 'dav1_metric':
        add(name,['models/DAV1-inference/metric_depth/zoedepth/models/builder.py',
                  'depth_anything_vitl14.pth',f'depth_anything_metric_depth_{args[0]}.pt'],fp16,{})
    if adapter == 'laina':
        if args[0] == 'NYU':
            add(name,['Laina-NYU.ready'],{}, environment='legacy-env')
        else:
            add(name,['Laina-Make3D.ready'],{})
    if 'environment' in queue.get(name,{}):
        queue[name]['requires'].append(queue[name]['environment']+'/.cuda-verified')
priority = ['DA-V2-Small','DA-V2-Small-hypersim','Metric3D-V2-Small','moge-2-vits-normal',
            'unidepth-v2-vits14','DA3METRIC-LARGE','DA3-SMALL','Omnidata-v2','ZoeDepth-NK',
            'Depth-Pro-RGB','DA-V2-Small-vkitti','MiDaS-dpt_swin2_tiny_256','AdaBins-nyu',
            'DA-V1-Small','Laina-NYU','DeepFactors-ScanNet','DeepFactors-ScanNet-predicted-code']
queue={name:queue[name] for name in list(dict.fromkeys([*priority,*queue])) if name in queue}
Path('queue.json').write_text(json.dumps(queue,indent=2))

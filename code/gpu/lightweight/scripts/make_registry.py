import json
from pathlib import Path
R = Path(__file__).resolve().parent
rows = {}
def add(id, family, repo, adapter, kind, source, checkpoint, args=(), gate=None, notes='', camera='RGB'):
    rows[id]=dict(family=family, repo=repo, adapter=adapter, kind=kind, source=source, checkpoint=checkpoint,
                  args=list(args), gate=gate, notes=notes, camera=camera)
add('FD-Depth-NYU','FD-Depth','FD-Depth','fd_depth','metric','https://github.com/starsleep/FD-Depth',
    ['models/FD-Depth/workspace/checkpoint/NYU/FDDepth.pth'],['NYU'],notes='저자 NYU 헤드. 입력 256×320. 평가 목록의 RGB 전체를 저자 입력 크기에 맞췄다.')
add('FD-Depth-KITTI','FD-Depth','FD-Depth','fd_depth','metric','https://github.com/starsleep/FD-Depth',
    ['models/FD-Depth/workspace/checkpoint/KITTI/FDDepth.pth'],['KITTI'],notes='저자 KITTI 헤드. 입력 192×640. DDAD 전이에 논문이 사용한 체크포인트다.')
add('Depth-Pro-2-S','Depth Pro 2-S','DepthPro2','depth_pro_2','metric','https://github.com/apple-aiml-research/ml-depth-pro-2',
    ['checkpoints/depthpro2-s-bgcc6f8bg3.pt','checkpoints/depthpro2-fov-ew55zg4kq7.pt'],camera='RGB + 자체 초점거리 추정',notes='GT 해상도 RGB, 32의 배수 복제 패딩, FP32, 프레임 독립 추론.')
add('ZipDepth','ZipDepth','ZipDepth','zip_depth','invdepth','https://github.com/fabiotosi92/ZipDepth',
    ['models/ZipDepth/checkpoints/zipdepth_base.pth'],notes='공식 GPU용 unfold 가중치. 짧은 변 384, 종횡비 유지 후 32의 배수로 조정.')
add('FlexDepth-Nano','FlexDepth','FlexDepth','flex_depth','invdepth','https://github.com/startnew/flexdepth',
    ['checkpoints/flexdepth/kt/flex_n/encoder.pth','checkpoints/flexdepth/kt/flex_n/depth.pth'],['n'],gate='provenance/flex.ready')
add('FlexDepth-Small','FlexDepth','FlexDepth','flex_depth','invdepth','https://github.com/startnew/flexdepth',
    ['checkpoints/flexdepth/kt/flex_s/encoder.pth','checkpoints/flexdepth/kt/flex_s/depth.pth'],['s'],gate='provenance/flex.ready')
for typ in ('relative','indoor','outdoor','mobilenet'):
    add('DepthART-S-'+typ,'DepthART-S','DepthART','depth_art','metric' if typ in ('indoor','outdoor') else 'invdepth',
        'https://github.com/xuefeng-cvr/DepthART',[],[typ],gate='provenance/depthart.ready',
        camera='RGB + 배포 카메라 내부표정' if typ in ('indoor','outdoor') else 'RGB')
add('Distill-Any-Depth-Small','Distill Any Depth Small','DistillAnyDepth','distill_depth','invdepth',
    'https://github.com/Westlake-AGI-Lab/Distill-Any-Depth',['checkpoints/distill-small.safetensors'],gate='provenance/distill.ready')
add('Delta','Delta','Delta','delta_depth','invdepth','https://github.com/GitGud-f/Delta',
    ['models/Delta/model/checkpoints/Delta.pth'],gate='provenance/delta.ready')
add('MG-Mono','MG-Mono','MGMono','mg_mono','invdepth','https://github.com/PENGFly2022/MGMono',
    [],gate='provenance/mgmono.ready')
add('UniK3D-S','UniK3D','UniK3D','unik3d','metric','https://github.com/lpiccinelli-eth/UniK3D',
    ['checkpoints/unik3d-vits/config.json','checkpoints/unik3d-vits/model.safetensors'],gate='provenance/unik3d.ready')
add('LPCVC-Sailor-Moon','LPCVC Sailor Moon','SailorMoon','sailor_moon','invdepth','https://github.com/chen7545/LPCVC2025_SailorMoon_Track3',
    ['models/SailorMoon/DepthAnythingV2/checkpoints/depth_anything_v2_SailorMoon_vits.pth'],gate='provenance/sailor.ready')
(R/'models.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')

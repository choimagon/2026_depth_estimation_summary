import json
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
target=Path(sys.argv[1])
models=['DA-V2-Small','DA-V2-Small-hypersim','Metric3D-V2-Small','Omnidata-v2']
sizes=[(320,240),(640,360),(640,480),(960,540),(1280,720),(1920,1080),(3840,2160)]
with tarfile.open(root/'sample.tar') as archive:
    expected_ids=[r['id'] for r in json.load(archive.extractfile('inputs/samples.json'))['ETH3D'][1:]]
groups=defaultdict(list)
for line in (root/'camera_results.jsonl').read_text().splitlines():
    rec=json.loads(line)
    assert rec['model'] in models and (rec['w'],rec['h']) in sizes
    groups[rec['model'],rec['w'],rec['h']].append((rec['id'],rec['ms']))
assert len(groups)==len(models)*len(sizes)
for records in groups.values():
    assert [key for key,_ in records]==expected_ids and all(0<t<1e6 for _,t in records)

head=['| 카메라 입력 (가로 × 세로) | Depth Anything V2 Small | V2 Small Hypersim | Metric3D v2 Small | Omnidata v2 |','|---|---:|---:|---:|---:|']
def table(fps):
    rows=head.copy()
    for w,h in sizes:
        values=[statistics.mean(t for _,t in groups[m,w,h]) for m in models]
        cells=[f'{1000/t:.2f}' if fps else f'{t:,.1f}' for t in values]
        rows.append('| '+ ' | '.join([f'{w} × {h}']+cells)+' |')
    return rows
sec=['## 카메라 입력 해상도별 FPS','',
     '같은 ETH3D 장면 5장을 카메라 입력 해상도만 바꿔 Jetson Nano에서 처리했다. 아래 수치는 배치 크기 1에서 전처리, GPU 추론, 모델별 후처리, CPU 결과 반환까지 포함한 FPS(장/초)다.','',
     *table(True),'','<details>','<summary>같은 실험의 평균 처리 시간(ms/장)</summary>','',*table(False),'','</details>','',
     '입력은 원본 이미지의 중앙을 목표 종횡비로 자른 뒤 리사이즈해 만들었고, 카메라 내부표정도 함께 변환했다. 4K는 가로 2,048픽셀 원본을 확대한 입력이다. 촬영, 파일 디코딩, 시험용 해상도 생성은 계측에서 제외했다. 해상도마다 같은 예열 이미지를 2회 처리한 뒤 5개 장면을 각각 한 번씩 측정했다. FPS는 1,000을 5장의 평균 처리 시간(ms)으로 나눈 값이다.','',
     '모델 내부의 입력 규칙은 모든 해상도에 동일하게 적용했다. Depth Anything V2 두 모델의 실제 네트워크 입력은 4∶3 영상에서 448 × 336, 16∶9 영상에서 448 × 252다. Metric3D는 588 × 336, Omnidata는 384 × 384로 처리했다(모두 가로 × 세로).','']
text=target.read_text()
assert '## 카메라 입력 해상도별 FPS' not in text and text.count('## 데이터셋별 속도')==1
updated=text.replace('## 데이터셋별 속도','\n'.join(sec)+'\n## 데이터셋별 속도',1)
updated=updated.replace('프레임 ID, 개별 처리 시간, 체크포인트별 측정 상태는 [원본 실측 엑셀]', '데이터셋별 속도 실험의 프레임 ID, 개별 처리 시간, 체크포인트별 측정 상태는 [원본 실측 엑셀]')
assert ';' not in updated and '；' not in updated
temp=target.with_suffix('.md.tmp')
temp.write_text(updated)
temp.replace(target)
assert target.read_text()==updated
print('\n'.join(table(True)))
print('\n'.join(table(False)))

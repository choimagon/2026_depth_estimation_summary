# 코드와 재현 자료

GPU 평가에는 기존 모델용과 경량 모델용 실행 루트를 따로 사용했다. 실험 당시의 폴더명은 각각 `depth_est_test`와 `depth_est_light_2025`다. 각 루트의 `scripts/bench.py`가 프레임 단위 추론·채점·시간 측정을 담당한다. `scripts/metrics.py`에는 유효 마스크, 정렬 및 경계 지표 계산식이 있다. 소스 버전과 수정 사항은 [모델별 리비전 및 패치 목록](gpu/source-revisions.json)에 기록했다.

| 자료 | 실행 파일 또는 위치 |
|---|---|
| 기존 모델 큐 | [run_queue.py](gpu/legacy/scripts/run_queue.py) |
| 신규 모델 큐 | [runner.py](gpu/lightweight/scripts/runner.py) |
| 신규 공식 소스 및 가중치 수집 | [fetch_repos.sh](gpu/lightweight/scripts/fetch_repos.sh), [fetch_weights.sh](gpu/lightweight/scripts/fetch_weights.sh) |
| GPU 평가 데이터 수집 | [fetch_benchmarks.py](gpu/legacy/data/fetch_benchmarks.py) |
| Nano 입력 및 각 프레임 역할 | [samples.json](../jetson-nano-4gb/inputs/samples.json) |
| Nano 경량 모델 실행 | [run.py](../jetson-nano-4gb/lightweight/run.py) |
| Nano 해상도별 비교 | [camera_bench.py](../jetson-nano-4gb/legacy/camera_bench.py) |
| Nano 보고서 집계 | [publish.py](../jetson-nano-4gb/tools/publish.py) |

## 결과 조회

저장소 루트에서 다음과 같이 실행하면 원시 DB의 모델·데이터셋별 행 수를 확인할 수 있다. 지표 비교에는 [CSV](../results/gpu/csv)의 유효·실패·미측정 장수를 함께 사용한다.

```sh
gzip -dc results/gpu/databases/lightweight-scores.sqlite3.gz > /tmp/lightweight-scores.sqlite3
sqlite3 -readonly /tmp/lightweight-scores.sqlite3 'SELECT model, dataset, COUNT(*) FROM frames GROUP BY model, dataset'
```

## 최종 Word 다시 만들기

Python의 python-docx와 Pillow 및 한글 폰트가 필요하다. 아래 명령은 저장소 루트에서 실행한다.

```sh
report_input=$(mktemp -d)
ln -s "$PWD/results/gpu/csv" "$report_input/CSV"
ln -s "$PWD/results/gpu/scenes" "$report_input/대표 장면"
ln -s "$PWD/results/gpu/summary.json" "$report_input/summary.json"
python3 code/gpu/lightweight/scripts/a4_names.py "$report_input" "$report_input/depth-comparison.docx" results/gpu/protocol/dataset-cameras.json
```

공개 사본의 장비 경로에는 홈 디렉터리 표기를 사용했다. [가중치와 출처를 담은 모델 목록](gpu/lightweight/scripts/models.json)과 [Nano에서 쓴 원본·변환 파일의 SHA-256](../jetson-nano-4gb/checkpoints.sha256)을 제공한다. 공식 모델 가중치와 런타임 설치 패키지는 각 원 배포처에서 받는다.

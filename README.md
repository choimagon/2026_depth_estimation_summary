# 단안 깊이 추정 모델 통합 비교

[최종 Word](reports/depth-comparison.docx) · [인쇄용 A4 PDF](reports/depth-comparison.pdf) · [데이터셋별 CSV](results/gpu/csv) · [프레임별 결과 DB](results/gpu/databases) · [Jetson Nano 4 GB 실험](jetson-nano-4gb/README.md)

실내 4개 · 실외 4개  |  4,689장  |  데이터셋당 87개 설정

기존 본평가 실행 38개, 예비 전용 25개, CPU 진단 전용 9개와 신규 15개 설정을 통합했다. 프레임 목록, 결과 DB 및 보존된 실행 로그를 대조했다.

### 실행 장비와 환경

AMD Ryzen 5 5600 6-Core Processor · 6코어/12스레드 · 물리 메모리 15.50 GiB(OS 기록)

NVIDIA GeForce GTX 1660 SUPER · VRAM 6,144 MiB · NVIDIA 드라이버 595.99.02

Ubuntu 22.04.5 LTS · Linux 6.8.0-149-generic · Python 3.11.15 · PyTorch 2.7.1+cu118 · CUDA 11.8

기존 Laina-NYU·DeepFactors는 TensorFlow 2.14.1 및 빌드 CUDA 11.8 경로를 사용했다.

### 실행·가중치 참조

신규 루트 ~/depth_est_light_2025 · gpu-env/bin/python -u scripts/runner.py

기존 루트 ~/depth_est_test · gpu-env/bin/python -u scripts/run_queue.py

두 루트 공통 scripts/bench.py, scripts/adapters.py, scripts/metrics.py, results/scores.sqlite3. 기존 예비 기록은 results/probes.sqlite3. 신규 대조 자료는 results/legacy-snapshot/census.json.

동봉 CSV 8개의 DB 실행 ID로 발표 연도·입력 형태·크기·정밀도·코드 경로·공식 가중치 파일·실행 로그·학습 출처를 찾을 수 있다. 원시 실행 ID는 CSV에 있다. 모델명 클릭 시 공식 GitHub를 연다.

### 평가지표와 표 읽는 법

**평가 대상과 집계**  단일 RGB 한 장을 입력한다. GT는 카메라 광축 방향으로 잰 정답 깊이(m)다. 예측을 GT 크기에 맞춘 뒤 유한한 양수 GT 픽셀에서 채점한다. 깊이 정확도 네 지표는 각 프레임에서 먼저 계산하고, 채점에 성공한 프레임에 같은 가중치를 주어 평균한다. TUM RGB-D는 촬영 시각 차가 20 ms 미만인 RGB·깊이 쌍을 일대일로 연결했다.

**절대 깊이와 정렬 후 깊이**  절대 열은 미터를 출력하는 모델의 예측을 그대로 채점한다. 정렬 후 열은 프레임마다 예측 역깊이의 배율(0 이상)과 절편을 GT 역깊이에 최소제곱으로 맞춘 뒤 깊이로 환산한다. 이때 정렬 깊이의 상한은 그 프레임의 최대 GT 깊이다. 정렬 후 점수는 실제 거리의 배율이 달라도 장면의 앞뒤와 깊이 변화가 얼마나 잘 복원되는지 보여준다.

**AR ↓  ·  AbsRel (%)**  픽셀마다 절대 오차를 정답 깊이로 나눈 뒤 평균해 백분율로 표시한다. 예를 들어 2 m를 2.2 m로 예측하면 그 픽셀의 오차는 10%다. 같은 0.2 m 오차라도 가까운 물체에서 더 크게 반영된다.

**R ↓  ·  RMSE (m)**  픽셀 오차를 제곱해 평균한 뒤 제곱근을 취한다. 일부 영역에서 거리를 크게 빗나간 모델은 이 값이 특히 커진다.

**M ↓  ·  MAE (m)**  픽셀별 절대 오차를 평균한다. 예를 들어 절대 깊이 열의 M이 0.30 m라면 평균적으로 정답과 30 cm 차이가 난다.

**δ ↑  ·  δ1 (%)**  예측과 정답 중 큰 값을 작은 값으로 나눈 비율이 1.25 미만인 픽셀의 비율이다. 정답이 2 m이면 1.6 m 초과, 2.5 m 미만을 정답으로 센다. 양수가 아닌 예측은 기준을 통과하지 못한다.

**F1 ↑  ·  경계 일치도 (%)**  상하·좌우로 이웃한 두 유효 픽셀의 깊이비가 1.10 이상이면 경계로 잡는다. 정렬한 예측과 GT의 경계를 7×7 타원 범위에서 매칭한다. 예측 경계 중 GT와 맞은 비율(정밀도)과 GT 경계 중 찾아낸 비율(재현율)을 전체 평가 프레임의 경계 개수로 계산한 뒤 조화평균한다.

**과 ↓  ·  경계 오검출 (‰)**  경계 평가는 유효 인접 쌍이 1,000개 이상인 프레임만 사용한다. 이들에 GT 경계가 하나도 없으면 F1 대신 유효 인접 쌍 1,000개당 잘못 예측한 경계 픽셀 수를 표시한다. 0이면 해당 영역에 가짜 경계가 없었다는 뜻이다.

**ms ↓  ·  FPS ↑**  배치 1에서 GPU를 동기화하고 전처리·전송·추론·후처리·CPU 반환까지 잰다. 파일 읽기와 채점은 시간에서 제외한다. ms는 성공한 프레임의 평균 장당 시간이고 FPS는 1,000 ÷ 평균 ms다. 50 ms/장이면 20 FPS다. 본평가는 별도 워밍업 없이 첫 성공 프레임도 포함한다.

**표를 비교할 때**  유/실/미는 채점 성공·실패·미측정 장수다. 성공 장수가 다르면 점수의 비교 대상도 달라진다. 회색 행은 해당 데이터셋을 학습에 사용한 모델이고, 대시(–)는 해당 없음 또는 미측정이다. 괄호에는 입력 크기·정밀도·예비 여부 등 설정 차이를 적었다. 이전 규약과 예비 결과는 별도 참고값이다.

### 실행 결과와 비교 시 유의점

신규 14개 설정을 실제 CUDA에서 실행했다. 13개는 각각 4,689장 전부를 채점했고, Depth Pro 2-S는 유효 GT 영역에서 비유한 출력이 발생해 3,391장을 채점했다. MG-Mono는 저자 공유 오류 117로 가중치를 확보하지 못했다.

FD-Depth NYU는 공개 인코더의 커널 설정과 NYU 디코더로 가중치를 엄격히 로드했다. Delta는 공통 평가 시야를 유지하도록 전체 RGB를 384×384로 맞췄다. 대표 그림의 예측은 GT 기준 역깊이 정렬을 적용했다. 제공한 대표 장면 폴더에는 189개 원본 비교 그림이 있다.

데이터 출처  [MoGe 평가 배포](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation)  ·  [TUM RGB-D 원본](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

## 1. NYUv2 (실내)

[데이터셋 전체 CSV](results/gpu/csv/NYUv2.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/NYUv2)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/NYUv2/1.jpg) | ![GT [m]](reports/figures/NYUv2/2.jpg) | ![DA-V2-Small](reports/figures/NYUv2/3.jpg) | ![Metric3D-V2-S](reports/figures/NYUv2/4.jpg) | ![ZipDepth](reports/figures/NYUv2/5.jpg) | ![DepthART-S](reports/figures/NYUv2/6.jpg) |

- 가구가 놓인 실내. Kinect RGB-D. 배포 GT 상한 5 m.  배포 RGB 624×464px(W×H), 평가 654장.  [원본](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

- 대표 프레임 01293. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | 과 ↓ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) (학습) | 654/0/0 | 17.469 | 0.490 | 0.411 | 78.777 | 7.093 | 0.247 | 0.177 | 95.606 | 0.197 | 128.705 | 7.770 |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비) (학습) | 2/0/652 | 27.368 | 0.656 | 0.607 | 56.336 | 5.617 | 0.161 | 0.123 | 99.841 | 0.029 | 189.414 | 5.279 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 654/0/0 | – | – | – | – | 5.577 | 0.199 | 0.139 | 97.233 | 0.111 | 125.677 | 7.957 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | – | – | – | – | 5.122 | 0.192 | 0.130 | 97.919 | 0.544 | 63.802 | 15.673 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/652 | – | – | – | – | 2.399 | 0.075 | 0.056 | 99.929 | 0.160 | 432.797 | 2.311 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | 37.310 | 0.966 | 0.889 | 28.650 | 5.966 | 0.215 | 0.151 | 97.153 | 0.530 | 64.603 | 15.479 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/652 | 43.075 | 1.021 | 1.014 | 1.586 | 2.481 | 0.078 | 0.056 | 99.896 | 0.153 | 405.381 | 2.467 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | 395.834 | 10.771 | 9.805 | 0.002 | 10.789 | 0.334 | 0.260 | 88.166 | 0.202 | 63.903 | 15.649 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/652 | 373.555 | 8.843 | 8.570 | 0.000 | 6.811 | 0.197 | 0.160 | 99.023 | 0.067 | 418.800 | 2.388 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | – | – | – | – | 4.849 | 0.183 | 0.124 | 98.049 | 0.596 | 183.984 | 5.435 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | 36.314 | 0.949 | 0.874 | 27.947 | 5.434 | 0.199 | 0.137 | 97.595 | 0.649 | 183.579 | 5.447 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 654/0/0 | 477.482 | 13.292 | 12.011 | 0.003 | 9.426 | 0.297 | 0.229 | 91.710 | 0.199 | 183.690 | 5.444 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 654/0/0 | – | – | – | – | 5.633 | 0.205 | 0.141 | 97.379 | 0.487 | 119.815 | 8.346 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 654/0/0 | – | – | – | – | 5.551 | 0.229 | 0.142 | 97.332 | 0.590 | 185.219 | 5.399 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비) | 5/0/649 | – | – | – | – | 4.297 | 0.157 | 0.103 | 98.760 | 0.363 | 731.759 | 1.367 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 654/0/0 | 38.767 | 0.978 | 0.906 | 29.108 | 6.650 | 0.233 | 0.165 | 96.178 | 0.439 | 120.275 | 8.314 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 654/0/0 | 38.767 | 0.978 | 0.906 | 29.108 | 9.625 | 10.956 | 0.249 | 95.870 | 0.474 | 120.024 | 8.332 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 654/0/0 | 344.160 | 9.446 | 8.563 | 0.002 | 11.451 | 0.358 | 0.275 | 86.501 | 0.280 | 120.785 | 8.279 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 654/0/0 | – | – | – | – | 6.914 | 0.242 | 0.170 | 95.104 | 0.261 | 82.063 | 12.186 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 654/0/0 | 6.941 | 0.242 | 0.174 | 96.679 | 4.141 | 0.168 | 0.105 | 98.256 | 0.678 | 818.812 | 1.221 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 654/0/0 | 23.735 | 0.758 | 0.624 | 50.887 | 15.188 | 0.489 | 0.376 | 76.908 | 0.173 | 18.864 | 53.010 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 654/0/0 | 18.306 | 0.564 | 0.453 | 67.701 | 11.725 | 0.394 | 0.294 | 85.738 | 0.181 | 39.761 | 25.150 |
| [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비) | 2/0/652 | 174.513 | 4.932 | 3.606 | 13.825 | 15.493 | 0.396 | 0.330 | 74.784 | 0.000 | 78.164 | 12.794 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) (학습) | 654/0/0 | 12.816 | 0.401 | 0.300 | 84.187 | 9.164 | 0.311 | 0.226 | 91.578 | 0.043 | 33.827 | 29.562 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 654/0/0 | 8.431 | 0.272 | 0.198 | 94.544 | 4.936 | 0.190 | 0.123 | 97.496 | 0.617 | 157.551 | 6.347 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/652 | 11.719 | 0.285 | 0.273 | 99.330 | 2.296 | 0.078 | 0.054 | 99.924 | 0.131 | 1113.060 | 0.898 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 654/0/0 | 100.325 | 2.657 | 2.533 | 0.042 | 27.012 | 0.798 | 0.658 | 48.512 | 0.112 | 233.815 | 4.277 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 654/0/0 | 17.435 | 0.595 | 0.447 | 73.603 | 26.581 | 0.788 | 0.649 | 49.218 | 1.434 | 4453.003 | 0.225 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 654/0/0 | 30.147 | 0.874 | 0.797 | 12.599 | 11.846 | 0.394 | 0.302 | 81.958 | 0.461 | 336.062 | 2.976 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약) | 654/0/0 | 30.147 | 0.874 | 0.797 | 12.599 | 12.828 | 7.019 | 0.334 | 81.827 | 0.474 | 336.093 | 2.975 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 654/0/0 | – | – | – | – | 7.064 | 0.250 | 0.177 | 95.226 | 0.250 | 95.950 | 10.422 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 654/0/0 | 9.908 | 0.304 | 0.243 | 91.501 | 4.132 | 0.168 | 0.105 | 98.131 | 0.543 | 811.726 | 1.232 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 654/0/0 | 8.349 | 0.267 | 0.206 | 95.019 | 3.685 | 0.157 | 0.094 | 98.309 | 0.618 | 1845.702 | 0.542 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 654/0/0 | 8.019 | 0.258 | 0.197 | 95.555 | 3.663 | 0.156 | 0.094 | 98.276 | 0.615 | 1936.010 | 0.517 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4) | 103/0/551 | 12.062 | 0.336 | 0.261 | 87.215 | 5.086 | 0.186 | 0.119 | 97.231 | 0.500 | 898.787 | 1.113 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 654/0/0 | 12.458 | 0.369 | 0.308 | 84.384 | 4.918 | 0.191 | 0.124 | 97.578 | 0.492 | 484.676 | 2.063 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 654/0/0 | – | – | – | – | 3.674 | 0.156 | 0.093 | 98.301 | 0.750 | 1786.552 | 0.560 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 654/0/0 | – | – | – | – | 7.975 | 0.273 | 0.199 | 91.296 | 0.429 | 82.277 | 12.154 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 654/0/0 | 6.846 | 0.231 | 0.165 | 96.534 | 4.582 | 0.176 | 0.116 | 98.024 | 0.147 | 1054.995 | 0.948 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 654/0/0 | 12.014 | 0.333 | 0.278 | 89.682 | 3.943 | 0.161 | 0.100 | 98.283 | 0.476 | 906.480 | 1.103 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 654/0/0 | 9.160 | 0.277 | 0.216 | 94.551 | 3.577 | 0.152 | 0.091 | 98.463 | 0.584 | 2395.828 | 0.417 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 654/0/0 | 13.222 | 0.358 | 0.303 | 87.108 | 4.584 | 0.178 | 0.115 | 97.873 | 0.351 | 333.073 | 3.002 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 654/0/0 | 34.126 | 0.932 | 0.869 | 22.716 | 7.383 | 0.250 | 0.181 | 94.871 | 0.458 | 655.053 | 1.527 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 654/0/0 | 12.439 | 0.363 | 0.299 | 90.239 | 5.332 | 0.198 | 0.135 | 97.411 | 0.266 | 645.480 | 1.549 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 654/0/0 | 11.913 | 0.350 | 0.284 | 90.682 | 5.392 | 0.200 | 0.136 | 97.490 | 0.249 | 660.018 | 1.515 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) (학습) | 654/0/0 | 17.846 | 0.505 | 0.395 | 75.510 | 10.917 | 0.358 | 0.267 | 88.044 | 0.030 | 11.469 | 87.192 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 654/0/0 | 401.211 | 10.481 | 9.092 | 0.455 | 20.295 | 0.617 | 0.491 | 63.773 | 0.004 | 12.242 | 81.686 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 632/22/0 | 19.453 | 0.726 | 0.494 | 72.837 | 6.082 | 0.220 | 0.152 | 96.678 | 0.564 | 74.172 | 13.482 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 654/0/0 | – | – | – | – | 7.661 | 0.262 | 0.192 | 94.968 | 0.183 | 8.403 | 119.007 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 654/0/0 | – | – | – | – | 17.741 | 0.535 | 0.425 | 69.809 | 0.005 | 14.684 | 68.101 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 654/0/0 | – | – | – | – | 16.948 | 0.519 | 0.407 | 72.166 | 0.030 | 14.967 | 66.815 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 654/0/0 | – | – | – | – | 5.441 | 0.204 | 0.136 | 97.341 | 0.594 | 19.734 | 50.674 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) (학습) | 654/0/0 | 9.693 | 0.299 | 0.226 | 91.764 | 6.171 | 0.217 | 0.149 | 96.611 | 3.770 | 64.812 | 15.429 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 654/0/0 | 328.256 | 8.966 | 8.136 | 0.041 | 9.188 | 0.312 | 0.227 | 91.705 | 1.444 | 55.997 | 17.858 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 654/0/0 | – | – | – | – | 7.388 | 0.257 | 0.183 | 94.790 | 0.337 | 11.466 | 87.217 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 654/0/0 | – | – | – | – | 5.300 | 0.196 | 0.133 | 97.627 | 0.645 | 99.712 | 10.029 |
| [Delta](https://github.com/GitGud-f/Delta) | 654/0/0 | – | – | – | – | 15.689 | 0.489 | 0.381 | 76.100 | 0.439 | 19.394 | 51.561 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 654/0/0 | 13.175 | 0.359 | 0.301 | 86.524 | 4.595 | 0.178 | 0.115 | 97.850 | 0.454 | 724.875 | 1.380 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 654/0/0 | – | – | – | – | 6.421 | 0.227 | 0.160 | 96.467 | 0.430 | 28.603 | 34.962 |

**수치 없는 설정 28개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 2장) (학습)
- [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 2. iBims-1 (실내)

[데이터셋 전체 CSV](results/gpu/csv/iBims-1.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/iBims-1)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/iBims-1/1.jpg) | ![GT [m]](reports/figures/iBims-1/2.jpg) | ![DA-V2-Small](reports/figures/iBims-1/3.jpg) | ![Metric3D-V2-S](reports/figures/iBims-1/4.jpg) | ![ZipDepth](reports/figures/iBims-1/5.jpg) | ![DepthART-S](reports/figures/iBims-1/6.jpg) |

- 실내 공간. RGB 영상에 지상 레이저 스캔을 정합했다.  배포 RGB 640×480px(W×H), 평가 100장.  [원본](https://www.asg.ed.tum.de/photogrammetrie/ibims1/)

- 대표 프레임 corridor_03. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | F1 ↑ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 100/0/0 | 18.984 | 0.913 | 0.697 | 67.746 | 9.858 | 0.563 | 0.363 | 89.940 | 14.191 | 128.891 | 7.758 |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비) | 2/0/98 | 23.262 | 2.765 | 1.408 | 33.139 | 7.321 | 2.177 | 0.557 | 94.573 | 0.000 | 127.510 | 7.843 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 100/0/0 | – | – | – | – | 5.381 | 0.376 | 0.211 | 96.252 | 27.678 | 137.857 | 7.254 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | – | – | – | – | 4.798 | 0.324 | 0.182 | 97.492 | 54.906 | 64.115 | 15.597 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/98 | – | – | – | – | 6.180 | 1.286 | 0.427 | 98.288 | 46.722 | 315.652 | 3.168 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | 30.788 | 0.950 | 0.841 | 42.524 | 5.688 | 0.364 | 0.216 | 96.649 | 53.692 | 63.887 | 15.653 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/98 | 25.937 | 1.969 | 1.122 | 51.089 | 5.393 | 1.627 | 0.413 | 98.274 | 26.828 | 317.849 | 3.146 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | 309.654 | 9.256 | 8.549 | 0.062 | 9.946 | 0.509 | 0.340 | 89.579 | 24.977 | 63.975 | 15.631 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/98 | 177.127 | 9.843 | 8.504 | 0.436 | 9.410 | 1.902 | 0.642 | 90.737 | 21.354 | 318.069 | 3.144 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | – | – | – | – | 4.375 | 0.306 | 0.172 | 97.907 | 57.860 | 184.211 | 5.429 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | 29.948 | 0.937 | 0.841 | 43.057 | 4.782 | 0.327 | 0.184 | 97.439 | 57.296 | 183.848 | 5.439 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 100/0/0 | 383.960 | 12.081 | 11.014 | 0.021 | 8.313 | 0.439 | 0.287 | 92.607 | 30.036 | 184.191 | 5.429 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 100/0/0 | – | – | – | – | 5.683 | 0.367 | 0.216 | 96.173 | 51.447 | 119.707 | 8.354 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 100/0/0 | – | – | – | – | 11141.407 | 2668.272 | 711.962 | 96.535 | 58.869 | 181.824 | 5.500 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 100/0/0 | 33.393 | 1.025 | 0.900 | 39.422 | 6.580 | 0.400 | 0.246 | 95.364 | 49.108 | 120.089 | 8.327 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 100/0/0 | 33.393 | 1.025 | 0.900 | 39.422 | 3258.688 | 1468.147 | 215.797 | 95.072 | 48.987 | 120.180 | 8.321 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 100/0/0 | 275.377 | 8.098 | 7.533 | 0.228 | 11.050 | 0.557 | 0.373 | 87.311 | 25.739 | 120.715 | 8.284 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 100/0/0 | – | – | – | – | 7.000 | 0.428 | 0.254 | 94.283 | 28.781 | 81.463 | 12.275 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 100/0/0 | 7.789 | 0.348 | 0.242 | 95.256 | 3.658 | 0.289 | 0.145 | 98.169 | 60.950 | 818.084 | 1.222 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 100/0/0 | 31.700 | 1.625 | 1.289 | 37.300 | 18.716 | 0.988 | 0.705 | 69.582 | 1.853 | 13.084 | 76.428 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 100/0/0 | 26.440 | 1.351 | 1.055 | 47.952 | 13.338 | 0.758 | 0.511 | 81.659 | 1.874 | 22.770 | 43.918 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 100/0/0 | 24.520 | 1.155 | 0.915 | 53.776 | 12.179 | 0.658 | 0.437 | 84.862 | 1.041 | 34.130 | 29.300 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 100/0/0 | 13.033 | 0.562 | 0.417 | 83.193 | 5.818 | 0.377 | 0.218 | 94.948 | 25.326 | 158.201 | 6.321 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/98 | 4.467 | 0.928 | 0.276 | 99.288 | 2.250 | 0.754 | 0.165 | 99.378 | 28.627 | 1021.730 | 0.979 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 100/0/0 | 98.450 | 3.451 | 3.197 | 0.080 | 27.820 | 1.294 | 0.985 | 50.446 | 0.726 | 233.499 | 4.283 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 100/0/0 | 11.316 | 0.482 | 0.374 | 89.991 | 20.403 | 1.007 | 0.744 | 64.738 | 22.551 | 4452.618 | 0.225 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 100/0/0 | 22.008 | 0.987 | 0.804 | 43.074 | 12.568 | 0.673 | 0.463 | 82.200 | 24.683 | 335.779 | 2.978 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약) | 100/0/0 | 22.008 | 0.987 | 0.804 | 43.074 | 1455.441 | 1851.389 | 277.191 | 82.135 | 24.964 | 335.915 | 2.977 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 100/0/0 | – | – | – | – | 8.065 | 0.474 | 0.295 | 93.091 | 22.668 | 95.785 | 10.440 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 100/0/0 | 13.971 | 0.557 | 0.454 | 76.532 | 3.797 | 0.287 | 0.149 | 98.140 | 59.931 | 811.460 | 1.232 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 100/0/0 | 12.051 | 0.480 | 0.392 | 86.637 | 2.918 | 0.262 | 0.126 | 98.664 | 65.373 | 1845.854 | 0.542 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 100/0/0 | 12.438 | 0.511 | 0.424 | 83.579 | 2.944 | 0.260 | 0.126 | 98.584 | 63.483 | 1935.776 | 0.517 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 100/0/0 | 15.738 | 0.622 | 0.517 | 73.992 | 4.725 | 0.325 | 0.182 | 97.167 | 52.481 | 484.462 | 2.064 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 100/0/0 | – | – | – | – | 3.169 | 0.298 | 0.138 | 98.248 | 63.637 | 1788.017 | 0.559 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 100/0/0 | – | – | – | – | 7.221 | 0.454 | 0.289 | 93.113 | 53.012 | 82.237 | 12.160 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 100/0/0 | 11.738 | 0.569 | 0.428 | 85.738 | 5.457 | 0.372 | 0.211 | 96.437 | 17.118 | 1056.849 | 0.946 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 100/0/0 | 12.405 | 0.472 | 0.372 | 85.858 | 3.744 | 0.301 | 0.152 | 97.655 | 58.510 | 995.306 | 1.005 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 100/0/0 | 8.514 | 0.362 | 0.264 | 93.289 | 3.198 | 0.285 | 0.134 | 98.152 | 66.322 | 2597.460 | 0.385 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 100/0/0 | 13.641 | 0.522 | 0.415 | 80.167 | 4.513 | 0.330 | 0.178 | 97.064 | 49.419 | 365.752 | 2.734 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 100/0/0 | 42.068 | 1.706 | 1.536 | 14.568 | 7.626 | 0.440 | 0.272 | 93.615 | 21.372 | 654.917 | 1.527 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 100/0/0 | 15.462 | 0.756 | 0.586 | 74.996 | 6.051 | 0.397 | 0.231 | 95.983 | 27.295 | 645.357 | 1.550 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 100/0/0 | 16.761 | 0.800 | 0.627 | 71.743 | 6.418 | 0.406 | 0.241 | 95.593 | 25.144 | 659.968 | 1.515 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 100/0/0 | 25.345 | 1.160 | 0.904 | 56.418 | 14.092 | 0.720 | 0.502 | 80.193 | 2.279 | 11.914 | 83.936 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 100/0/0 | 275.299 | 7.336 | 6.451 | 4.243 | 20.402 | 0.984 | 0.708 | 64.926 | 0.134 | 12.376 | 80.803 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 99/1/0 | 22.769 | 0.782 | 0.644 | 70.262 | 5.367 | 0.367 | 0.212 | 96.801 | 59.977 | 76.500 | 13.072 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 100/0/0 | – | – | – | – | 7.776 | 0.459 | 0.285 | 93.421 | 28.916 | 8.360 | 119.613 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 100/0/0 | – | – | – | – | 18.709 | 0.906 | 0.649 | 68.612 | 0.194 | 11.905 | 83.999 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 100/0/0 | – | – | – | – | 19.162 | 0.920 | 0.661 | 67.648 | 1.487 | 12.158 | 82.249 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 100/0/0 | – | – | – | – | 5.629 | 0.390 | 0.217 | 96.576 | 46.773 | 19.275 | 51.881 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 100/0/0 | 16.899 | 0.807 | 0.625 | 69.571 | 7.736 | 0.464 | 0.281 | 93.670 | 19.493 | 64.370 | 15.535 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 100/0/0 | 280.322 | 8.949 | 7.903 | 0.484 | 10.322 | 0.590 | 0.379 | 88.916 | 13.608 | 55.459 | 18.031 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 100/0/0 | – | – | – | – | 7.790 | 0.474 | 0.286 | 93.234 | 30.559 | 11.429 | 87.496 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 100/0/0 | – | – | – | – | 4.767 | 0.330 | 0.180 | 97.002 | 67.989 | 99.008 | 10.100 |
| [Delta](https://github.com/GitGud-f/Delta) | 100/0/0 | – | – | – | – | 16.518 | 0.794 | 0.566 | 73.661 | 6.866 | 19.429 | 51.470 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 100/0/0 | 11.758 | 0.481 | 0.375 | 87.368 | 4.420 | 0.332 | 0.179 | 97.235 | 61.756 | 726.238 | 1.377 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 100/0/0 | – | – | – | – | 6.325 | 0.373 | 0.232 | 96.134 | 49.307 | 28.194 | 35.468 |

**수치 없는 설정 31개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 2장)
- [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 3. HAMMER (실내)

[데이터셋 전체 CSV](results/gpu/csv/HAMMER.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/HAMMER)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/HAMMER/1.jpg) | ![GT [m]](reports/figures/HAMMER/2.jpg) | ![DA-V2-Small](reports/figures/HAMMER/3.jpg) | ![Metric3D-V2-S](reports/figures/HAMMER/4.jpg) | ![ZipDepth](reports/figures/HAMMER/5.jpg) | ![DepthART-S](reports/figures/HAMMER/6.jpg) |

- 실내 이동 촬영. 다중 센서 장비의 RGB와 정합 깊이.  배포 RGB 1856×832px(W×H), 평가 775장.  [원본](https://www.campar.in.tum.de/Chair/ProjectHammer)

- 대표 프레임 scene9_traj2_1/000230. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | F1 ↑ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 775/0/0 | 76.857 | 0.544 | 0.523 | 8.228 | 11.583 | 0.120 | 0.091 | 86.055 | 0.301 | 107.430 | 9.308 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 775/0/0 | – | – | – | – | 7.358 | 0.078 | 0.059 | 96.473 | 6.370 | 232.744 | 4.297 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | – | – | – | – | 9.136 | 0.091 | 0.072 | 91.870 | 12.615 | 59.535 | 16.797 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | – | – | – | – | 2.946 | 0.030 | 0.022 | 99.902 | 4.966 | 205.826 | 4.858 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | 136.669 | 1.004 | 0.973 | 8.650 | 8.877 | 0.093 | 0.072 | 91.588 | 7.677 | 65.346 | 15.303 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | 155.718 | 1.162 | 1.147 | 0.000 | 4.376 | 0.045 | 0.034 | 99.879 | 0.000 | 206.966 | 4.832 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | 801.176 | 5.968 | 5.801 | 0.000 | 15.888 | 0.162 | 0.131 | 72.925 | 1.186 | 65.931 | 15.167 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | 1513.498 | 11.828 | 11.425 | 0.000 | 4.861 | 0.050 | 0.038 | 99.454 | 0.000 | 207.076 | 4.829 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | – | – | – | – | 7.800 | 0.080 | 0.062 | 95.335 | 13.774 | 125.690 | 7.956 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | – | – | – | – | 2.427 | 0.025 | 0.018 | 99.916 | 0.000 | 645.849 | 1.548 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | 115.267 | 0.875 | 0.837 | 4.165 | 7.859 | 0.084 | 0.064 | 94.297 | 7.871 | 126.506 | 7.905 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | 77.775 | 0.578 | 0.571 | 0.000 | 3.415 | 0.037 | 0.027 | 99.908 | 0.000 | 645.839 | 1.548 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 775/0/0 | 1110.424 | 8.991 | 8.455 | 0.000 | 11.144 | 0.117 | 0.093 | 86.787 | 1.678 | 126.232 | 7.922 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/773 | 1691.703 | 13.607 | 12.951 | 0.000 | 4.854 | 0.053 | 0.039 | 99.917 | 0.000 | 645.701 | 1.549 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 775/0/0 | – | – | – | – | 9.367 | 0.093 | 0.073 | 92.084 | 11.266 | 82.490 | 12.123 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 775/0/0 | – | – | – | – | 6.536 | 0.068 | 0.052 | 97.810 | 37.931 | 325.721 | 3.070 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 775/0/0 | 179.441 | 1.349 | 1.307 | 1.612 | 8.527 | 0.088 | 0.068 | 93.503 | 7.697 | 87.436 | 11.437 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 775/0/0 | 179.441 | 1.349 | 1.307 | 1.612 | 8.542 | 0.089 | 0.068 | 93.475 | 7.701 | 86.791 | 11.522 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 775/0/0 | 668.772 | 4.964 | 4.813 | 0.000 | 15.283 | 0.158 | 0.128 | 75.297 | 1.191 | 85.459 | 11.701 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 775/0/0 | – | – | – | – | 6.869 | 0.079 | 0.057 | 94.419 | 3.174 | 64.252 | 15.564 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 775/0/0 | 17.879 | 0.134 | 0.122 | 77.281 | 4.161 | 0.048 | 0.034 | 99.194 | 17.309 | 529.528 | 1.888 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 775/0/0 | 101.251 | 0.720 | 0.687 | 7.120 | 15.608 | 0.160 | 0.128 | 73.985 | 0.013 | 20.856 | 47.948 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 775/0/0 | 80.938 | 0.587 | 0.548 | 14.650 | 16.453 | 0.166 | 0.135 | 71.586 | 0.013 | 29.938 | 33.403 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 775/0/0 | 72.749 | 0.540 | 0.493 | 18.914 | 13.739 | 0.140 | 0.109 | 80.923 | 0.001 | 48.195 | 20.749 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 775/0/0 | 179.532 | 1.601 | 1.214 | 1.302 | 10.090 | 0.098 | 0.076 | 89.725 | 3.753 | 161.283 | 6.200 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/773 | 100.504 | 0.771 | 0.751 | 0.000 | 3.248 | 0.036 | 0.024 | 99.419 | 0.000 | 1026.068 | 0.975 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 775/0/0 | 178.667 | 1.926 | 0.971 | 30.505 | 16.364 | 0.164 | 0.132 | 72.052 | 1.371 | 238.011 | 4.201 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 775/0/0 | 19.114 | 0.148 | 0.133 | 72.707 | 7.480 | 0.081 | 0.062 | 94.547 | 12.282 | 4456.276 | 0.224 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 775/0/0 | 29.034 | 0.215 | 0.200 | 61.318 | 4.989 | 0.058 | 0.040 | 98.192 | 15.473 | 337.253 | 2.965 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약) | 732/0/43 | 29.313 | 0.216 | 0.201 | 61.814 | 5.097 | 0.062 | 0.041 | 97.888 | 14.923 | 336.793 | 2.969 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 775/0/0 | – | – | – | – | 12.463 | 0.125 | 0.101 | 83.579 | 2.602 | 107.586 | 9.295 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 775/0/0 | 20.873 | 0.170 | 0.159 | 59.101 | 3.389 | 0.041 | 0.028 | 99.373 | 21.765 | 829.283 | 1.206 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 775/0/0 | 26.391 | 0.206 | 0.191 | 72.723 | 2.984 | 0.038 | 0.024 | 99.368 | 25.088 | 1887.210 | 0.530 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 775/0/0 | 24.140 | 0.190 | 0.178 | 70.831 | 2.880 | 0.036 | 0.023 | 99.420 | 21.919 | 1976.565 | 0.506 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 775/0/0 | 24.542 | 0.199 | 0.179 | 66.441 | 3.993 | 0.047 | 0.032 | 99.108 | 18.754 | 485.661 | 2.059 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 775/0/0 | – | – | – | – | 3.252 | 0.045 | 0.026 | 98.548 | 30.461 | 1799.508 | 0.556 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 775/0/0 | – | – | – | – | 6.878 | 0.077 | 0.056 | 95.962 | 23.843 | 83.457 | 11.982 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 775/0/0 | 55.493 | 0.423 | 0.395 | 37.291 | 6.457 | 0.069 | 0.050 | 96.312 | 0.002 | 1058.650 | 0.945 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 775/0/0 | 55.583 | 0.399 | 0.387 | 32.127 | 3.027 | 0.038 | 0.025 | 99.401 | 40.446 | 1001.358 | 0.999 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 775/0/0 | 44.662 | 0.324 | 0.313 | 39.553 | 2.443 | 0.032 | 0.020 | 99.532 | 42.981 | 2600.811 | 0.384 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 775/0/0 | 79.333 | 0.606 | 0.580 | 28.806 | 3.891 | 0.047 | 0.032 | 98.885 | 21.211 | 369.524 | 2.706 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 775/0/0 | 91.788 | 0.844 | 0.710 | 8.261 | 9.051 | 0.100 | 0.078 | 90.896 | 1.583 | 1282.472 | 0.780 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 775/0/0 | 87.818 | 0.646 | 0.624 | 4.727 | 7.121 | 0.074 | 0.057 | 96.519 | 6.169 | 1266.343 | 0.790 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 775/0/0 | 95.336 | 0.701 | 0.678 | 3.283 | 7.423 | 0.078 | 0.059 | 95.863 | 2.541 | 1285.301 | 0.778 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 775/0/0 | 105.890 | 0.779 | 0.723 | 11.761 | 17.393 | 0.176 | 0.142 | 67.809 | 0.055 | 26.500 | 37.736 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 775/0/0 | 1079.715 | 8.840 | 7.985 | 0.000 | 16.779 | 0.176 | 0.139 | 71.335 | 0.000 | 29.153 | 34.302 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 775/0/0 | 53.971 | 0.450 | 0.403 | 53.124 | 5.243 | 0.057 | 0.042 | 98.159 | 51.878 | 458.550 | 2.181 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 775/0/0 | – | – | – | – | 9.104 | 0.097 | 0.076 | 92.936 | 10.119 | 20.087 | 49.784 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 775/0/0 | – | – | – | – | 17.182 | 0.177 | 0.143 | 68.854 | 0.000 | 37.221 | 26.866 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 775/0/0 | – | – | – | – | 18.279 | 0.186 | 0.150 | 66.045 | 0.000 | 38.693 | 25.844 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 775/0/0 | – | – | – | – | 9.397 | 0.092 | 0.073 | 92.783 | 20.636 | 47.274 | 21.153 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 775/0/0 | 87.177 | 0.651 | 0.611 | 10.613 | 10.071 | 0.103 | 0.080 | 90.011 | 4.155 | 152.704 | 6.549 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 775/0/0 | 1271.967 | 10.312 | 9.679 | 0.000 | 11.625 | 0.125 | 0.094 | 85.856 | 1.550 | 123.813 | 8.077 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 775/0/0 | – | – | – | – | 11.799 | 0.115 | 0.091 | 85.703 | 10.684 | 31.359 | 31.889 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 775/0/0 | – | – | – | – | 7.778 | 0.081 | 0.064 | 95.338 | 46.969 | 212.906 | 4.697 |
| [Delta](https://github.com/GitGud-f/Delta) | 775/0/0 | – | – | – | – | 15.777 | 0.157 | 0.124 | 74.729 | 1.004 | 35.559 | 28.122 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 775/0/0 | 68.457 | 0.519 | 0.495 | 47.567 | 4.199 | 0.049 | 0.034 | 98.674 | 44.026 | 796.121 | 1.256 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 775/0/0 | – | – | – | – | 7.078 | 0.074 | 0.057 | 96.795 | 17.686 | 32.114 | 31.139 |

**수치 없는 설정 29개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비 실패 1장)
- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 1장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 4. TUM RGB-D (실내)

[데이터셋 전체 CSV](results/gpu/csv/TUM-fr3-walking_xyz.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/TUM-fr3-walking_xyz)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/TUM-fr3-walking_xyz/1.jpg) | ![GT [m]](reports/figures/TUM-fr3-walking_xyz/2.jpg) | ![DA-V2-Small](reports/figures/TUM-fr3-walking_xyz/3.jpg) | ![Metric3D-V2-S](reports/figures/TUM-fr3-walking_xyz/4.jpg) | ![ZipDepth](reports/figures/TUM-fr3-walking_xyz/5.jpg) | ![DepthART-S](reports/figures/TUM-fr3-walking_xyz/6.jpg) |

- 사람이 움직이는 실내 fr3/walking_xyz. Kinect RGB-D. 원본 RGB 859장·깊이 833장.  배포 RGB 640×480px(W×H), 평가 827장.  [원본](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

- 대표 프레임 1341846332.122051. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | F1 ↑ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 827/0/0 | 22.866 | 1.677 | 1.001 | 55.339 | 15.315 | 1.244 | 0.652 | 79.261 | 10.040 | 128.801 | 7.764 |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비) | 2/0/825 | 16.517 | 1.670 | 0.740 | 84.340 | 19.014 | 1.580 | 0.802 | 73.013 | 20.385 | 127.743 | 7.828 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 827/0/0 | – | – | – | – | 9.777 | 0.824 | 0.392 | 89.417 | 21.334 | 137.196 | 7.289 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | – | – | – | – | 14.440 | 0.878 | 0.449 | 87.328 | 33.819 | 63.658 | 15.709 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/825 | – | – | – | – | 16.613 | 0.883 | 0.468 | 87.978 | 53.692 | 314.790 | 3.177 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | 62.128 | 1.978 | 1.630 | 9.946 | 14.132 | 0.859 | 0.460 | 85.600 | 26.199 | 63.878 | 15.655 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/825 | 57.787 | 1.612 | 1.337 | 7.060 | 14.938 | 0.882 | 0.433 | 87.222 | 35.690 | 317.212 | 3.152 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | 333.905 | 9.447 | 8.602 | 0.392 | 21.925 | 1.347 | 0.785 | 60.331 | 10.053 | 63.675 | 15.705 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/825 | 409.436 | 11.078 | 10.218 | 0.000 | 27.207 | 1.575 | 0.890 | 48.817 | 12.870 | 318.021 | 3.144 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | – | – | – | – | 14.514 | 0.869 | 0.444 | 87.373 | 35.447 | 183.707 | 5.443 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | 60.492 | 2.071 | 1.654 | 6.069 | 14.781 | 0.812 | 0.439 | 87.912 | 31.540 | 183.326 | 5.455 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 827/0/0 | 369.080 | 11.039 | 9.805 | 0.046 | 19.628 | 1.155 | 0.663 | 65.386 | 12.226 | 183.694 | 5.444 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 827/0/0 | – | – | – | – | 15.378 | 0.945 | 0.500 | 84.319 | 31.999 | 119.230 | 8.387 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 827/0/0 | – | – | – | – | 22946.042 | 12705.522 | 1233.630 | 84.894 | 34.721 | 182.627 | 5.476 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 827/0/0 | 74.337 | 2.357 | 1.990 | 10.811 | 15.801 | 1.090 | 0.611 | 79.061 | 23.308 | 119.465 | 8.371 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 827/0/0 | 74.337 | 2.357 | 1.990 | 10.811 | 15.908 | 1.120 | 0.618 | 79.024 | 23.186 | 119.801 | 8.347 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 827/0/0 | 264.256 | 7.895 | 6.905 | 1.816 | 21.393 | 1.322 | 0.777 | 61.985 | 9.647 | 120.262 | 8.315 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 827/0/0 | – | – | – | – | 16.363 | 1.258 | 0.671 | 78.269 | 13.589 | 81.574 | 12.259 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 827/0/0 | 12.844 | 1.083 | 0.468 | 88.273 | 10.647 | 0.984 | 0.424 | 89.076 | 36.493 | 818.537 | 1.222 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 827/0/0 | 29.100 | 2.090 | 1.265 | 42.086 | 26.062 | 1.772 | 1.032 | 56.263 | 0.267 | 13.143 | 76.085 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 827/0/0 | 29.290 | 2.076 | 1.263 | 42.359 | 25.622 | 1.721 | 1.006 | 57.945 | 0.653 | 22.739 | 43.977 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 827/0/0 | 23.714 | 1.661 | 1.008 | 56.054 | 17.271 | 1.322 | 0.703 | 76.088 | 0.997 | 31.663 | 31.582 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 827/0/0 | 17.958 | 1.198 | 0.605 | 80.855 | 13.066 | 1.127 | 0.528 | 84.234 | 17.604 | 158.208 | 6.321 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/825 | 11.255 | 1.011 | 0.434 | 89.366 | 10.465 | 0.951 | 0.390 | 90.027 | 39.688 | 1021.735 | 0.979 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 827/0/0 | 82.897 | 3.275 | 2.706 | 3.227 | 30.533 | 1.905 | 1.153 | 43.597 | 1.236 | 233.261 | 4.287 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 827/0/0 | 20.488 | 0.995 | 0.688 | 62.720 | 9.070 | 0.721 | 0.327 | 92.031 | 26.528 | 4452.311 | 0.225 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 827/0/0 | 27.922 | 1.506 | 1.017 | 34.313 | 15.581 | 1.117 | 0.587 | 81.355 | 10.287 | 335.565 | 2.980 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 827/0/0 | – | – | – | – | 15.204 | 1.286 | 0.664 | 79.442 | 20.336 | 95.647 | 10.455 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 827/0/0 | 25.858 | 1.308 | 0.887 | 33.721 | 9.432 | 0.927 | 0.394 | 89.636 | 40.189 | 811.273 | 1.233 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 827/0/0 | 26.999 | 1.255 | 0.870 | 36.215 | 10.154 | 0.929 | 0.402 | 88.259 | 37.905 | 1845.642 | 0.542 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 827/0/0 | 20.146 | 1.098 | 0.695 | 64.712 | 8.898 | 0.866 | 0.361 | 89.968 | 42.282 | 1935.564 | 0.517 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 827/0/0 | 23.334 | 1.208 | 0.762 | 47.263 | 10.605 | 0.988 | 0.442 | 88.030 | 36.701 | 487.713 | 2.050 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 827/0/0 | – | – | – | – | 7.612 | 0.673 | 0.277 | 93.598 | 46.610 | 1787.724 | 0.559 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 827/0/0 | – | – | – | – | 13.640 | 1.016 | 0.521 | 85.027 | 34.729 | 82.742 | 12.086 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 827/0/0 | 12.176 | 0.793 | 0.427 | 87.080 | 9.701 | 0.790 | 0.380 | 89.965 | 18.306 | 1053.689 | 0.949 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 827/0/0 | 17.978 | 1.110 | 0.495 | 88.015 | 9.891 | 0.874 | 0.380 | 89.865 | 43.027 | 995.159 | 1.005 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 827/0/0 | 21.625 | 1.242 | 0.659 | 73.946 | 11.031 | 0.945 | 0.431 | 88.573 | 35.588 | 367.953 | 2.718 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 827/0/0 | 49.424 | 2.196 | 1.698 | 3.643 | 14.443 | 1.255 | 0.646 | 82.488 | 15.399 | 653.778 | 1.530 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 827/0/0 | 15.184 | 1.184 | 0.637 | 78.907 | 10.937 | 1.032 | 0.486 | 87.134 | 17.925 | 644.428 | 1.552 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 827/0/0 | 16.089 | 1.219 | 0.676 | 74.604 | 10.707 | 0.994 | 0.465 | 88.240 | 16.887 | 660.573 | 1.514 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 827/0/0 | 42.980 | 1.900 | 1.354 | 38.643 | 23.230 | 1.593 | 0.915 | 61.482 | 0.191 | 11.102 | 90.070 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 827/0/0 | 305.694 | 8.508 | 7.216 | 4.133 | 27.834 | 1.767 | 1.052 | 51.068 | 0.001 | 11.803 | 84.727 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 791/36/0 | 40.896 | 2.399 | 1.314 | 39.550 | 11.924 | 0.997 | 0.491 | 86.148 | 33.878 | 76.989 | 12.989 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 827/0/0 | – | – | – | – | 17.204 | 1.029 | 0.592 | 76.854 | 15.607 | 7.924 | 126.198 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 827/0/0 | – | – | – | – | 26.082 | 1.617 | 0.962 | 53.475 | 0.019 | 11.371 | 87.946 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 827/0/0 | – | – | – | – | 25.502 | 1.562 | 0.927 | 54.353 | 0.149 | 11.298 | 88.510 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 827/0/0 | – | – | – | – | 14.621 | 1.020 | 0.504 | 85.344 | 33.952 | 18.283 | 54.695 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 827/0/0 | 16.109 | 1.078 | 0.603 | 77.909 | 12.238 | 0.947 | 0.474 | 86.137 | 23.716 | 64.021 | 15.620 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 827/0/0 | 191.238 | 6.423 | 5.203 | 4.453 | 15.248 | 1.209 | 0.609 | 81.204 | 10.596 | 55.029 | 18.172 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 827/0/0 | – | – | – | – | 15.714 | 1.151 | 0.608 | 80.632 | 29.555 | 10.792 | 92.657 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 827/0/0 | – | – | – | – | 15.427 | 0.987 | 0.504 | 84.122 | 40.329 | 93.468 | 10.699 |
| [Delta](https://github.com/GitGud-f/Delta) | 827/0/0 | – | – | – | – | 23.314 | 1.484 | 0.895 | 62.249 | 6.284 | 18.566 | 53.861 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 827/0/0 | 22.888 | 1.219 | 0.661 | 76.031 | 11.282 | 0.991 | 0.449 | 88.078 | 39.933 | 725.906 | 1.378 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 827/0/0 | – | – | – | – | 15.837 | 1.088 | 0.610 | 80.316 | 22.276 | 27.832 | 35.930 |

**수치 없는 설정 33개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 2장)
- [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약, 미실측)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (미실측)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 5. KITTI (실외)

[데이터셋 전체 CSV](results/gpu/csv/KITTI.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/KITTI)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/KITTI/1.jpg) | ![GT [m]](reports/figures/KITTI/2.jpg) | ![DA-V2-Small](reports/figures/KITTI/3.jpg) | ![Metric3D-V2-S](reports/figures/KITTI/4.jpg) | ![ZipDepth](reports/figures/KITTI/5.jpg) | ![DepthART-S](reports/figures/KITTI/6.jpg) |

- 차량 주행. 정류 RGB와 투영 LiDAR. MoGe Eigen 목록.  배포 RGB 1224–1242 × 370–376px(W×H), 평가 652장.  [원본](https://www.cvlibs.net/datasets/kitti/)

- 대표 프레임 2011_09_26_drive_0023/image_02/0000000144. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | F1 ↑ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 652/0/0 | 76.046 | 16.851 | 12.812 | 0.016 | 27.568 | 9.678 | 5.342 | 52.704 | 1.581 | 107.013 | 9.345 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 652/0/0 | – | – | – | – | 8.377 | 3.643 | 1.669 | 93.303 | 2.044 | 418.051 | 2.392 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | – | – | – | – | 22.792 | 7.912 | 4.332 | 58.420 | 1.589 | 27.080 | 36.928 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | 32.168 | 11.482 | 6.700 | 39.220 | 27.561 | 9.517 | 5.333 | 48.913 | 0.103 | 27.109 | 36.888 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | 46.118 | 8.396 | 6.370 | 25.132 | 20.113 | 7.767 | 4.072 | 65.395 | 0.387 | 27.071 | 36.940 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | – | – | – | – | 21.008 | 7.472 | 4.025 | 63.147 | 1.166 | 73.522 | 13.601 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/650 | – | – | – | – | 20.828 | 5.685 | 3.600 | 53.315 | 0.000 | 396.157 | 2.524 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | 38.523 | 12.811 | 7.890 | 31.528 | 27.858 | 9.524 | 5.374 | 49.378 | 1.003 | 73.443 | 13.616 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/650 | 45.856 | 14.214 | 9.293 | 14.479 | 31.735 | 9.895 | 5.893 | 35.898 | 0.000 | 395.650 | 2.527 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 652/0/0 | 45.215 | 8.861 | 6.480 | 25.471 | 20.410 | 7.858 | 4.167 | 65.005 | 0.345 | 73.505 | 13.605 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/650 | 37.618 | 6.738 | 5.093 | 26.138 | 13.183 | 5.449 | 2.885 | 79.221 | 0.000 | 396.413 | 2.523 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 652/0/0 | – | – | – | – | 19.162 | 7.221 | 3.777 | 68.491 | 3.822 | 52.365 | 19.097 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 652/0/0 | – | – | – | – | 311.066 | 1512.253 | 95.174 | 92.962 | 8.424 | 553.396 | 1.807 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 652/0/0 | 36.405 | 12.585 | 7.640 | 32.300 | 27.586 | 9.653 | 5.384 | 49.330 | 1.150 | 52.603 | 19.010 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 652/0/0 | 36.405 | 12.585 | 7.640 | 32.300 | 91.385 | 642.823 | 37.781 | 49.311 | 1.422 | 52.704 | 18.974 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 652/0/0 | 47.969 | 9.513 | 6.879 | 24.382 | 22.315 | 8.606 | 4.585 | 61.507 | 2.264 | 52.651 | 18.993 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 652/0/0 | – | – | – | – | 12.230 | 5.615 | 2.639 | 83.866 | 1.002 | 42.412 | 23.578 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 652/0/0 | 9.942 | 4.092 | 2.060 | 88.977 | 7.263 | 3.682 | 1.592 | 93.718 | 2.434 | 342.710 | 2.918 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 652/0/0 | 84.747 | 17.953 | 13.951 | 0.002 | 32.349 | 10.600 | 6.081 | 43.397 | 1.908 | 13.129 | 76.168 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 652/0/0 | 84.528 | 17.867 | 13.896 | 0.001 | 28.816 | 9.739 | 5.484 | 50.289 | 3.543 | 22.836 | 43.790 |
| [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비) | 2/0/650 | 58.725 | 14.396 | 10.538 | 0.632 | 28.128 | 11.080 | 5.816 | 61.052 | 1.262 | 18.027 | 55.472 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 652/0/0 | 85.465 | 17.859 | 13.960 | 0.001 | 31.666 | 10.402 | 5.929 | 45.766 | 1.467 | 33.633 | 29.733 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 652/0/0 | 9.455 | 3.877 | 1.879 | 91.481 | 6.958 | 3.557 | 1.539 | 93.768 | 3.457 | 158.664 | 6.303 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 652/0/0 | 32.985 | 6.953 | 5.075 | 12.682 | 10.175 | 5.834 | 2.500 | 88.068 | 1.344 | 233.870 | 4.276 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 652/0/0 | 15.347 | 3.591 | 2.400 | 81.741 | 5.004 | 2.787 | 1.137 | 97.064 | 3.298 | 4451.651 | 0.225 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 652/0/0 | 28.378 | 6.317 | 4.570 | 17.448 | 8.764 | 4.152 | 1.882 | 92.478 | 2.860 | 335.060 | 2.985 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 652/0/0 | – | – | – | – | 10.265 | 4.608 | 2.126 | 88.487 | 1.731 | 96.386 | 10.375 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 652/0/0 | 14.062 | 3.886 | 2.439 | 78.770 | 5.469 | 2.869 | 1.213 | 96.235 | 6.654 | 817.269 | 1.224 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 652/0/0 | 10.423 | 3.252 | 1.869 | 89.338 | 4.746 | 2.594 | 1.052 | 97.286 | 7.724 | 1876.273 | 0.533 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 652/0/0 | 10.857 | 3.364 | 1.951 | 88.176 | 4.731 | 2.619 | 1.056 | 97.229 | 7.638 | 1965.668 | 0.509 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 652/0/0 | 17.269 | 4.500 | 2.949 | 64.866 | 6.315 | 3.172 | 1.370 | 95.351 | 6.391 | 473.753 | 2.111 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 652/0/0 | – | – | – | – | 4.920 | 2.669 | 1.080 | 97.298 | 7.510 | 1778.164 | 0.562 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 652/0/0 | – | – | – | – | 10.842 | 5.022 | 2.308 | 87.347 | 10.328 | 82.501 | 12.121 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 652/0/0 | 5.819 | 2.415 | 1.135 | 96.938 | 4.890 | 2.509 | 1.063 | 97.234 | 1.670 | 1054.191 | 0.949 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 652/0/0 | 8.634 | 3.081 | 1.503 | 96.043 | 5.079 | 2.840 | 1.126 | 96.754 | 4.332 | 1025.024 | 0.976 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 652/0/0 | 8.329 | 3.334 | 1.520 | 96.217 | 4.594 | 2.683 | 1.025 | 97.398 | 4.357 | 2844.199 | 0.352 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 652/0/0 | 15.285 | 4.200 | 2.513 | 85.993 | 5.968 | 3.144 | 1.310 | 95.717 | 2.770 | 370.334 | 2.700 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 652/0/0 | 85.135 | 16.831 | 13.474 | 0.000 | 5.748 | 3.041 | 1.285 | 95.925 | 4.265 | 2106.956 | 0.475 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 652/0/0 | 72.000 | 15.821 | 12.042 | 0.006 | 9.906 | 4.646 | 2.135 | 89.006 | 2.221 | 2122.969 | 0.471 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) (학습) | 652/0/0 | 24.240 | 4.089 | 3.179 | 56.151 | 7.144 | 3.422 | 1.515 | 94.636 | 4.208 | 2147.432 | 0.466 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 652/0/0 | 79.591 | 17.181 | 13.223 | 0.007 | 28.119 | 9.399 | 5.330 | 50.133 | 1.085 | 11.397 | 87.741 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) (학습) | 652/0/0 | 9.096 | 3.632 | 1.777 | 90.304 | 8.237 | 3.617 | 1.658 | 92.140 | 0.856 | 12.135 | 82.409 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 556/96/0 | 14.193 | 4.631 | 2.494 | 78.999 | 7.780 | 3.676 | 1.670 | 93.190 | 7.592 | 102.308 | 9.774 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 652/0/0 | – | – | – | – | 12.388 | 4.500 | 2.290 | 85.818 | 2.682 | 17.073 | 58.572 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) (학습) | 652/0/0 | – | – | – | – | 8.136 | 3.835 | 1.704 | 92.153 | 0.805 | 14.853 | 67.326 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) (학습) | 652/0/0 | – | – | – | – | 7.460 | 3.584 | 1.583 | 93.428 | 1.548 | 15.752 | 63.485 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 652/0/0 | – | – | – | – | 8.993 | 4.191 | 1.895 | 90.713 | 3.439 | 20.188 | 49.536 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 652/0/0 | 70.405 | 15.320 | 11.666 | 0.010 | 11.234 | 5.387 | 2.484 | 86.109 | 2.105 | 277.977 | 3.597 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) (학습) | 652/0/0 | 7.346 | 3.256 | 1.542 | 93.817 | 6.449 | 3.150 | 1.388 | 95.212 | 5.390 | 215.279 | 4.645 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 652/0/0 | – | – | – | – | 11.888 | 5.133 | 2.446 | 84.401 | 4.492 | 11.751 | 85.099 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 652/0/0 | – | – | – | – | 8.140 | 3.580 | 1.648 | 93.277 | 7.804 | 371.305 | 2.693 |
| [Delta](https://github.com/GitGud-f/Delta) | 652/0/0 | – | – | – | – | 19.870 | 7.085 | 3.778 | 68.106 | 2.882 | 19.945 | 50.138 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 652/0/0 | 11.965 | 3.611 | 1.979 | 92.191 | 5.873 | 3.106 | 1.278 | 95.930 | 4.270 | 789.902 | 1.266 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 652/0/0 | – | – | – | – | 11.585 | 5.502 | 2.588 | 84.119 | 1.205 | 28.082 | 35.610 |

**수치 없는 설정 33개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비 실패 1장)
- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 1장)
- [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약, 미실측)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장) (학습)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단) (학습)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단) (학습)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보) (학습)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 6. DDAD (실외)

[데이터셋 전체 CSV](results/gpu/csv/DDAD.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/DDAD)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/DDAD/1.jpg) | ![GT [m]](reports/figures/DDAD/2.jpg) | ![DA-V2-Small](reports/figures/DDAD/3.jpg) | ![Metric3D-V2-S](reports/figures/DDAD/4.jpg) | ![ZipDepth](reports/figures/DDAD/5.jpg) | ![DepthART-S](reports/figures/DDAD/6.jpg) |

- 차량 주행. RGB와 투영 LiDAR. 검증 분할 배포 목록.  배포 RGB 1936×973 / 1936×1216 / 1936×790px(W×H), 평가 1,000장.  [원본](https://github.com/TRI-ML/DDAD)

- 대표 프레임 val/003500/CAMERA_05. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | 과 ↓ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 1,000/0/0 | 84.262 | 30.112 | 21.516 | 0.245 | 41.335 | 23.176 | 12.003 | 40.743 | 0.342 | 109.680 | 9.117 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 1,000/0/0 | – | – | – | – | 15.170 | 12.898 | 5.098 | 82.860 | 1.126 | 226.132 | 4.422 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | – | – | – | – | 20.396 | 16.217 | 6.699 | 75.000 | 2.578 | 57.395 | 17.423 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | – | – | – | – | 23.543 | 11.274 | 5.697 | 69.707 | 6.206 | 236.374 | 4.231 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | 37.799 | 22.597 | 12.688 | 29.894 | 26.349 | 17.558 | 8.799 | 56.255 | 0.450 | 57.434 | 17.411 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | 33.458 | 15.334 | 8.886 | 40.694 | 29.733 | 14.361 | 7.562 | 57.543 | 2.026 | 237.364 | 4.213 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | 74.584 | 17.736 | 12.626 | 16.200 | 21.887 | 16.370 | 7.628 | 67.336 | 0.916 | 57.666 | 17.341 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | 76.469 | 12.942 | 10.744 | 9.687 | 23.853 | 12.517 | 6.522 | 66.553 | 2.533 | 240.144 | 4.164 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | – | – | – | – | 19.512 | 15.346 | 6.420 | 75.102 | 2.409 | 138.321 | 7.230 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | – | – | – | – | 19.933 | 9.808 | 5.070 | 74.256 | 5.066 | 762.033 | 1.312 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | 40.166 | 23.049 | 13.339 | 26.559 | 24.244 | 16.760 | 8.178 | 61.104 | 0.844 | 137.944 | 7.249 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | 33.078 | 15.625 | 9.172 | 36.988 | 22.707 | 11.298 | 6.037 | 66.202 | 3.673 | 760.347 | 1.315 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 1,000/0/0 | 81.190 | 17.698 | 13.216 | 14.243 | 21.417 | 15.887 | 7.407 | 67.276 | 0.731 | 138.236 | 7.234 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/998 | 100.654 | 14.440 | 13.221 | 6.855 | 19.460 | 10.059 | 5.121 | 74.953 | 2.406 | 761.055 | 1.314 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 1,000/0/0 | – | – | – | – | 19.536 | 15.020 | 6.380 | 74.821 | 2.367 | 98.548 | 10.147 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 1,000/0/0 | – | – | – | – | 2935.652 | 19398.088 | 1372.898 | 79.649 | 3.493 | 319.537 | 3.130 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 1,000/0/0 | 39.018 | 23.088 | 13.204 | 27.902 | 26.876 | 17.640 | 8.863 | 55.901 | 0.691 | 98.859 | 10.115 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 1,000/0/0 | 39.018 | 23.088 | 13.204 | 27.902 | 761.192 | 3192.778 | 364.086 | 55.887 | 0.731 | 98.912 | 10.110 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 1,000/0/0 | 77.591 | 18.411 | 13.330 | 15.576 | 22.946 | 16.771 | 7.899 | 64.756 | 0.933 | 99.127 | 10.088 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 1,000/0/0 | – | – | – | – | 18.617 | 14.619 | 6.459 | 73.990 | 0.593 | 66.252 | 15.094 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) (학습) | 1,000/0/0 | 13.341 | 10.503 | 4.439 | 84.338 | 13.386 | 11.556 | 4.895 | 82.402 | 2.103 | 616.846 | 1.621 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 1,000/0/0 | 87.004 | 30.560 | 22.007 | 0.112 | 42.310 | 21.925 | 11.844 | 35.234 | 0.251 | 14.977 | 66.767 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 1,000/0/0 | 87.672 | 30.600 | 22.077 | 0.097 | 40.153 | 21.963 | 11.480 | 38.708 | 0.394 | 24.567 | 40.705 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 1,000/0/0 | 88.617 | 30.602 | 22.135 | 0.151 | 41.910 | 23.070 | 11.992 | 39.173 | 0.481 | 50.990 | 19.612 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 1,000/0/0 | 18.606 | 11.414 | 5.340 | 77.458 | 13.045 | 11.418 | 4.710 | 84.176 | 1.566 | 160.193 | 6.242 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비, 실패 1장) | 1/1/998 | 21.730 | 9.199 | 5.020 | 66.303 | 21.039 | 8.621 | 4.045 | 79.681 | 8.811 | 1023.795 | 0.977 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 1,000/0/0 | 38.355 | 16.745 | 9.863 | 12.041 | 15.096 | 14.120 | 5.969 | 79.659 | 1.088 | 236.148 | 4.235 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 1,000/0/0 | 18.109 | 9.810 | 4.925 | 69.720 | 8.319 | 8.410 | 3.061 | 92.648 | 1.949 | 4454.836 | 0.224 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 1,000/0/0 | 30.355 | 14.170 | 8.059 | 21.136 | 13.829 | 11.909 | 4.911 | 83.788 | 0.871 | 337.197 | 2.966 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 1,000/0/0 | – | – | – | – | 19.108 | 15.969 | 6.620 | 75.619 | 0.727 | 106.946 | 9.351 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 1,000/0/0 | 19.234 | 9.713 | 5.078 | 69.263 | 10.390 | 9.626 | 3.730 | 88.946 | 2.625 | 835.499 | 1.197 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 1,000/0/0 | 17.321 | 8.888 | 4.578 | 75.304 | 9.460 | 9.042 | 3.419 | 90.778 | 2.877 | 1884.062 | 0.531 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 1,000/0/0 | 16.592 | 8.849 | 4.493 | 76.784 | 9.515 | 9.123 | 3.451 | 90.646 | 2.850 | 1974.707 | 0.506 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 1,000/0/0 | 22.975 | 10.597 | 5.732 | 61.926 | 11.913 | 10.504 | 4.220 | 86.261 | 1.976 | 501.716 | 1.993 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 1,000/0/0 | – | – | – | – | 9.968 | 9.897 | 3.701 | 89.922 | 2.456 | 1828.844 | 0.547 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 1,000/0/0 | – | – | – | – | 20.531 | 15.256 | 6.807 | 71.937 | 2.550 | 83.793 | 11.934 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 1,000/0/0 | 21.597 | 9.415 | 4.860 | 70.056 | 11.939 | 9.739 | 3.930 | 86.513 | 0.096 | 1060.181 | 0.943 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 1,000/0/0 | 18.191 | 10.035 | 4.736 | 77.660 | 10.884 | 10.013 | 3.736 | 89.436 | 3.639 | 1007.639 | 0.992 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 1,000/0/0 | 21.860 | 11.533 | 5.220 | 70.903 | 10.668 | 10.082 | 3.647 | 89.850 | 4.077 | 2658.453 | 0.376 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 1,000/0/0 | 27.486 | 10.545 | 5.845 | 57.134 | 11.790 | 10.209 | 3.978 | 87.743 | 3.358 | 370.720 | 2.697 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 1,000/0/0 | 83.109 | 28.791 | 20.632 | 0.032 | 13.940 | 12.248 | 5.100 | 82.132 | 1.008 | 1104.226 | 0.906 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 1,000/0/0 | 75.008 | 28.565 | 19.897 | 0.221 | 17.101 | 14.703 | 6.251 | 77.641 | 1.033 | 1090.173 | 0.917 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 1,000/0/0 | 44.722 | 14.751 | 8.610 | 33.403 | 14.549 | 12.680 | 5.336 | 81.190 | 0.914 | 1110.000 | 0.901 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 1,000/0/0 | 84.382 | 30.120 | 21.548 | 0.271 | 36.822 | 21.139 | 10.752 | 43.263 | 0.388 | 14.744 | 67.826 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 1,000/0/0 | 42.095 | 17.075 | 9.308 | 41.153 | 25.216 | 16.974 | 8.031 | 62.125 | 0.104 | 15.064 | 66.383 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 160/840/0 | 19.828 | 6.816 | 3.193 | 68.457 | 11.360 | 5.456 | 2.385 | 87.434 | 2.474 | 664.376 | 1.505 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 1,000/0/0 | – | – | – | – | 16.714 | 13.225 | 5.423 | 79.578 | 1.687 | 14.800 | 67.566 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 1,000/0/0 | – | – | – | – | 25.563 | 19.689 | 8.532 | 67.938 | 0.352 | 29.112 | 34.350 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 1,000/0/0 | – | – | – | – | 24.741 | 19.698 | 8.485 | 69.572 | 0.874 | 30.213 | 33.098 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 1,000/0/0 | – | – | – | – | 14.987 | 12.206 | 5.110 | 81.360 | 1.806 | 30.689 | 32.585 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 1,000/0/0 | 68.543 | 27.424 | 18.641 | 0.418 | 18.080 | 14.043 | 6.278 | 73.225 | 1.118 | 140.775 | 7.104 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 1,000/0/0 | 34.586 | 14.540 | 7.643 | 46.248 | 16.512 | 13.613 | 5.800 | 79.206 | 1.463 | 110.426 | 9.056 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 1,000/0/0 | – | – | – | – | 17.336 | 13.031 | 5.696 | 76.786 | 1.270 | 23.237 | 43.034 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 1,000/0/0 | – | – | – | – | 13.805 | 12.042 | 4.709 | 84.310 | 3.415 | 194.610 | 5.138 |
| [Delta](https://github.com/GitGud-f/Delta) | 1,000/0/0 | – | – | – | – | 25.943 | 16.152 | 7.787 | 58.259 | 0.466 | 26.280 | 38.052 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 1,000/0/0 | 23.082 | 12.137 | 5.589 | 67.309 | 11.759 | 10.457 | 3.949 | 88.239 | 3.796 | 793.327 | 1.261 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 1,000/0/0 | – | – | – | – | 19.771 | 15.495 | 7.110 | 69.890 | 0.858 | 29.235 | 34.205 |

**수치 없는 설정 30개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비 실패 1장)
- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 1장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약, 미실측)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 7. DIODE Outdoor (실외)

[데이터셋 전체 CSV](results/gpu/csv/DIODE.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/DIODE)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/DIODE/1.jpg) | ![GT [m]](reports/figures/DIODE/2.jpg) | ![DA-V2-Small](reports/figures/DIODE/3.jpg) | ![Metric3D-V2-S](reports/figures/DIODE/4.jpg) | ![ZipDepth](reports/figures/DIODE/5.jpg) | ![DepthART-S](reports/figures/DIODE/6.jpg) |

- 실외 구조물과 지형. RGB와 FARO 스캔. 배포 771장 중 실외만 사용.  배포 RGB 1024×768px(W×H), 평가 446장.  [원본](https://diode-dataset.org/)

- 대표 프레임 val/outdoor/scene_00023/scan_00200/00023_00200_outdoor_040_030. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | 과 ↓ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 446/0/0 | 81.208 | 18.644 | 15.801 | 0.068 | 22.027 | 7.807 | 4.662 | 66.994 | 0.225 | 128.964 | 7.754 |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비) | 2/0/444 | 77.108 | 16.876 | 15.035 | 0.000 | 12.142 | 3.893 | 2.073 | 86.305 | 0.003 | 127.697 | 7.831 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 446/0/0 | – | – | – | – | 8.837 | 4.274 | 1.964 | 92.337 | 0.491 | 140.028 | 7.141 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | – | – | – | – | 7.635 | 3.948 | 1.830 | 93.634 | 0.954 | 66.515 | 15.034 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/444 | – | – | – | – | 3.267 | 1.398 | 0.655 | 99.716 | 0.004 | 319.111 | 3.134 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | 48.617 | 12.995 | 10.421 | 5.317 | 8.563 | 4.770 | 2.243 | 91.214 | 0.682 | 66.738 | 14.984 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/444 | 49.288 | 10.673 | 9.675 | 0.014 | 2.758 | 1.453 | 0.548 | 99.619 | 0.000 | 320.415 | 3.121 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | 40.437 | 7.439 | 5.673 | 36.163 | 10.396 | 4.953 | 2.501 | 89.013 | 0.443 | 66.591 | 15.017 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/444 | 29.652 | 4.007 | 2.837 | 48.550 | 6.042 | 1.894 | 1.045 | 97.716 | 0.000 | 321.315 | 3.112 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | – | – | – | – | 7.062 | 3.865 | 1.753 | 94.312 | 0.980 | 186.924 | 5.350 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | 48.624 | 13.024 | 10.471 | 5.769 | 7.545 | 4.390 | 1.999 | 92.825 | 0.825 | 186.369 | 5.366 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 446/0/0 | 40.953 | 7.014 | 5.372 | 38.618 | 10.260 | 4.871 | 2.464 | 89.051 | 0.406 | 186.932 | 5.350 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 446/0/0 | – | – | – | – | 8.204 | 4.218 | 1.989 | 92.562 | 0.812 | 123.249 | 8.114 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약) | 446/0/0 | – | – | – | – | 6496.397 | 11686.557 | 2303.520 | 92.312 | 0.906 | 186.807 | 5.353 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 446/0/0 | 45.475 | 12.659 | 9.984 | 9.560 | 10.011 | 5.237 | 2.566 | 88.877 | 0.547 | 123.248 | 8.114 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약) | 446/0/0 | 45.475 | 12.659 | 9.984 | 9.560 | 4720.485 | 6645.538 | 1936.014 | 88.492 | 0.650 | 124.195 | 8.052 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 446/0/0 | 41.039 | 7.758 | 5.854 | 35.708 | 11.467 | 5.306 | 2.727 | 86.689 | 0.377 | 123.933 | 8.069 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 446/0/0 | – | – | – | – | 10.679 | 4.964 | 2.515 | 88.087 | 0.322 | 84.252 | 11.869 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 446/0/0 | 17.177 | 5.483 | 3.768 | 71.431 | 6.357 | 3.515 | 1.500 | 95.372 | 1.175 | 819.865 | 1.220 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 446/0/0 | 82.499 | 18.961 | 16.054 | 0.138 | 26.565 | 8.796 | 5.414 | 58.222 | 0.170 | 13.797 | 72.482 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 446/0/0 | 82.961 | 19.006 | 16.124 | 0.103 | 24.391 | 8.430 | 5.142 | 63.764 | 0.178 | 23.365 | 42.799 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 446/0/0 | 83.056 | 18.934 | 16.068 | 0.036 | 26.320 | 8.744 | 5.408 | 59.026 | 0.134 | 39.281 | 25.458 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 446/0/0 | 72.388 | 16.259 | 13.619 | 39.739 | 10.209 | 5.299 | 2.591 | 89.039 | 1.179 | 158.741 | 6.300 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/444 | 45.618 | 12.780 | 10.387 | 20.306 | 5.694 | 2.117 | 1.315 | 99.283 | 0.014 | 1021.983 | 0.978 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 446/0/0 | 47.551 | 10.205 | 7.994 | 14.613 | 20.586 | 6.968 | 3.906 | 68.772 | 0.670 | 233.996 | 4.274 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 446/0/0 | 30.143 | 6.228 | 5.137 | 31.184 | 11.492 | 4.804 | 2.472 | 83.942 | 0.448 | 4453.633 | 0.225 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 446/0/0 | 16.914 | 4.797 | 2.908 | 77.974 | 8.375 | 4.368 | 2.046 | 92.118 | 0.518 | 336.359 | 2.973 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 446/0/0 | – | – | – | – | 11.731 | 5.425 | 2.753 | 86.765 | 0.475 | 98.434 | 10.159 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 446/0/0 | 19.312 | 4.976 | 3.464 | 65.992 | 5.302 | 3.455 | 1.460 | 95.798 | 0.909 | 815.700 | 1.226 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 446/0/0 | 16.008 | 4.804 | 3.346 | 71.740 | 4.796 | 3.255 | 1.359 | 96.388 | 1.023 | 1849.462 | 0.541 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 446/0/0 | 14.728 | 4.389 | 2.972 | 76.696 | 4.773 | 3.214 | 1.344 | 96.352 | 1.053 | 1939.766 | 0.516 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 446/0/0 | 21.684 | 5.847 | 4.194 | 58.125 | 6.282 | 3.808 | 1.676 | 94.709 | 0.839 | 489.468 | 2.043 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 446/0/0 | – | – | – | – | 4.565 | 3.195 | 1.278 | 96.618 | 0.627 | 1791.578 | 0.558 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 446/0/0 | – | – | – | – | 18.480 | 6.879 | 3.973 | 74.225 | 0.356 | 83.068 | 12.038 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 446/0/0 | 22.218 | 7.092 | 4.883 | 55.403 | 10.025 | 5.072 | 2.541 | 89.984 | 0.141 | 1055.580 | 0.947 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 446/0/0 | 113.743 | 22.631 | 20.738 | 46.546 | 6.440 | 3.833 | 1.714 | 93.903 | 0.479 | 1001.725 | 0.998 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 446/0/0 | 55.766 | 12.457 | 10.528 | 51.410 | 5.702 | 3.714 | 1.569 | 94.831 | 0.557 | 2601.543 | 0.384 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 446/0/0 | 161.615 | 31.132 | 29.080 | 40.374 | 7.701 | 4.123 | 1.939 | 92.274 | 0.545 | 367.336 | 2.722 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 446/0/0 | 85.953 | 18.523 | 15.931 | 0.006 | 9.271 | 4.859 | 2.364 | 90.371 | 0.738 | 661.499 | 1.512 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 446/0/0 | 77.582 | 17.923 | 15.183 | 0.025 | 9.707 | 5.165 | 2.526 | 89.321 | 0.532 | 652.022 | 1.534 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 446/0/0 | 45.171 | 10.787 | 8.482 | 17.800 | 9.608 | 5.218 | 2.513 | 89.660 | 0.671 | 667.208 | 1.499 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 446/0/0 | 79.860 | 18.536 | 15.650 | 0.258 | 24.018 | 8.289 | 5.009 | 63.296 | 0.041 | 14.649 | 68.266 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 446/0/0 | 54.317 | 12.780 | 9.988 | 19.818 | 22.570 | 8.106 | 4.835 | 65.487 | 0.026 | 15.034 | 66.516 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 272/174/0 | 18.315 | 4.136 | 3.209 | 65.064 | 5.045 | 2.137 | 1.137 | 96.882 | 0.428 | 190.773 | 5.242 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 446/0/0 | – | – | – | – | 9.673 | 4.601 | 2.293 | 90.107 | 0.628 | 9.525 | 104.984 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 446/0/0 | – | – | – | – | 19.279 | 7.117 | 4.163 | 72.044 | 0.077 | 19.712 | 50.730 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 446/0/0 | – | – | – | – | 18.679 | 7.006 | 4.068 | 73.242 | 0.163 | 20.327 | 49.195 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 446/0/0 | – | – | – | – | 8.303 | 4.222 | 2.015 | 92.160 | 0.681 | 21.956 | 45.545 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 446/0/0 | 66.452 | 16.410 | 13.643 | 0.954 | 11.532 | 5.349 | 2.764 | 86.977 | 1.563 | 67.683 | 14.775 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 446/0/0 | 38.623 | 8.799 | 6.652 | 29.951 | 12.082 | 5.579 | 2.930 | 86.158 | 1.204 | 58.213 | 17.178 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 446/0/0 | – | – | – | – | 11.300 | 5.166 | 2.647 | 87.672 | 0.498 | 15.626 | 63.995 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 446/0/0 | – | – | – | – | 7.236 | 3.911 | 1.818 | 93.336 | 0.727 | 103.224 | 9.688 |
| [Delta](https://github.com/GitGud-f/Delta) | 446/0/0 | – | – | – | – | 19.947 | 7.270 | 4.199 | 71.272 | 0.829 | 20.661 | 48.400 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 446/0/0 | 79.638 | 16.917 | 14.879 | 48.028 | 6.705 | 3.909 | 1.750 | 93.861 | 0.405 | 788.234 | 1.269 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 446/0/0 | – | – | – | – | 9.397 | 5.021 | 2.437 | 89.558 | 0.556 | 28.615 | 34.947 |

**수치 없는 설정 32개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 2장)
- [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약, 미실측)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## 8. ETH3D Outdoor (실외)

[데이터셋 전체 CSV](results/gpu/csv/ETH3D.csv) · [대표 장면 및 모델별 예측](results/gpu/scenes/ETH3D)

| RGB | GT [m] | DA-V2-Small | Metric3D-V2-S | ZipDepth | DepthART-S |
| --- | --- | --- | --- | --- | --- |
| ![RGB](reports/figures/ETH3D/1.jpg) | ![GT [m]](reports/figures/ETH3D/2.jpg) | ![DA-V2-Small](reports/figures/ETH3D/3.jpg) | ![Metric3D-V2-S](reports/figures/ETH3D/4.jpg) | ![ZipDepth](reports/figures/ETH3D/5.jpg) | ![DepthART-S](reports/figures/ETH3D/6.jpg) |

- 실외 구조물과 지형. DSLR RGB와 스캔. 배포 454장 중 실외 6장면 사용.  배포 RGB 2048×1365 / 2048×1364 / 2048×1366px(W×H), 평가 235장.  [원본](https://www.eth3d.net/datasets)

- 대표 프레임 facade/DSC_0338. GT와 정렬 예측은 같은 깊이 색 범위다.

| 모델 (설정) | 유효/실패/미측정 | 절대 AR ↓ | 절대 R ↓ | 절대 M ↓ | 절대 δ ↑ | 정렬 AR ↓ | 정렬 R ↓ | 정렬 M ↓ | 정렬 δ ↑ | F1 ↑ | ms ↓ | FPS ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (최소 높이 288) | 235/0/0 | 53.631 | 7.005 | 6.053 | 19.817 | 21.050 | 2.832 | 1.946 | 65.078 | 0.000 | 121.668 | 8.219 |
| [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (예비) | 2/0/233 | 14.396 | 0.723 | 0.614 | 89.272 | 8.747 | 0.541 | 0.373 | 94.753 | 0.000 | 122.471 | 8.165 |
| [DA-V1-Small](https://github.com/LiheYoung/Depth-Anything) | 235/0/0 | – | – | – | – | 7.942 | 1.294 | 0.747 | 94.393 | 0.340 | 168.228 | 5.944 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | – | – | – | – | 7.268 | 1.274 | 0.695 | 95.533 | 0.650 | 86.717 | 11.532 |
| [DA-V2-Base](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/233 | – | – | – | – | 3.286 | 0.184 | 0.142 | 99.781 | 0.000 | 337.498 | 2.963 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | 30.414 | 2.778 | 2.209 | 48.468 | 7.356 | 1.303 | 0.734 | 93.726 | 0.495 | 93.491 | 10.696 |
| [DA-V2-Base-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/233 | 57.679 | 2.541 | 2.451 | 0.430 | 3.563 | 0.223 | 0.156 | 99.190 | 0.000 | 337.344 | 2.964 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | 155.735 | 10.088 | 9.435 | 1.964 | 9.585 | 1.446 | 0.885 | 91.129 | 0.461 | 93.409 | 10.706 |
| [DA-V2-Base-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비) | 2/0/233 | 300.453 | 15.839 | 14.241 | 0.000 | 4.408 | 0.287 | 0.182 | 97.610 | 0.000 | 340.462 | 2.937 |
| [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | – | – | – | – | 6.844 | 1.221 | 0.671 | 95.924 | 0.662 | 183.863 | 5.439 |
| [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | 32.699 | 2.778 | 2.242 | 44.568 | 6.250 | 1.167 | 0.640 | 95.107 | 0.638 | 184.484 | 5.421 |
| [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (본평가) | 235/0/0 | 166.364 | 11.057 | 10.308 | 1.062 | 9.130 | 1.329 | 0.829 | 92.038 | 0.528 | 184.349 | 5.424 |
| [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (긴 변 448) | 235/0/0 | – | – | – | – | 8.335 | 1.348 | 0.770 | 93.594 | 0.453 | 120.128 | 8.324 |
| [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (현행 규약) | 235/0/0 | 31.403 | 2.726 | 2.137 | 50.182 | 8.809 | 1.486 | 0.872 | 92.348 | 0.612 | 125.142 | 7.991 |
| [DA-V2-Small-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) | 235/0/0 | 149.388 | 9.494 | 8.954 | 2.218 | 9.780 | 1.557 | 0.923 | 90.787 | 0.403 | 122.525 | 8.162 |
| [DA3-SMALL](https://github.com/ByteDance-Seed/Depth-Anything-3) | 235/0/0 | – | – | – | – | 8.537 | 1.349 | 0.808 | 92.052 | 0.255 | 96.788 | 10.332 |
| [DA3METRIC-LARGE](https://github.com/ByteDance-Seed/Depth-Anything-3) | 235/0/0 | 14.283 | 1.844 | 1.363 | 80.985 | 6.214 | 1.079 | 0.576 | 95.685 | 0.714 | 818.378 | 1.222 |
| [DeepFactors-ScanNet](https://github.com/jczarnowski/DeepFactors) | 235/0/0 | 66.013 | 7.941 | 6.913 | 4.315 | 27.950 | 3.657 | 2.546 | 51.500 | 0.000 | 23.032 | 43.417 |
| [DeepFactors-ScanNet-predicted-code](https://github.com/jczarnowski/DeepFactors) | 235/0/0 | 66.455 | 7.910 | 6.928 | 4.478 | 22.670 | 3.035 | 2.056 | 62.577 | 0.045 | 33.196 | 30.124 |
| [Laina-NYU](https://github.com/irolaina/FCRN-DepthPrediction) | 235/0/0 | 59.228 | 7.365 | 6.412 | 10.717 | 22.457 | 2.942 | 2.026 | 62.040 | 0.000 | 60.083 | 16.644 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704) | 235/0/0 | 65.700 | 7.930 | 7.149 | 34.828 | 10.877 | 1.591 | 0.984 | 87.364 | 0.117 | 161.438 | 6.194 |
| [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (384×864, FP16, 예비) | 2/0/233 | 37.639 | 3.097 | 2.129 | 54.046 | 7.456 | 0.479 | 0.363 | 98.515 | 0.000 | 1023.876 | 0.977 |
| [Metric3D-V1-Tiny](https://github.com/YvanYin/Metric3D) | 235/0/0 | 37.140 | 3.262 | 2.820 | 18.463 | 17.332 | 2.104 | 1.345 | 74.246 | 0.356 | 235.333 | 4.249 |
| [Metric3D-V2-Large](https://github.com/YvanYin/Metric3D) | 235/0/0 | 16.745 | 2.053 | 1.661 | 64.510 | 5.836 | 0.880 | 0.522 | 95.661 | 2.135 | 4455.108 | 0.224 |
| [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588) | 235/0/0 | 26.009 | 2.738 | 2.269 | 40.219 | 10.019 | 1.557 | 0.938 | 89.722 | 0.455 | 337.668 | 2.961 |
| [MiDaS-dpt_swin2_tiny_256](https://github.com/isl-org/MiDaS) | 235/0/0 | – | – | – | – | 12.037 | 1.779 | 1.121 | 87.140 | 0.266 | 113.821 | 8.786 |
| [moge-2-vitb-normal](https://github.com/microsoft/MoGe) | 235/0/0 | 15.492 | 1.515 | 1.247 | 79.889 | 4.695 | 0.801 | 0.452 | 97.192 | 2.328 | 859.804 | 1.163 |
| [moge-2-vitl](https://github.com/microsoft/MoGe) | 235/0/0 | 14.165 | 1.334 | 1.102 | 84.338 | 3.634 | 0.677 | 0.347 | 98.485 | 3.957 | 1892.958 | 0.528 |
| [moge-2-vitl-normal](https://github.com/microsoft/MoGe) | 235/0/0 | 13.110 | 1.143 | 0.935 | 87.191 | 3.771 | 0.713 | 0.371 | 98.340 | 3.496 | 1994.239 | 0.501 |
| [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 0) | 235/0/0 | 18.703 | 1.872 | 1.540 | 69.697 | 6.398 | 1.041 | 0.629 | 95.403 | 1.900 | 516.545 | 1.936 |
| [moge-vitl](https://github.com/microsoft/MoGe) | 235/0/0 | – | – | – | – | 3.685 | 0.673 | 0.341 | 98.144 | 5.116 | 1864.279 | 0.536 |
| [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (본평가) | 235/0/0 | – | – | – | – | 12.184 | 1.845 | 1.177 | 84.651 | 0.765 | 85.377 | 11.713 |
| [unidepth-v1-cnvnxtl](https://github.com/lpiccinelli-eth/UniDepth) | 235/0/0 | 39.805 | 3.168 | 2.759 | 27.423 | 7.701 | 1.111 | 0.640 | 93.863 | 0.054 | 1063.802 | 0.940 |
| [unidepth-v2-vitb14](https://github.com/lpiccinelli-eth/UniDepth) | 235/0/0 | 43.327 | 4.509 | 4.043 | 47.364 | 4.806 | 0.901 | 0.455 | 97.156 | 1.740 | 1004.226 | 0.996 |
| [unidepth-v2-vitl14](https://github.com/lpiccinelli-eth/UniDepth) | 121/0/114 | 19.316 | 2.272 | 1.685 | 73.877 | 2.877 | 0.569 | 0.262 | 99.004 | 2.626 | 2604.362 | 0.384 |
| [unidepth-v2-vits14](https://github.com/lpiccinelli-eth/UniDepth) | 235/0/0 | 83.697 | 8.338 | 7.745 | 35.286 | 6.465 | 1.047 | 0.606 | 94.346 | 0.481 | 371.010 | 2.695 |
| [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (본평가) | 235/0/0 | 73.108 | 7.766 | 7.008 | 0.076 | 9.472 | 1.549 | 0.966 | 91.601 | 0.753 | 801.039 | 1.248 |
| [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (본평가) | 235/0/0 | 51.118 | 6.677 | 5.793 | 15.380 | 9.462 | 1.566 | 0.960 | 91.637 | 0.602 | 789.562 | 1.267 |
| [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (본평가) | 235/0/0 | 83.134 | 4.843 | 4.475 | 30.114 | 9.233 | 1.576 | 0.934 | 92.459 | 1.068 | 805.517 | 1.241 |
| [FD-Depth-NYU](https://github.com/starsleep/FD-Depth) | 235/0/0 | 54.133 | 7.016 | 6.030 | 13.948 | 20.758 | 2.867 | 1.937 | 65.772 | 0.000 | 24.255 | 41.229 |
| [FD-Depth-KITTI](https://github.com/starsleep/FD-Depth) | 235/0/0 | 100.963 | 6.818 | 5.807 | 15.470 | 22.373 | 3.169 | 2.211 | 61.826 | 0.000 | 24.936 | 40.103 |
| [Depth-Pro-2-S](https://github.com/apple-aiml-research/ml-depth-pro-2) | 106/129/0 | 16.860 | 1.356 | 1.163 | 65.236 | 4.829 | 0.641 | 0.386 | 96.979 | 5.362 | 1172.067 | 0.853 |
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 235/0/0 | – | – | – | – | 10.300 | 1.548 | 0.958 | 90.594 | 0.302 | 18.814 | 53.151 |
| [FlexDepth-Nano](https://github.com/startnew/flexdepth) | 235/0/0 | – | – | – | – | 17.359 | 2.549 | 1.696 | 73.982 | 0.000 | 41.833 | 23.904 |
| [FlexDepth-Small](https://github.com/startnew/flexdepth) | 235/0/0 | – | – | – | – | 16.606 | 2.477 | 1.623 | 75.567 | 0.000 | 44.936 | 22.254 |
| [DepthART-S-relative](https://github.com/xuefeng-cvr/DepthART) | 235/0/0 | – | – | – | – | 8.549 | 1.372 | 0.799 | 92.592 | 0.474 | 51.211 | 19.527 |
| [DepthART-S-indoor](https://github.com/xuefeng-cvr/DepthART) | 235/0/0 | 44.052 | 5.811 | 4.981 | 18.147 | 10.653 | 1.625 | 1.038 | 89.334 | 0.301 | 104.408 | 9.578 |
| [DepthART-S-outdoor](https://github.com/xuefeng-cvr/DepthART) | 235/0/0 | 96.418 | 5.547 | 4.954 | 27.380 | 11.831 | 1.917 | 1.172 | 87.348 | 0.794 | 96.849 | 10.325 |
| [DepthART-S-mobilenet](https://github.com/xuefeng-cvr/DepthART) | 235/0/0 | – | – | – | – | 10.442 | 1.632 | 0.990 | 89.651 | 0.335 | 43.531 | 22.972 |
| [Distill-Any-Depth-Small](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) | 235/0/0 | – | – | – | – | 6.334 | 1.099 | 0.634 | 95.644 | 2.437 | 132.446 | 7.550 |
| [Delta](https://github.com/GitGud-f/Delta) | 235/0/0 | – | – | – | – | 18.415 | 2.494 | 1.663 | 71.371 | 0.021 | 36.989 | 27.035 |
| [UniK3D-S](https://github.com/lpiccinelli-eth/UniK3D) | 235/0/0 | 40.180 | 4.499 | 3.811 | 52.144 | 5.566 | 0.948 | 0.523 | 95.816 | 2.291 | 786.868 | 1.271 |
| [LPCVC-Sailor-Moon](https://github.com/chen7545/LPCVC2025_SailorMoon_Track3) | 235/0/0 | – | – | – | – | 8.096 | 1.404 | 0.818 | 93.346 | 0.654 | 31.397 | 31.850 |

**수치 없는 설정 34개**

- [AdaBins-nyu](https://github.com/shariqfarooq123/AdaBins) (FP16, 예비 실패 2장)
- [DA-V2-Large](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Large-vkitti](https://github.com/DepthAnything/Depth-Anything-V2) (FP16, 예비 실패 2장)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 392, 이전 규약, 미실측)
- [DA-V2-Small](https://github.com/DepthAnything/Depth-Anything-V2) (짧은 변 518, 이전 규약, 예비 미측정)
- [DA-V2-Small-hypersim](https://github.com/DepthAnything/Depth-Anything-V2) (이전 규약, 미실측)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (FP16, 예비 실패 2장)
- [Depth-Pro-RGB](https://github.com/apple/ml-depth-pro) (패치 배치 4, 추론 메모리 부족, 실패 1장)
- [Laina-Make3D](https://github.com/irolaina/FCRN-DepthPrediction) (예비 미측정)
- [Metric3D-V1-Large](https://github.com/YvanYin/Metric3D) (320×704, FP16, 예비 실패 2장)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (448×784, FP16, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, 예비 미측정)
- [Metric3D-V2-Giant2](https://github.com/YvanYin/Metric3D) (336×588, FP16, 예비 미측정)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (336×588, 이전 규약, 미실측)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 예비 실패 2장)
- [Metric3D-V2-Small](https://github.com/YvanYin/Metric3D) (448×784, 이전 규약, 예비 실패 2장)
- [moge-2-vits-normal](https://github.com/microsoft/MoGe) (해상도 단계 4, 미실측)
- [Omnidata-v2](https://github.com/EPFL-VILAB/omnidata) (FP16, 예비 실패 2장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 1, 예비 실패 1장)
- [unidepth-v1-vitl14](https://github.com/lpiccinelli-eth/UniDepth) (해상도 단계 2, FP16, 예비 실패 1장)
- [ZoeDepth-K](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-N](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [ZoeDepth-NK](https://github.com/isl-org/ZoeDepth) (FP16, 예비 실패 2장)
- [AdaBins-kitti](https://github.com/shariqfarooq123/AdaBins) (CPU 진단)
- [DPT-Hybrid-kitti](https://github.com/isl-org/DPT) (CPU 진단)
- [MiDaS-dpt_beit_base_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_levit_224](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-dpt_next_vit_large_384](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-midas_v21_small_256](https://github.com/isl-org/MiDaS) (CPU 진단)
- [MiDaS-v2-MIX5](https://github.com/isl-org/MiDaS) (CPU 진단)
- [Omnidata-v1](https://github.com/EPFL-VILAB/omnidata) (CPU 진단)
- [Video-DA-vits](https://github.com/DepthAnything/Video-Depth-Anything) (CPU 진단)
- [MG-Mono](https://github.com/PENGFly2022/MGMono) (가중치 미확보)

모델명 → 공식 GitHub  ·  ‘학습’은 해당 데이터셋을 학습에 사용한 모델  ·  ↓ 낮을수록, ↑ 높을수록 우수

이전 규약·예비 수치는 별도 참고  ·  – 해당 없음 또는 미측정

## Jetson Nano 4 GB

배치 1로 측정한 18개 체크포인트를 동일한 7개 데이터셋 35장의 평균 FPS와 ms/장으로 비교했다. 16개 체크포인트는 8개 데이터셋 40장 평균도 제공한다. 이미지 크기별 표에는 같은 ETH3D 장면 5장을 사용했다. 18개 모두 320×240부터 1920×1080까지, 그중 16개는 3840×2160까지 실측했다.

[모델별 FPS·지연시간 및 해상도 비교](jetson-nano-4gb/README.md) · [속도 실측 Excel](jetson-nano-4gb/Jetson%20Nano%20깊이%20추정%20속도%20실측.xlsx) · [입력 48장과 프레임 목록](jetson-nano-4gb/inputs) · [기존 프레임별 기록](jetson-nano-4gb/legacy) · [추가 모델별 기록](jetson-nano-4gb/lightweight/results)

## 코드와 원자료

| 폴더 | 내용 |
|---|---|
| [기존 GPU 평가 코드](code/gpu/legacy/scripts) | 모델 설치·가중치 출처, 평가 큐, 추론 어댑터, 지표 계산 및 예비 평가 |
| [경량 모델 평가 코드](code/gpu/lightweight/scripts) | 공식 가중치 수집, 추론, 시각화, 평가표 작성 및 검증 |
| [평가 목록](results/gpu/protocol) | 입력 파일 목록, 카메라 정보, 데이터 검사 결과, 기존 모델 소스 리비전 |
| [실험 환경과 가중치 출처](results/gpu/provenance) | 하드웨어, 소프트웨어 버전, 모델별 소스 리비전 및 배포 정보 |
| [프레임별 SQLite](results/gpu/databases) | 기존 및 신규 실험의 본평가와 예비평가 4개 DB. gzip을 풀어 조회 |
| [Nano 보드 자료](jetson-nano-4gb) | 입력, 실측 원본, 점검 출력, 코드, 모델 변환 도구 및 [가중치 SHA-256](jetson-nano-4gb/checkpoints.sha256) |

GPU와 Nano의 측정 범위·하드웨어·입력 해상도는 서로 다르다. 각 표의 측정 조건과 유효 장수를 함께 확인한다. 모델 코드와 가중치, 데이터셋의 원 출처와 이용 조건은 각 공식 배포처를 따른다.

[실행 파일 안내 및 Word 재생성 방법](code/README.md) · [모델별 소스 리비전 및 패치](code/gpu/source-revisions.json)

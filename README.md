# colonoscopy-polyp-segmentation

Kvasir-SEG 대장 내시경 용종 분할을 대상으로 **고전 영상처리(Lab·HSV + K-means + 모폴로지)**, **U-Net**, **DeepLabv3+**의 성능을 동일한 테스트 세트에서 공정하게 비교하는 26-2 컴퓨터비전 미니 프로젝트(2팀) 저장소입니다.

> 본 프로젝트는 교육·연구 목적의 학습 실험이며, 임상적·진단적 성능을 주장하지 않습니다.

---

## 1. 팀원 및 역할 분담

| 담당자 | 역할 |
| :--- | :--- |
| **김장희 (팀장)** | 데이터 분할, 공통 로더, 공통 평가 코드 및 최종 비교표 |
| **장정훈** | 고전 기법 구현·튜닝, 실패 분석 진행 및 CVC-ClinicDB 외부 평가 |
| **강승태** | U-Net 학습·추론, 성공·실패 사례 시각화 및 발표자료 취합 |
| **강현구** | DeepLabv3+ 학습·추론 및 최종 보고서 취합 |

---

## 2. 저장소 구조

```text
colonoscopy-polyp-segmentation/
├── README.md                  # 전체 프로젝트 안내 및 실행 가이드
├── AGENTS.md                  # 팀 공통 실험·코드 규칙
├── .gitignore                 # 데이터셋·모델 가중치(*.pth)·임시 파일 제외
├── split_dataset.py           # Kvasir-SEG 고정 분할(seed=42, 700/150/150) 생성
├── splits.csv                 # 고정된 학습/검증/테스트 파일 목록
├── dataset.py                 # 256×256 리사이즈 및 RGB/이진 마스크 로더
├── metrics.py                 # 이미지별 IoU·Dice 및 산술 평균 계산
├── benchmark.py               # 예열 후 이미지당 평균 처리 시간(ms) 측정
├── unet/
│   ├── train_unet.py          # 최종 U-Net 학습
│   ├── evaluate.py            # 테스트 평가 및 결과 저장
│   ├── config.json            # U-Net 모델 및 평가 설정
│   └── outputs/               # U-Net 실험 결과
├── classical/
│   ├── method.py              # 고전 기법 본체 (Lab·HSV 색 특징 + K-means + 모폴로지)
│   ├── config.json            # 시드, K-means 설정, 검증 세트 탐색 범위
│   ├── config_improved.json   # 개선 실험 설정 (밝기 비중 value_weight 탐색 추가)
│   ├── config.py              # 설정 읽기(--config, --data-root)와 사용한 설정 저장
│   ├── explore_train.py       # 학습 세트의 용종 색·면적 통계 (설계 근거)
│   ├── tune.py                # 검증 세트 그리드 탐색 → best_params.json
│   ├── evaluate_test.py       # best_params로 테스트 세트 평가, 처리 시간 측정
│   └── outputs/               # 고전 기법 실험 결과(CSV, JSON)
├── analysis/
│   ├── compare_methods.py     # 세 방법 비교 및 처리 시간 측정
│   ├── evaluate_cvc.py         # CVC-ClinicDB 외부 평가
│   └── outputs/
│       ├── val_per_image_scores.csv    # 검증 이미지별 분할 성능
│       ├── failure_summary.json        # 실패 유형·용종 크기별 성능 요약
│       ├── timing_same_device_cpu.json  # 보고서 표 3의 Colab CPU 측정 기록
│       ├── timing_same_device.json      # CPU와 Tesla T4를 사용한 별도 측정 기록
│       └── cvc_summary.json             # CVC-ClinicDB 평가 결과
└── DeepLabv3+/
    ├── config.py              # DeepLabv3+ 학습·평가 하이퍼파라미터 설정
    ├── model.py               # DeepLabv3+ 모델 생성, ImageNet 정규화, BCEDiceLoss
    ├── train.py               # 학습 루프, 체크포인트 저장, 검증 세트 임계값 튜닝
    ├── evaluate.py            # 테스트 세트 평가, 처리 시간 측정, 시각화, CVC-ClinicDB 평가
    ├── run_colab.py           # Colab/CLI 원클릭 학습·개선실험·평가 실행 스크립트
    └── outputs/               # DeepLabv3+ 실험 결과(CSV, JSON, 성공/실패 PNG)
```

---

## 3. 데이터셋 준비

> 원본 데이터셋과 모델 가중치(`*.pth`)는 GitHub에 업로드하지 않습니다.

1. **Kvasir-SEG**: [공식 배포 페이지](https://datasets.simula.no/kvasir-seg/)에서 `kvasir-seg.zip`을 내려받아 저장소 외부(예: Google Drive `MyDrive/Kvasir-SEG`)에 압축을 풉니다.
   - `images/`: 내시경 원본 이미지 (`.jpg`)
   - `masks/`: 동일 파일명의 정답 마스크 (`.jpg`)
2. **고정 분할 (`splits.csv`)**: 시드 `42`로 학습 700장 / 검증 150장 / 테스트 150장으로 분할되어 있으며, 모든 모델은 이 분할을 동일하게 사용합니다.
   - 이미지: `256×256` 리사이즈 (`cv2.INTER_AREA`), RGB 변환
   - 마스크: 밝기 `128` 이상 이진화(`0`/`1`), `256×256` 리사이즈 (`cv2.INTER_NEAREST`)
3. **CVC-ClinicDB (확장 평가용)**: [공식 데이터셋 안내](https://pages.cvc.uab.es/CVC-Colon/index.php/databases/)에서 배포 정보를 확인합니다. 외부 평가에는 Kvasir-SEG에서 확정한 방법을 추가 학습이나 재튜닝 없이 적용합니다.
---

## 4. 실행 방법

### 4.1 필수 패키지 설치
```bash
pip install torch torchvision opencv-python numpy pandas matplotlib segmentation-models-pytorch
```

### 4.2 DeepLabv3+ 학습 및 평가

저장소 루트에서 실행합니다. `--data-root`에는 Kvasir-SEG를 압축 해제한 폴더 경로를 넣습니다.

```bash
python "DeepLabv3+/run_colab.py" \
  --data-root "/경로/Kvasir-SEG" \
  --epochs 30 \
  --batch-size 16 \
  --output-dir "runs/deeplabv3plus"
```

기본 BCE 실험과 개선 BCE+Dice 실험을 실행하고, 검증 세트에서 선택한 임계값으로 테스트 세트를 평가합니다. 재학습 결과는 --output-dir에 저장합니다. 생략하면 저장소 루트의 runs/deeplabv3plus/를 사용합니다. 최종 보고서에 사용한 실험 결과는 DeepLabv3+/outputs/에서 확인할 수 있습니다. CVC-ClinicDB 외부 평가도 실행하려면 `--cvc-dir "/경로/CVC-ClinicDB"`를 추가합니다.

### 4.3 U-Net 학습 및 평가

저장소 루트에서 실행합니다. 기본 설정은 배치 크기 16, 30에폭이며, 저장소 루트의 `splits.csv`를 사용합니다.

```bash
python -m unet.train_unet \
  --data-root "/경로/Kvasir-SEG" \
  --checkpoint-dir "/경로/실험결과/unet"
```

학습으로 저장한 가중치나 기존 최종 가중치로 테스트 세트를 평가할 수 있습니다.

```bash
python -m unet.evaluate \
  --data-root "/경로/Kvasir-SEG" \
  --checkpoint "/경로/실험결과/unet/unet_resnet34_bce_dice_best.pth" \
  --out-dir "/경로/실험결과/unet/evaluation"
```
최종 보고서의 U-Net 테스트 결과는 [최종 평가 요약](unet/outputs/unet_resnet34/test_summary.json)을 기준으로 하며, 평균 IoU는 `0.8317`, 평균 Dice는 `0.8944`입니다. 원본 학습 로그의 `0.8309`와 `0.8937`은 학습 직후 평가에서 기록한 값입니다.

### 4.4 고전 기법 튜닝 및 평가
저장소 루트에서 모듈로 실행합니다. 학습이 없으므로 로컬 CPU에서 동작하며, OpenCV와 NumPy만 사용합니다.

```bash
# (선택) 학습 세트의 용종 색·면적 통계 → classical/outputs/explore_train/
python -m classical.explore_train --data-root "/경로/Kvasir-SEG"

# 1) 검증 세트에서 파라미터 조합을 모두 평가해 best_params.json 저장 → classical/outputs/tune/
python -m classical.tune --data-root "/경로/Kvasir-SEG"

# 2) best_params.json으로 테스트 세트 평가와 처리 시간 측정 → classical/outputs/test/
python -m classical.evaluate_test --data-root "/경로/Kvasir-SEG"
```

- 개선 실험(군집을 고를 때 a*에 밝기 V를 더함)은 같은 명령에 `--config classical/config_improved.json`을 붙여 실행하며, 결과는 `classical/outputs/improved/`에 저장됩니다.
- 세 스크립트는 `classical/config.json`(`--config`로 변경 가능)을 함께 읽고, `--data-root`·`--output-dir`로 경로만 덮어씁니다. 실제로 쓴 설정은 결과 폴더의 `config_used.json`에 저장됩니다.
- 다른 코드에서 쓰려면 `from classical.method import ClassicalParams, predict_mask`로 불러와, 256×256 RGB 이미지를 넣으면 0/1 `uint8` 마스크를 받습니다.

### 4.5 세 방법 비교 및 CPU 처리 시간 측정

최종 보고서 표 3은 Colab CPU에서 고전 기법 개선판, U-Net, DeepLabv3+ 개선판을 비교한 결과입니다. Kvasir-SEG 테스트 150장을 대상으로 각 방법을 5회 예열한 뒤 한 장씩 처리 시간을 측정했습니다. 보고서에 사용한 기록은 [timing_same_device_cpu.json](analysis/outputs/timing_same_device_cpu.json)에서 확인할 수 있습니다.

같은 조건으로 다시 측정하려면 Colab에서 저장소 루트로 이동한 뒤 실행합니다. 데이터셋과 가중치 경로는 실제 위치에 맞게 바꿉니다.

```bash
python -m analysis.compare_methods \
  --data-root "/경로/Kvasir-SEG" \
  --unet-ckpt "/경로/unet_resnet34_bce_dice_best.pth" \
  --deeplab-ckpt "/경로/improved_bce_dice/best_model.pth" \
  --device cpu \
  --warmup 5 \
  --output-dir "/tmp/polyp-benchmark-cpu" \
  --timing-name timing_same_device_cpu.json
```

- 검증 세트에서 방법별 이미지 점수(`val_per_image_scores.csv`)와 실패 유형·용종 크기별 요약(`failure_summary.json`)을 저장합니다.
- 테스트 세트에서 평균 IoU·Dice와 이미지당 처리 시간을 측정합니다. 이진화 임계값은 U-Net `0.50`, DeepLabv3+ 개선판 `0.40`을 사용합니다.
- 재측정 결과는 `/tmp/polyp-benchmark-cpu/`에 저장됩니다. [timing_same_device.json](analysis/outputs/timing_same_device.json)은 고전 기법을 CPU에서, 딥러닝 모델을 Tesla T4에서 실행한 별도 측정 기록입니다.
- CVC-ClinicDB 외부 평가: `Original/`, `Ground Truth/` 폴더가 있는 CVC-ClinicDB(612장)에 같은 방법을 재학습·재튜닝 없이 적용합니다. `python -m analysis.evaluate_cvc --cvc-root "/경로/CVC-ClinicDB" --unet-ckpt ... --deeplab-ckpt ...` → `analysis/outputs/cvc_summary.json`

---

## 5. 공정 비교 및 작업 규칙 요약

- **테스트 세트 격리**: 하이퍼파라미터, 고전 기법 파라미터, 이진화 임계값, 체크포인트 선택은 모두 **검증 세트(`val`)**에서만 수행합니다.
- **공통 모듈 사용**: 데이터 로딩(`dataset.py`), 지표 계산(`metrics.py`), 처리 시간 측정(`benchmark.py`)은 팀 공통 코드를 사용합니다.


---

## 6. 참고문헌

- **Kvasir-SEG**: Jha, D., et al. "Kvasir-SEG: A Segmented Polyp Dataset." *MMM*, 2020.
- **CVC-ClinicDB**: Bernal, J., et al. "WM-DOVA maps for accurate polyp highlighting in colonoscopy." *Computerized Medical Imaging and Graphics*, 2015.
- **U-Net**: Ronneberger, O., Fischer, P., & Brox, T. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). *MICCAI*, 2015.
- **DeepLabv3+**: Chen, L.-C., et al. "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation." *ECCV*, 2018.
- **segmentation_models_pytorch**: Iakubovskii, P. (2019), GitHub repository.

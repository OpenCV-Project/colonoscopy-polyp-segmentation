# 26-2 컴퓨터비전 미니 프로젝트 최종 보고서 (2팀)

> **팀원 안내 (보고서 미완성 초안)**
> - 2.1절·2.2절·4~6절과 8.2절의 팀원별 내용을 취합했습니다. 남은 항목은 해당 절에 표시했습니다.
> - **각자 맡은 파트의 실험 결과, 설정값, 시각화, 분석 내용을 아래 해당 공란에 직접 입력해 주세요.**
>   - **김장희(팀장)**: 최종 비교표 취합 및 검토
>   - **장정훈**: 고전 기법 튜닝 파라미터·테스트 결과, 실패 분석, CVC-ClinicDB 외부 평가 수치
>   - **강승태**: U-Net 학습 조건·파라미터 수·테스트 결과, 성공/실패 사례 합본 시각화

- **주제**: 대장 내시경 용종 분할 (고전 영상처리 vs U-Net vs DeepLabv3+)
- **팀원 및 역할**:
  - 김장희(팀장, 2021E7008): 데이터 분할, 공통 로더, 공통 평가 코드 및 최종 비교표
  - 장정훈(2021E8530): 고전 기법 구현·튜닝, 실패 분석 진행 및 CVC-ClinicDB 외부 평가
  - 강승태(2022E7001): U-Net 학습·추론, 성공·실패 사례 시각화 및 발표자료 취합
  - 강현구(2022E7002): DeepLabv3+ 학습·추론 및 최종 보고서 취합
- **GitHub 저장소**: https://github.com/OpenCV-Project/colonoscopy-polyp-segmentation

> 주의: 본 실험은 교육·연구 목적의 학습 실험이며, 임상적·진단적 성능을 주장하지 않습니다.

---

## 1. 문제 정의 및 데이터셋

### 1.1 목표
대장 내시경 영상에서 용종(Polyp) 영역을 픽셀 단위로 분할하고, 고전 영상처리 기법과 수업에서 학습한 딥러닝 모델(U-Net, DeepLabv3+)의 분할 성능(IoU, Dice)과 이미지당 처리 시간(ms)을 동일한 조건에서 비교한다.

### 1.2 데이터셋 및 고정 분할 
- **데이터셋**: Kvasir-SEG (총 1,000장, RGB 내시경 이미지 + 이진 정답 마스크)
- **고정 분할 (`splits.csv`, seed=42)**:
  - 학습(train): 700장
  - 검증(val): 150장
  - 테스트(test): 150장
- **전처리 규격 (`dataset.py`)**:
  - 이미지: 256×256 리사이즈(`INTER_AREA`), RGB 변환
  - 마스크: 밝기 128 기준 이진화(0/1), 256×256 리사이즈(`INTER_NEAREST`)
  - 학습 증강: 확률 0.5 좌우 반전, ±10° 회전

이미지와 정답 마스크를 한 쌍으로 관리하고, 분할 결과를 splits.csv에 저장했다. 세 방법은 이 목록을 공유해 같은 테스트 이미지 150장에서 평가했다.

---

## 2. 구현 방법 및 실험 조건

### 2.1 고전 영상처리 베이스라인
- 방법 요약: 입력 영상 256×256 리사이즈 → Lab(`a*`, `b*`)·HSV(`S`, `V`) 특징을 0~1로 정규화 → K-means 군집화 → 면적 조건을 만족하는 군집 중 점수가 가장 높은 군집을 선택 → 모폴로지 열림·닫힘으로 작은 잡음과 구멍을 정리.
  - 군집 선택 점수: 기본 방법은 군집 평균 `a*`, 개선 방법은 군집 평균 `a*` + `value_weight` × 군집 평균 `V`.
- 검증 세트에서 확정한 파라미터 (군집 수, 면적 범위, 커널 크기 등):
  - 기본: `n_clusters=3`, `min_area_ratio=0.0`, `max_area_ratio=0.8`, `kernel_size=15` (15×15), `value_weight=0.0`, `seed=42`.
  - 개선: `n_clusters=4`, `min_area_ratio=0.0`, `max_area_ratio=0.8`, `kernel_size=9` (9×9), `value_weight=1.0`, `seed=42`.

### 2.2 U-Net
- 모델: `segmentation_models_pytorch.Unet` (`encoder_name="resnet34"`, `encoder_weights="imagenet"`)
- 입력 정규화: 입력 영상 256×256 리사이즈 후 ImageNet 평균·표준편차로 정규화, 정답 마스크는 `INTER_NEAREST` 적용.
- 학습 조건: Batch size 16 (`drop_last=True`), 30 Epochs, `seed=42`, BCE + Per-Image Soft Dice Loss (각 0.5), AdamW (`lr=1e-4`, `weight_decay=1e-4`), CosineAnnealingLR, CUDA AMP.
- 체크포인트 선정 및 이진화 임계값: 검증 세트(`val`) 평균 Dice가 가장 높은 체크포인트 선정 (Epoch 16, `val Dice: 0.8809`), 이진화 임계값 `0.50` 고정.
- 파라미터 수: `24,436,369` (약 24.44M)

### 2.3 DeepLabv3+
- 모델: `segmentation_models_pytorch.DeepLabV3Plus` (`encoder_name="resnet34"`, `encoder_weights="imagenet"`)
- 입력 정규화: ImageNet 평균 `(0.485, 0.456, 0.406)` / 표준편차 `(0.229, 0.224, 0.225)`
- 학습 조건: Batch size 16 (`drop_last=True`), 30 Epochs, AdamW (`lr=1e-4`, `weight_decay=1e-4`), CosineAnnealingLR, AMP(FP16)
- 체크포인트 선정: 검증 세트(`val`) 평균 Dice가 가장 높은 모델 저장 (Baseline BCE: Epoch 23 / val Dice 0.8844, 개선 BCE+Dice: Epoch 19 / val Dice 0.8872)
- 이진화 임계값: 검증 세트(`val`)에서만 최적 임계값 선택 (Baseline BCE: `0.45`, 개선 BCE+Dice: `0.40`)
- 파라미터 수: `22,437,457` (전체 학습 가능, 약 22.44M)

---

## 3. 정량 평가 결과 (Kvasir-SEG 테스트 150장)
고정 테스트 세트 150장에서 이미지별 IoU와 Dice를 산출한 뒤 산술 평균했다. 처리 시간은 동일한 Colab CPU에서 예열 5회 후 이미지를 한 장씩 처리해 측정했다. 256×256 리사이즈부터 최종 마스크 출력까지 포함했으며, 파일 읽기와 지표 계산 시간은 제외했다.

| 방법 | 처리 시간 측정 장치 | 전·후처리 범위 | 파라미터 수 | 평균 IoU | 평균 Dice | 처리 시간 (ms/장) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 고전 기법 개선판 | Colab CPU | 리사이즈, 색공간 변환, K-means, 모폴로지 | — | 0.2680 | 0.3862 | 109.25 |
| U-Net (ResNet-34) | Colab CPU | 리사이즈, ImageNet 정규화, 추론, 이진화(0.50) | 24,436,369 | 0.8309 | 0.8937 | 239.10 |
| DeepLabv3+ 개선판 (BCE+Dice) | Colab CPU | 리사이즈, ImageNet 정규화, 추론, 이진화(0.40) | 22,437,457 | 0.8262 | 0.8937 | 215.63 |

두 딥러닝 모델의 평균 Dice는 소수 넷째 자리까지 0.8937로 같았다. 동일한 CPU에서 장당 처리 시간이 가장 짧은 방법은 고전 기법이었다. U-Net은 이진화 임계값 0.50을 고정했고, DeepLabv3+는 검증 세트에서 선택한 0.40을 적용했다. 표의 IoU와 Dice는 각 방법의 최종 설정을 동일한 테스트 세트에 적용한 결과다.

---

## 4. 정성 평가 (성공 사례 및 실패 사례)

> 원본 / 정답 / 고전 기법 / U-Net / DeepLabv3+ 예측 결과를 나란히 배치해 주세요.

- 비교 그림 표기: 같은 검증 영상에서 초록 윤곽은 정답, 붉은 영역은 예측을 나타낸다.

### 4.1 성공 사례 (3장 이상)
- DeepLabv3+ (BCE+Dice) 기준 상위 3장 시각화: `DeepLabv3+/outputs/improved_bce_dice/success_cases.png` (Baseline: `DeepLabv3+/outputs/baseline_bce/success_cases.png`)
- U-Net 시각화: `unet/outputs/unet_resnet34/success_cases.png`
- 합본 그림 및 분석 (검증 세트): 「실패분석 설명서」 4쪽 그림 1·2.
  - 과분할 사례: 고전 기법은 인접한 붉은 점막까지 예측했다(Dice `0.29`). U-Net과 DeepLabv3+는 용종 경계에 가까운 마스크를 생성했다(각각 `0.94`, `0.95`).
  - 누락 사례: 고전 기법은 가장자리의 밝은 영역을 선택해 두 용종을 놓쳤다(Dice `0.00`). U-Net과 DeepLabv3+는 두 용종을 검출했다(각각 `0.90`, `0.87`).
  - 제출 전 보완: 기존 합본 그림을 삽입하고, 같은 영상에서 세 방법을 비교한 성공 사례 1장 이상을 추가한다.

### 4.2 실패 사례 (3장 이상)
- DeepLabv3+ (BCE+Dice) 기준 하위 3장 시각화: `DeepLabv3+/outputs/improved_bce_dice/failure_cases.png` (Baseline: `DeepLabv3+/outputs/baseline_bce/failure_cases.png`)
- U-Net 시각화: `unet/outputs/unet_resnet34/failure_cases.png`
- 합본 그림 및 분석 (검증 세트): 「실패분석 설명서」 5쪽 그림 3·4.
  - 경계가 흐리고 넓은 용종: 두 딥러닝 모델이 돌출된 중심부 위주로 분할했다. 대표 영상의 Dice는 고전 기법 `0.86`, U-Net `0.13`, DeepLabv3+ `0.16`이었다.
  - 창백한 용종·다발성 용종: 창백한 용종은 고전 기법에서 주변의 붉은 영역이 선택됐고 두 모델에서 일부가 누락됐다. 용종이 두 개인 사례에서 두 모델은 경계가 뚜렷한 한 용종을 포착했다.
  - U-Net 단독 사례에서는 화면 가장자리의 소형 용종, 점막과 대비가 낮은 넓은 용종, 점액질이 섞인 길쭉한 용종에서 누락·부분 분할이 관찰됐다.
  - 제출 전 보완: 기존 합본 그림을 삽입하고 캡션에 검증 세트 사례임을 표기한다.

---

## 5. 실패 분석 및 개선 실험

### 5.1 오분할 원인 분석
- **고전 기법**: 검증 세트 150장에서 최종 고전 기법이 정답 면적의 두 배를 넘게 예측한 사례는 85장이었다. 이 사례에서 고전 기법의 평균 Dice는 0.296이었으며, 같은 영상에서 U-Net은 0.898, DeepLabv3+는 0.902였다. 색 특징으로만 픽셀을 묶기 때문에 색이 비슷한 주변 점막이 용종과 같은 군집으로 분류되기 쉽다. 실제로 고전 기법의 평균 예측 면적 비율은 41.5%였고, 정답의 평균 면적 비율은 17.8%였다.
- **U-Net**: 작은 용종이 화면 가장자리에 있거나 점막의 반사광·주름이 두드러진 영상에서 누락 또는 오검출이 나타났다. 경계가 흐린 넓은 용종에서는 굴곡이 뚜렷한 중심부 위주로 마스크가 형성되는 경향을 보였다.
- **DeepLabv3+**: BCE 단독 모델의 실패 사례에는 작은 용종을 놓치거나 경계를 충분히 포함하지 못하는 경우가 있었다. 세 방법의 검증 결과를 대조한 실험에서는 경계가 흐린 넓은 용종, 창백한 용종, 여러 용종이 있는 영상에서 두 딥러닝 모델 모두 어려움을 보였다. 두 모델의 Dice가 모두 0.5 미만인 검증 영상은 5장이었다.

### 5.2 개선 가설 및 실험 결과
- **고전 기법 개선 가설 및 결과**: 학습 영상 700장에서 용종이 주변보다 밝은 사례는 91.9%, 더 붉은 사례는 78.4%였다. 군집 선택에 밝기 V를 더하면 붉고 어두운 점막의 과분할을 줄일 수 있다고 가정했다. 검증 세트에서 밝기 가중치와 관련 파라미터를 다시 탐색해 개선 설정을 확정했다. 검증 평균 Dice는 0.4015에서 0.4119로 올랐다. 테스트 평균 Dice는 0.3611에서 0.3862로 올랐다. 검증 정밀도는 0.318에서 0.347로 증가했고, 재현율은 0.839에서 0.740으로 감소했다.
- **U-Net 최종 실험 (강승태)**: 최종 비교 실험에서 BCE와 이미지별 Soft Dice Loss를 결합해 픽셀 분류 오차와 이미지별 영역 겹침을 함께 최적화했다. 16에폭 체크포인트의 테스트 평균 IoU는 0.8309, Dice는 0.8937이었다. 최종 CPU 처리 시간은 3절에 제시했다.
- **DeepLabv3+ 개선 가설 및 결과**: 픽셀 단위 BCE에 영역 중첩을 반영하는 Soft Dice Loss를 결합하고, 각 모델의 이진화 임계값은 검증 세트에서 선택했다. 테스트 평균 Dice는 0.8758에서 0.8937로 올랐다. 이 차이는 손실 함수와 임계값을 함께 바꾼 조건에서 관측한 결과다.

| 모델 설정 | 검증 최적 임계값 | Test IoU | Test Dice | ms/img | 비고 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 고전 기법 (개선 전: 기본) | — | 0.2486 | 0.3611 | 18.01 | Mac CPU, `k=3`, `kernel_size=15`, `value_weight=0.0` |
| 고전 기법 (개선 후: `V` 비중 추가) | — | 0.2680 | 0.3862 | 23.48 | Mac CPU, `k=4`, `kernel_size=9`, `value_weight=1.0` |
| U-Net (ResNet-34, 최종) | 0.50 (고정) | 0.8309 | 0.8937 | 3절 참조 | Epoch 16, 검증 Dice `0.8809` |
| DeepLabv3+ (개선 전: BCE) | 0.45 | 0.8041 | 0.8758 | 13.18 | Colab CUDA GPU, Epoch 23 |
| DeepLabv3+ (개선 후: BCE+Dice) | 0.40 | **0.8262** (+0.0221) | **0.8937** (+0.0179) | 11.52 | Colab CUDA GPU, Epoch 19 |

- **DeepLabv3+ 처리 시간 측정 조건**:
  - Kvasir-SEG 테스트 150장, CUDA GPU, 예열 5회 후 한 장씩 측정. 각 장의 측정 전후에 GPU를 동기화했다.
  - 측정 범위: 256×256 리사이즈, ImageNet 정규화, 추론, 이진 마스크 생성. 파일 읽기와 지표 계산은 제외했다.
  - 동일 Colab CPU에서 세 방법을 비교한 처리 시간은 3절에 제시했다.

---

## 6. 확장 실험: CVC-ClinicDB 외부 일반화 평가

Kvasir-SEG에서 학습·확정한 세 방법을 외부 공개 데이터셋인 CVC-ClinicDB에 추가 학습 없이 그대로 적용해 일반화 성능을 비교했다.

| 방법 | Kvasir-SEG Test IoU | Kvasir-SEG Test Dice | CVC-ClinicDB IoU | CVC-ClinicDB Dice |
| :--- | :---: | :---: | :---: | :---: |
| 고전 기법 (개선판) | 0.2680 | 0.3862 | 0.2110 | 0.3072 |
| U-Net (ResNet-34) | 0.8309 | 0.8937 | 0.7208 | 0.8029 |
| DeepLabv3+ (ResNet-34, BCE+Dice) | 0.8262 | 0.8937 | 0.7187 | 0.8047 |

- **데이터 및 조건**: CVC-ClinicDB 612장에 Kvasir-SEG에서 정한 파라미터·가중치·임계값을 적용했다. 입력 영상과 정답 마스크를 256×256으로 맞췄다. 이진화 임계값은 U-Net `0.50`, DeepLabv3+ `0.40`이며, 이미지별 IoU와 Dice를 산출한 뒤 산술 평균했다.
- **결과**: Kvasir-SEG 수치는 3절의 최종 테스트 결과, CVC-ClinicDB 수치는 외부 평가 스크립트의 저장 결과다. 외부 데이터에서는 세 방법 모두 평균 Dice가 하락했다. 두 딥러닝 모델은 약 `0.80`으로 고전 기법 개선판보다 높았다. 고전 기법의 밝기 특징 추가 효과는 외부 데이터에서 Dice `0.3058 → 0.3072`로 작았다.
- **해석**: 촬영 장비·조명·색감 등의 데이터셋 간 차이가 영향을 주었을 수 있다. 이번 외부 평가는 평균 점수를 집계했으므로 사진별 성능 저하 원인은 추가 분석이 필요하다.

---

## 7. 결론 및 한계점
- (전체 팀원 결과 취합 후 작성 예정)

---

## 8. 참고문헌 및 도구 사용 내역

### 8.1 데이터셋 및 라이브러리 인용
- **Kvasir-SEG**: Jha, D., et al. "Kvasir-SEG: A Segmented Polyp Dataset." *MultiMedia Modeling (MMM)*, 2020.
- **CVC-ClinicDB**: Bernal, J., et al. "WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians." *Computerized Medical Imaging and Graphics*, 2015.
- **DeepLabv3+**: Chen, L.-C., et al. "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation." *ECCV*, 2018.
- **segmentation_models_pytorch**: Iakubovskii, P. (2019), GitHub repository.

### 8.2 생성형 AI 및 외부 코드 사용 내역
- **데이터 준비·공통 평가(김장희)**
- 데이터 분할 스크립트, 공통 로더, IoU·Dice 계산 코드의 작성 보조·검증 보조에 사용(ChatGPT)
- **DeepLabv3+ 구현·보고서 취합(강현구)**
- 사용 도구: DeepLabv3+ 학습·평가 파이프라인 및 보고서 초안 작성 보조
- 외부 코드 출처: `segmentation_models_pytorch` (`DeepLabV3Plus`, `Unet`) 공식 API 활용
- **U-Net 구현·시각화(강승태)**
- 외부 코드 출처: `segmentation_models_pytorch.Unet` 공식 API 및 ImageNet 사전학습 ResNet-34 인코더 가중치 활용. [라이브러리 출처](https://github.com/qubvel-org/segmentation_models.pytorch)
- 생성형 AI 사용 내역: 담당자 확인 후 사용 여부·도구명·용도 기입.
- **고전 기법·실패 분석·외부 평가(장정훈)**
- 사용 도구: Claude Code로 고전 기법·방법 비교·외부 평가 스크립트와 보고서 초안 작성 및 실험 결과 대조.
- 코드 검토: Codex CLI 활용.
- 실험 실행: Aside로 Colab에서 비교 및 외부 평가 스크립트 실행.

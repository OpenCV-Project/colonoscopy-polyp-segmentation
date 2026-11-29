# 26-2 컴퓨터비전 미니 프로젝트 최종 보고서 (2팀)

> **팀원 안내 (보고서 미완성 초안)**
> - 현재 **고전 기법 (장정훈)** 및 **DeepLabv3+ (강현구)** 실험 수치가 반영되어 있으며, 나머지 파트는 공란으로 비워 두었습니다.
> - **각자 맡은 파트의 실험 결과, 설정값, 시각화, 분석 내용을 아래 해당 공란에 직접 입력해 주세요.**
>   - **김장희(팀장)**: 최종 비교표 취합 및 검토
>   - **장정훈**: 고전 기법 실패 원인 분석, 정성 비교, CVC-ClinicDB 외부 평가 수치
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

---

## 2. 구현 방법 및 실험 조건

### 2.1 고전 영상처리 베이스라인 (담당: 장정훈)
- 방법 요약: Lab(`a*`, `b*`) + HSV(`S`, `V`) 색공간 정규화 후 영상별 K-means 군집화 → 면적 비율 조건 내 평균 `a*`(+ 개선 실험에서는 밝기 `V` 비중) 최대 군집 선택 → 모폴로지 열림·닫힘 정제
- 검증 세트에서 확정한 파라미터:
  - 기본 (`classical/outputs/tune/best_params.json`): `n_clusters=3`, `min_area_ratio=0.0`, `max_area_ratio=0.8`, `kernel_size=15`, `value_weight=0.0` (seed=42)
  - 개선 (`classical/outputs/improved/tune/best_params.json`): `n_clusters=4`, `min_area_ratio=0.0`, `max_area_ratio=0.8`, `kernel_size=9`, `value_weight=1.0` (seed=42)

### 2.2 U-Net (담당: 강승태)
- 모델: `segmentation_models_pytorch.Unet` (`encoder_name="resnet34"`, `encoder_weights="imagenet"`)
- 학습 조건: 
- 체크포인트 선정 및 이진화 임계값: 
- 파라미터 수: 

### 2.3 DeepLabv3+ (담당: 강현구)
- 모델: `segmentation_models_pytorch.DeepLabV3Plus` (`encoder_name="resnet34"`, `encoder_weights="imagenet"`)
- 입력 정규화: ImageNet 평균 `(0.485, 0.456, 0.406)` / 표준편차 `(0.229, 0.224, 0.225)`
- 학습 조건: Batch size 16 (`drop_last=True`), 30 Epochs, AdamW (`lr=1e-4`, `weight_decay=1e-4`), CosineAnnealingLR, AMP(FP16)
- 체크포인트 선정: 검증 세트(`val`) 평균 Dice가 가장 높은 모델 저장 (Baseline BCE: Epoch 23 / val Dice 0.8844, 개선 BCE+Dice: Epoch 19 / val Dice 0.8872)
- 이진화 임계값: 검증 세트(`val`)에서만 최적 임계값 선택 (Baseline BCE: `0.45`, 개선 BCE+Dice: `0.40`)
- 파라미터 수: `22,437,457` (전체 학습 가능, 약 22.44M)

---

## 3. 정량 평가 결과 (Kvasir-SEG 테스트 150장)

> `metrics.py` 및 `benchmark.py` 기준, 동일 장비에서 측정한 결과를 각자 기입해 주세요.

| 방법 | 실행 장치 | 전·후처리 범위 | 파라미터 수 | Mean IoU | Mean Dice | 처리 시간 (ms/img) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| 고전 기법 (기본: Lab/HSV + K-means) | CPU (macOS arm64, 10스레드) | 256×256 리사이즈·RGB 변환~모폴로지 | - | 0.2486 | 0.3611 | 18.01 |
| 고전 기법 (개선: `value_weight=1.0`) | CPU (macOS arm64, 10스레드) | 256×256 리사이즈·RGB 변환~모폴로지 | - | 0.2680 | 0.3862 | 23.48 |
| U-Net (ResNet-34) | | | | | | |
| DeepLabv3+ (ResNet-34, Baseline BCE) | Colab CUDA GPU | 리사이즈, ImageNet 정규화, 이진화(0.45) | 22,437,457 | 0.8041 | 0.8758 | 13.18 |
| DeepLabv3+ (ResNet-34, BCE+Dice) | Colab CUDA GPU | 리사이즈, ImageNet 정규화, 이진화(0.40) | 22,437,457 | **0.8262** | **0.8937** | **11.52** |

---

## 4. 정성 평가 (성공 사례 및 실패 사례)

> 원본 / 정답 / 고전 기법 / U-Net / DeepLabv3+ 예측 결과를 나란히 배치해 주세요.

### 4.1 성공 사례 (3장 이상)
- DeepLabv3+ (BCE+Dice) 기준 상위 3장 시각화: `DeepLabv3+/outputs/improved_bce_dice/success_cases.png` (Baseline: `DeepLabv3+/outputs/baseline_bce/success_cases.png`)
- 합본 그림 및 분석 (담당자 기입): 

### 4.2 실패 사례 (3장 이상)
- DeepLabv3+ (BCE+Dice) 기준 하위 3장 시각화: `DeepLabv3+/outputs/improved_bce_dice/failure_cases.png` (Baseline: `DeepLabv3+/outputs/baseline_bce/failure_cases.png`)
- 합본 그림 및 분석 (담당자 기입): 

---

## 5. 실패 분석 및 개선 실험

### 5.1 오분할 원인 분석
- **고전 기법 (장정훈)**: 검증 세트 150장에서 최종 고전 기법(개선 후)의 주된 오분할은 과분할이다. K-means가 색(`a*`, `b*`, `S`, `V`)만으로 픽셀을 묶어 용종과 색이 비슷한 주변 점막이 같은 군집에 들어가므로, 평균 정밀도 0.347·재현율 0.740, 예측 면적 41.5%(정답 17.8%)로 넓게 잡는다. 예측 면적이 정답의 2배를 넘는 과분할이 85장(Dice 0.296)으로 가장 많았고, 용종의 30% 미만만 찾은 놓침이 10장(Dice 0.076)이었다. 용종이 작을수록 성능이 낮아(면적 5% 미만 0.110, 5~20% 0.324, 20% 이상 0.621) 큰 색 군집 하나를 고르는 방식의 한계가 드러났다.
  - **세 방법 비교 (같은 검증 이미지)**: U-Net·DeepLabv3+는 고전 기법이 과분할한 85장에서 Dice 0.898·0.902, 면적 5% 미만의 작은 용종에서 0.891·0.888로 이를 해결했다. 정답 마스크로 모양·경계까지 학습해 정밀도 0.919·0.918, 예측 면적 16.5%·16.8%로 정답 면적에 가깝다. 반면 경계가 흐리고 넓게 퍼진 병변, 창백한 용종, 용종이 여러 개인 사진에서는 뚜렷하게 튀어나온 부분만 잡아 두 모델 모두 Dice 0.5 미만인 사진이 5장 있었고, 그중 3장은 넓게 잡는 고전 기법이 더 높았다. (`analysis/outputs/failure_summary.json`, `val_per_image_scores.csv`)
- **U-Net (강승태 기입)**: 
- **DeepLabv3+ (강현구)**: `BCEWithLogitsLoss` 단독 학습 시 배경 픽셀 비중이 큰 소형 용종에서 경계가 뭉개지거나 과소 분할되는 경향 확인.

### 5.2 개선 가설 및 실험 결과
- **DeepLabv3+ 개선 가설**: 픽셀 단위 손실(`BCE`)에 영역 겹침을 직접 최적화하는 `Soft Dice Loss`를 결합(`BCEDiceLoss`)하고, 검증 세트에서 최적 임계값을 조정하면 소형 용종 및 경계 분할 성능이 향상될 것이다.
- **고전 기법 개선 가설 (장정훈)**: 학습 세트에서 용종이 배경보다 밝은 사진(`V`, 91.9%)이 더 붉은 사진(`a*`, 78.4%)보다 많으므로, 군집 선택 점수를 `a*`에서 `a* + value_weight × V`로 바꾸면 붉지만 어두운 장벽 대신 용종 군집을 더 잘 고를 것이다. 검증 세트에서 연결 요소로 가장 큰 영역만 남기기(0.4029), 좌표 특징 추가(0.361~0.397), 선택 영역 재분할(0.3593), GrabCut 정제(0.3980)와 비교해 가장 높았다(0.4096, 개선 전 0.4015). 이어서 `value_weight` 후보 {0, 0.5, 1, 2}를 포함한 5,040개 조합을 검증 세트로 튜닝해 `k=4, kernel=9, value_weight=1.0`을 선택했다(검증 Dice 0.4119). 테스트 Dice는 0.3611 → 0.3862로 올랐고, 검증 세트에서 정밀도는 0.318 → 0.347로 올랐으나 재현율은 0.838 → 0.740으로 내려가 창백한 용종을 놓치는 경우가 늘었다.
- **기타 모델 개선 내용 (담당자 기입)**: 

| 모델 설정 | 검증 최적 임계값 / 주요 파라미터 | Test IoU | Test Dice | ms/img | 비고 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 고전 기법 (개선 전: 기본) | `k=3, kernel=15, value_weight=0.0` | 0.2486 | 0.3611 | 18.01 | `classical/outputs/test` |
| 고전 기법 (개선 후: `V` 비중 추가) | `k=4, kernel=9, value_weight=1.0` | 0.2680 (+0.0194) | 0.3862 (+0.0251) | 23.48 | `classical/outputs/improved/test` |
| U-Net (개선 전 / 후) | | | | | |
| DeepLabv3+ (개선 전: BCE) | 0.45 | 0.8041 | 0.8758 | 13.18 | 베이스라인 (Epoch 23) |
| DeepLabv3+ (개선 후: BCE+Dice) | 0.40 | **0.8262** (+0.0221) | **0.8937** (+0.0179) | 11.52 | 개선 적용 (Epoch 19) |

---

## 6. 확장 실험: CVC-ClinicDB 외부 일반화 평가

Kvasir-SEG에서 학습·확정한 세 방법을 외부 공개 데이터셋인 CVC-ClinicDB에 추가 학습 없이 그대로 적용해 일반화 성능을 비교한다.

| 방법 | Kvasir-SEG Test IoU | Kvasir-SEG Test Dice | CVC-ClinicDB IoU | CVC-ClinicDB Dice |
| :--- | :---: | :---: | :---: | :---: |
| 고전 기법 (개선: `value_weight=1.0`) | 0.2680 | 0.3862 | 0.2110 | 0.3072 |
| U-Net (ResNet-34) | 0.8317 | 0.8944 | 0.7208 | 0.8029 |
| DeepLabv3+ (ResNet-34, BCE+Dice) | 0.8262 | 0.8937 | 0.7187 | 0.8047 |

- **데이터**: CVC-ClinicDB 전체 612장(384×288, PNG, Hugging Face 사본 `berkaytrhn/cvc-clinicdb`). 학습·튜닝에는 쓰지 않았다.
- **조건**: 파라미터와 임계값(고전 기법 `best_params.json`, U-Net 0.5, DeepLabv3+ 0.4)을 Kvasir-SEG에서 확정한 값 그대로 쓰고, 전처리는 `dataset.py`와 같게 256×256으로 맞췄다. 재학습·재튜닝은 하지 않았다. (`analysis/evaluate_cvc.py`, 결과 `analysis/outputs/cvc_summary.json`, U-Net의 Kvasir 수치는 같은 런타임 실행 결과 `analysis/outputs/timing_same_device.json`)
- **결과**: 처음 보는 병원 영상에서 세 방법 모두 Dice가 떨어졌다. 두 딥러닝 모델은 약 0.09(상대 약 10%), 고전 기법은 약 0.08(상대 약 20%) 낮아졌으며, 딥러닝이 여전히 고전 기법보다 크게 앞섰다. 고전 기법의 개선(`V` 비중 추가) 효과는 CVC-ClinicDB에서 거의 사라졌다(개선 전 0.3058 → 개선 후 0.3072).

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
- **사용 도구**: DeepLabv3+ 학습·평가 파이프라인 및 보고서 초안 작성 보조
- **고전 기법·실패 분석 (장정훈)**: Claude Code로 고전 기법·비교 스크립트 초안 작성, 검증 튜닝·테스트 평가·실패 분석 실행, 보고서 문장 초안 작성. Codex CLI로 고전 기법 코드 리뷰. Aside로 Colab에서 비교 스크립트 실행(검증 예측, 같은 기기 처리 시간 측정).
- **외부 코드 출처**: `segmentation_models_pytorch` (`DeepLabV3Plus`, `Unet`) 공식 API 활용

"""고전 기법(개선 전·후), U-Net, DeepLabv3+를 같은 조건에서 비교한다.

1. 검증 세트: 방법별 사진별 점수 → val_per_image_scores.csv, 실패 유형·용종 크기별 요약 → failure_summary.json
   실패 분석은 검증 세트로만 한다.
2. 테스트 세트: 같은 기기에서 처리 시간과 점수 → timing_same_device.json
   파라미터와 임계값은 이미 정한 값을 그대로 쓰고, 테스트 세트로 아무것도 고르지 않는다.

실행 (레포 루트, GPU 권장):
python -m analysis.compare_methods --data-root /path/Kvasir-SEG --unet-ckpt unet.pth --deeplab-ckpt deeplab.pth
"""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from statistics import fmean

import cv2 as cv
import numpy as np
import segmentation_models_pytorch as smp
import torch

from benchmark import benchmark_image_time
from classical.method import ClassicalParams, predict_mask, predict_mask_from_raw
from dataset import KvasirDataset
from metrics import score_mask, score_masks

# DeepLabv3+ 폴더는 이름에 +가 있어 패키지로 import할 수 없으므로 경로를 추가한다.
sys.path.append("DeepLabv3+")
from model import build_deeplabv3plus
from model import predict_mask as predict_deep_mask
from model import predict_mask_from_raw as predict_deep_mask_from_raw


# U-Net은 임계값을 조정하지 않아 AGENTS.md의 기본값 0.5를 쓴다.
UNET_THRESHOLD = 0.5
DEEPLAB_SUMMARY = Path("DeepLabv3+/outputs/improved_bce_dice/test_summary.json")
CLASSICAL_PARAMS = {
    "classical_before": Path("classical/outputs/tune/best_params.json"),
    "classical_after": Path("classical/outputs/improved/tune/best_params.json"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="압축을 푼 Kvasir-SEG 폴더")
    parser.add_argument("--unet-ckpt", required=True, help="U-Net 가중치(.pth)")
    parser.add_argument("--deeplab-ckpt", required=True, help="DeepLabv3+ 개선 모델 가중치(.pth)")
    parser.add_argument("--output-dir", default="analysis/outputs")
    parser.add_argument("--warmup", type=int, default=5, help="시간 측정 전 예열 횟수")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--timing-name", default="timing_same_device.json")
    return parser.parse_args()


def load_model(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def build_methods(args, device):
    """방법 이름마다 (256×256 RGB 예측 함수, 원본 BGR 예측 함수, 시간 측정 장치)를 만든다."""
    methods = {}
    for name, params_path in CLASSICAL_PARAMS.items():
        params = ClassicalParams(**json.loads(params_path.read_text()))
        methods[name] = (
            lambda rgb, p=params: predict_mask(rgb, p),
            lambda bgr, p=params: predict_mask_from_raw(bgr, p),
            "cpu",
        )

    # 두 딥러닝 모델은 전처리(ImageNet 정규화)가 같아서 DeepLabv3+의 예측 함수를 함께 쓴다.
    unet = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    deeplab = build_deeplabv3plus(encoder_name="resnet34", encoder_weights=None)
    deeplab_threshold = json.loads(DEEPLAB_SUMMARY.read_text())["threshold"]
    for name, model, checkpoint_path, threshold in (
        ("unet", unet, args.unet_ckpt, UNET_THRESHOLD),
        ("deeplab", deeplab, args.deeplab_ckpt, deeplab_threshold),
    ):
        model = load_model(model, checkpoint_path, device)
        methods[name] = (
            lambda rgb, m=model, t=threshold: predict_deep_mask(rgb, m, device, threshold=t),
            lambda bgr, m=model, t=threshold: predict_deep_mask_from_raw(bgr, m, device, threshold=t),
            device.type,
        )
    return methods, deeplab_threshold


def score_validation(dataset, methods):
    """검증 사진마다 방법별 IoU·Dice와 정밀도·재현율·면적 비율을 계산한다."""
    rows = []
    for (image_path, _), (image_rgb, target) in zip(dataset.samples, dataset):
        target_pixels = np.count_nonzero(target)
        for name, (predict, _, _) in methods.items():
            prediction = predict(image_rgb)
            overlap = np.count_nonzero(prediction & target)
            rows.append({
                "image": image_path.name,
                "method": name,
                **score_mask(prediction, target),
                "precision": overlap / max(np.count_nonzero(prediction), 1),
                "recall": overlap / target_pixels if target_pixels else None,
                "pred_area_ratio": prediction.mean(),
                "gt_area_ratio": target.mean(),
            })
    return rows


def failure_type(row):
    """고전 기법 결과 한 행을 성공·놓침·과분할·기타로 나눈다."""
    if row["gt_area_ratio"] == 0:
        return "empty_target"
    if row["dice"] >= 0.7:
        return "success"
    if row["recall"] < 0.3:
        return "missed"
    if row["pred_area_ratio"] > 2 * row["gt_area_ratio"]:
        return "over_segmented"
    return "other"


def polyp_size(row):
    if row["gt_area_ratio"] == 0:
        return "empty_target"
    if row["gt_area_ratio"] < 0.05:
        return "small_under_5pct"
    if row["gt_area_ratio"] < 0.2:
        return "medium_5_to_20pct"
    return "large_over_20pct"


def summarize_failures(rows, methods):
    """최종 고전 기법(개선 후)의 실패 유형과 용종 크기로 사진을 묶고, 묶음마다 방법별 평균 Dice를 낸다."""
    dice = {(row["image"], row["method"]): row["dice"] for row in rows}
    classical_rows = [row for row in rows if row["method"] == "classical_after"]
    summary = {}
    for grouping, group_of in (("failure_type", failure_type), ("polyp_size", polyp_size)):
        groups = {}
        for row in classical_rows:
            groups.setdefault(group_of(row), []).append(row["image"])
        summary[grouping] = {
            group: {"num_images": len(images), **{m: fmean(dice[i, m] for i in images) for m in methods}}
            for group, images in groups.items()
        }
    return summary


def measure_test(dataset, methods, warmup):
    """같은 기기에서 방법별 테스트 점수와 이미지당 처리 시간을 잰다."""
    raw_images = [cv.imread(str(image_path), cv.IMREAD_COLOR) for image_path, _ in dataset.samples]
    targets = [target for _, target in dataset]
    results = {}
    for name, (_, predict_raw, device_type) in methods.items():
        timing = benchmark_image_time(predict_raw, raw_images, device=device_type, warmup=warmup)
        scores = score_masks([predict_raw(image) for image in raw_images], targets)
        results[name] = {
            "mean_iou": scores["mean_iou"],
            "mean_dice": scores["mean_dice"],
            "mean_ms_per_image": timing["mean_ms_per_image"],
            "device": device_type,
        }
    return results


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    methods, deeplab_threshold = build_methods(args, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = score_validation(KvasirDataset(args.data_root, "val"), methods)
    with (output_dir / "val_per_image_scores.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "failure_summary.json").write_text(
        json.dumps(summarize_failures(rows, methods), indent=2), encoding="utf-8"
    )

    results = {
        "methods": measure_test(KvasirDataset(args.data_root, "test"), methods, args.warmup),
        "settings": {
            "timed_pipeline": "원본 BGR → 256×256 리사이즈·RGB 변환 → 예측 → 0/1 마스크 (디스크 읽기 제외)",
            "warmup": args.warmup,
            "unet_threshold": UNET_THRESHOLD,
            "deeplab_threshold": deeplab_threshold,
            "classical_params": {name: str(path) for name, path in CLASSICAL_PARAMS.items()},
        },
        "runtime": {
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "opencv": cv.__version__,
        },
    }
    (output_dir / args.timing_name).write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["methods"], indent=2))


if __name__ == "__main__":
    main()

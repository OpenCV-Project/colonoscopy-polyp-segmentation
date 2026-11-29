"""Kvasir-SEG에서 확정한 네 방법을 CVC-ClinicDB 612장에 그대로 적용해 일반화 성능을 잰다.

다시 학습하거나 튜닝하지 않는다. 파라미터와 임계값은 compare_methods.py와 같다.
전처리는 dataset.py와 같게 사진은 256×256(INTER_AREA), 마스크는 밝기 128 이상을 1로 바꾼 뒤 INTER_NEAREST로 줄인다.

실행 (레포 루트):
python -m analysis.evaluate_cvc --cvc-root /path/CVC-ClinicDB --unet-ckpt unet.pth --deeplab-ckpt deeplab.pth
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from analysis.compare_methods import build_methods
from dataset import IMAGE_SIZE
from metrics import score_masks


IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvc-root", required=True, help="Original/, Ground Truth/ 폴더가 있는 CVC-ClinicDB 폴더")
    parser.add_argument("--unet-ckpt", required=True, help="U-Net 가중치(.pth)")
    parser.add_argument("--deeplab-ckpt", required=True, help="DeepLabv3+ 개선 모델 가중치(.pth)")
    parser.add_argument("--output-dir", default="analysis/outputs")
    return parser.parse_args()


def image_files(folder):
    """확장자를 뺀 파일 이름 → 경로. 사진과 마스크의 확장자가 달라도 짝을 맞추려고 이름으로 찾는다."""
    return {p.stem: p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}


def load_cvc(cvc_root):
    """이름이 같은 사진·정답 마스크 쌍을 읽어 256×256 RGB 사진과 0/1 마스크 목록으로 돌려준다."""
    image_paths = image_files(Path(cvc_root) / "Original")
    mask_paths = image_files(Path(cvc_root) / "Ground Truth")
    if image_paths.keys() != mask_paths.keys():
        raise ValueError(f"사진 {len(image_paths)}장과 정답 마스크 {len(mask_paths)}장의 이름이 맞지 않습니다.")

    images, masks = [], []
    for name in sorted(image_paths):
        image = cv.imread(str(image_paths[name]), cv.IMREAD_COLOR)
        mask = cv.imread(str(mask_paths[name]), cv.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise OSError(f"사진 또는 정답 마스크를 읽을 수 없습니다. {name}")
        image = cv.resize(image, IMAGE_SIZE, interpolation=cv.INTER_AREA)
        images.append(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        mask = (mask >= 128).astype(np.uint8)
        masks.append(cv.resize(mask, IMAGE_SIZE, interpolation=cv.INTER_NEAREST))
    return images, masks


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods, _ = build_methods(args, device)
    images, masks = load_cvc(args.cvc_root)

    results = {}
    for name, (predict, _, _) in methods.items():
        scores = score_masks([predict(image) for image in images], masks)
        results[name] = {"mean_iou": scores["mean_iou"], "mean_dice": scores["mean_dice"]}

    summary = {"dataset": "CVC-ClinicDB", "num_images": len(images), "methods": results}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cvc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

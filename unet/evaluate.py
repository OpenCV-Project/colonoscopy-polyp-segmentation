import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch

UNET_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNET_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import KvasirDataset
from metrics import score_masks
from unet.config import load_config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def save_training_curves(history_path, save_path):
    data = json.loads(Path(history_path).read_text(encoding="utf-8"))
    hist = data["history"]
    epochs = [h["epoch"] for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    axes[0].plot(epochs, [h["train_loss"] for h in hist], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, [h["val_loss"] for h in hist], label="Val Loss", marker="s", markersize=3)
    axes[0].axvline(data["best_epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({data['best_epoch']})")
    axes[0].set_title("U-Net (ResNet-34) Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_dice"] for h in hist], label="Val Dice", color="tab:green", marker="o", markersize=3)
    axes[1].plot(epochs, [h["val_iou"] for h in hist], label="Val IoU", color="tab:orange", marker="s", markersize=3)
    axes[1].axvline(data["best_epoch"], color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({data['best_epoch']})")
    axes[1].set_title(f"Validation Metrics (Best Val Dice: {data['best_val_dice']:.4f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def plot_case_grid(records, title_prefix, save_path):
    n = len(records)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Input Image", "Ground Truth", "U-Net Prediction", "Overlay (GT:Green / Pred:Red)"]

    for row, rec in enumerate(records):
        imgs = [rec["img_vis"], rec["gt"], rec["pred"], rec["overlay"]]
        for col in range(4):
            ax = axes[row, col]
            ax.imshow(imgs[col], cmap="gray" if col in [1, 2] else None)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold")
            if col == 2:
                ax.set_xlabel(f"{title_prefix} #{rec['idx']} | Dice: {rec['dice']:.4f} | IoU: {rec['iou']:.4f}", fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def evaluate_and_export(cfg, args):
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    loss_mode = train_cfg["loss_mode"]
    threshold = model_cfg["threshold"]

    history_path = args.history or args.checkpoint.with_name(
        f"unet_resnet34_{loss_mode}_history.json"
    )
    history = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.is_file()
        else {}
    )
    if args.history is not None and not history_path.is_file():
        raise FileNotFoundError(history_path)

    test_ds = KvasirDataset(
        args.data_root, "test", csv_path=args.splits, augment=False
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    model = smp.Unet(
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=None,
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["classes"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    records = []
    with torch.inference_mode():
        for idx in range(len(test_ds)):
            rgb, gt = test_ds[idx]
            img_vis = rgb.astype(np.float32) / 255.0
            normalized = (img_vis - IMAGENET_MEAN) / IMAGENET_STD
            tensor = torch.from_numpy(normalized).permute(2, 0, 1).contiguous()

            logits = model(tensor.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits[0, 0]).cpu().numpy() >= threshold)
            pred = pred.astype(np.uint8)

            overlay = img_vis.copy()
            overlay[gt == 1] = overlay[gt == 1] * 0.5 + [0.0, 0.8, 0.0]
            overlay[pred == 1] = overlay[pred == 1] * 0.5 + [0.9, 0.1, 0.0]
            records.append({
                "idx": idx, "img_vis": img_vis,
                "gt": gt, "pred": pred, "overlay": overlay,
            })

    scores = score_masks(
        [record["pred"] for record in records],
        [record["gt"] for record in records],
    )
    for record, item in zip(records, scores["per_image"], strict=True):
        record.update(item)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "test_per_image_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["index", "dice", "iou"])
        for record in records:
            writer.writerow([
                record["idx"],
                f"{record['dice']:.6f}",
                f"{record['iou']:.6f}",
            ])

    loss_label = {
        "bce": "BCE",
        "bce_dice": "BCE + Per-Image Soft Dice Loss",
    }.get(loss_mode, loss_mode)
    summary = {
        "model": "U-Net (ResNet-34, ImageNet)",
        "loss": loss_label,
        "scheduler": "CosineAnnealingLR",
        "drop_last": True,
        "amp": train_cfg["use_amp"],
        "epochs": train_cfg["epochs"],
        "best_epoch": checkpoint.get("epoch", history.get("best_epoch")),
        "best_val_dice": checkpoint.get("val_dice", history.get("best_val_dice")),
        "test_mean_iou": scores["mean_iou"],
        "test_mean_dice": scores["mean_dice"],
        "num_test_images": len(records),
    }
    (out_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    ranked = sorted(records, key=lambda record: record["dice"], reverse=True)
    plot_case_grid(ranked[:4], "Success", out_dir / "success_cases.png")
    plot_case_grid(ranked[-4:][::-1], "Failure", out_dir / "failure_cases.png")

    if history:
        save_training_curves(history_path, out_dir / "training_curves.png")
    else:
        print("학습 로그가 없어 training_curves.png 생성은 건너뜀.")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="U-Net 테스트 평가")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "splits.csv")
    parser.add_argument("--config", type=Path, default=UNET_DIR / "config.json")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate_and_export(load_config(args.config), args)


if __name__ == "__main__":
    main()

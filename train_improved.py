"""天气图像分类训练脚本。

运行示例：
    python train_improved.py --epochs 30
    python train_improved.py --no-mixup --export-onnx
    python train_improved.py --resume results/model_best.pth

产出（均在 results/）：
    model_best.pth          最佳权重（含元数据，兼容旧版纯 state_dict 读取）
    training_log.csv        每轮 loss / F1 / 学习率
    training_curves.png     loss 与 F1 曲线
    test_metrics.json       测试集分类报告与混淆矩阵
    confusion_matrix.png    混淆矩阵图
    model.onnx              ONNX 导出（--export-onnx）
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    BATCH_SIZE, DATA_DIR, EARLY_STOP, EPOCHS, IMAGE_SIZE, LR, LABEL_SMOOTHING,
    MEAN, MIXUP_ALPHA, RESULTS_DIR, SEED, STD, TEST_SIZE, TRAIN_SIZE, UNFREEZE_SCHEDULE,
    VAL_SIZE, WEIGHT_DECAY,
)
from model import WeatherModel, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Train EfficientNet-B3 weather classifier")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--patience", type=int, default=EARLY_STOP)
    p.add_argument("--train-size", type=float, default=TRAIN_SIZE)
    p.add_argument("--val-size", type=float, default=VAL_SIZE)
    p.add_argument("--test-size", type=float, default=TEST_SIZE)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--mixup-alpha", type=float, default=MIXUP_ALPHA)
    p.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    p.add_argument("--no-mixup", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 预训练权重（离线/快速验证用）")
    p.add_argument("--resume", type=Path, default=None, help="从 checkpoint 恢复权重")
    p.add_argument("--export-onnx", action="store_true")
    return p.parse_args()


def seed_everything(seed: int):
    """固定所有随机源，保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split(targets, train_size, val_size, test_size, seed):
    """分层划分 train / val / test，保持各类比例。"""
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "划分比例之和必须为 1"
    n = len(targets)
    idx = np.arange(n)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1 - train_size, random_state=seed)
    train_idx, rest_idx = next(sss1.split(idx, targets))

    # 剩余部分再切为 val / test
    test_ratio_in_rest = test_size / (val_size + test_size)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio_in_rest, random_state=seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(rest_idx)), targets[rest_idx]))
    return train_idx, rest_idx[val_rel], rest_idx[test_rel]


def train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.08),
        transforms.RandomGrayscale(p=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def mixup_data(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def unfreeze_layers(model, num_layers):
    """num_layers <= 0 表示解冻全部 backbone 卷积层。"""
    features = list(model.backbone.features.children())
    start = max(0, len(features) - num_layers) if num_layers > 0 else 0
    for child in features[start:]:
        for p in child.parameters():
            p.requires_grad = True


def apply_lr(optimizer, scheduler, lr):
    """同步修改 optimizer 与 scheduler 的基准学习率。

    原脚本只改 optimizer.param_groups['lr']，随后 scheduler.step() 会用
    base_lrs 重新计算并覆盖，导致解冻时的降学习率实际失效。
    """
    for group in optimizer.param_groups:
        group["lr"] = lr
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [lr for _ in scheduler.base_lrs]
    if hasattr(scheduler, "T_cur"):
        scheduler.T_cur = 0  # 重启余弦周期，从新学习率开始衰减


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds, labels = [], []
    for inputs, target in loader:
        inputs, target = inputs.to(device), target.to(device)
        outputs = model(inputs)
        total_loss += criterion(outputs, target).item()
        preds.extend(outputs.argmax(1).cpu().numpy())
        labels.extend(target.cpu().numpy())
    preds, labels = np.array(preds), np.array(labels)
    return (total_loss / len(loader), f1_score(labels, preds, average="macro"),
            accuracy_score(labels, preds), preds, labels)


def plot_curves(log_path, out_path):
    with open(log_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    epochs = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(epochs, [float(r["train_loss"]) for r in rows], label="train")
    ax[0].plot(epochs, [float(r["val_loss"]) for r in rows], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(epochs, [float(r["val_f1"]) for r in rows], label="val F1")
    ax[1].plot(epochs, [float(r["val_acc"]) for r in rows], label="val acc")
    ax[1].set_title("Metrics"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_confusion(cm, classes, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def export_onnx(model, path, device):
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    torch.onnx.export(
        model, dummy, str(path), input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
    )
    print(f"ONNX 已导出: {path}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    print(f"device={device} | seed={args.seed}")

    full = ImageFolder(root=str(args.data_dir))
    classes = full.classes
    class_to_idx = full.class_to_idx
    targets = np.array(full.targets)
    train_idx, val_idx, test_idx = stratified_split(
        targets, args.train_size, args.val_size, args.test_size, args.seed
    )

    def make_ds(transform, indices):
        ds = ImageFolder(root=str(args.data_dir), transform=transform)
        return Subset(ds, indices)

    loaders = {
        "train": DataLoader(make_ds(train_transform(), train_idx), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.num_workers),
        "val": DataLoader(make_ds(eval_transform(), val_idx), batch_size=args.batch_size,
                          shuffle=False, num_workers=args.num_workers),
        "test": DataLoader(make_ds(eval_transform(), test_idx), batch_size=args.batch_size,
                           shuffle=False, num_workers=args.num_workers),
    }
    for name, loader in loaders.items():
        print(f"{name:5s}: {len(loader.dataset):4d} 张 | 分布 {np.bincount(targets[{'train': train_idx, 'val': val_idx, 'test': test_idx}[name]]).tolist()}")

    # 类别权重只用训练集统计，避免验证/测试信息泄漏
    train_targets = targets[train_idx]
    counts = np.bincount(train_targets, minlength=len(classes))
    weights = len(train_targets) / (len(classes) * counts)
    class_weight = torch.tensor(weights, dtype=torch.float, device=device)
    print(f"类别权重(仅训练集): {weights.round(3).tolist()}")

    model = WeatherModel(num_classes=len(classes), pretrained=not args.no_pretrained).to(device)
    start_epoch = 0
    if args.resume:
        state, _ = load_checkpoint(args.resume, device)
        model.load_state_dict(state)
        start_epoch = int(_.get("epoch", 0))
        print(f"已从 {args.resume} 恢复（epoch={start_epoch}）")

    # 只冻结特征提取部分；分类头必须保持可训练
    for p in model.backbone.features.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=8, T_mult=2, eta_min=1e-6
    )

    log_path = out_dir / "training_log.csv"
    best_path = out_dir / "model_best.pth"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_f1", "val_acc", "lr"])

    best_f1, patience = 0.0, 0
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        if epoch in UNFREEZE_SCHEDULE:
            num_layers, lr = UNFREEZE_SCHEDULE[epoch]
            unfreeze_layers(model, num_layers)
            apply_lr(optimizer, scheduler, lr)
            print(f">>> epoch {epoch+1}: 解冻 {'全部' if num_layers == 0 else f'最后 {num_layers} 层'}，lr={lr:.2e}")

        model.train()
        train_loss = 0.0
        for inputs, target in tqdm(loaders["train"], desc=f"Epoch {epoch+1}/{args.epochs}"):
            inputs, target = inputs.to(device), target.to(device)
            if not args.no_mixup:
                inputs, y_a, y_b, lam = mixup_data(inputs, target, args.mixup_alpha)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = (mixup_criterion(criterion, outputs, y_a, y_b, lam)
                    if not args.no_mixup else criterion(outputs, target))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        val_loss, val_f1, val_acc, _, _ = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss /= len(loaders["train"])
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{val_f1:.4f}", f"{val_acc:.4f}", f"{lr_now:.2e}"])
        print(f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_F1={val_f1*100:.2f}% | val_acc={val_acc*100:.2f}% | lr={lr_now:.2e}")

        if val_f1 > best_f1:
            best_f1, patience = val_f1, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": classes,
                "class_to_idx": class_to_idx,
                "epoch": epoch + 1,
                "val_f1": val_f1,
                "val_acc": val_acc,
                "normalization": {"mean": MEAN, "std": STD, "image_size": IMAGE_SIZE},
                "args": vars(args),
            }, best_path)
            print(f">>> 保存最佳权重，val_F1={best_f1*100:.2f}%")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"早停：连续 {patience} 轮未提升")
                break

    print(f"训练耗时 {time.time()-t0:.0f}s | 最佳 val_F1={best_f1*100:.2f}%")
    plot_curves(log_path, out_dir / "training_curves.png")

    # 用最佳权重在独立测试集上做最终评估
    best_model, _ = load_checkpoint(best_path, device)
    test_loss, test_f1, test_acc, preds, labels = evaluate(
        best_model, loaders["test"], criterion, device
    )
    report = classification_report(labels, preds, target_names=classes,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))
    metrics = {
        "test_loss": test_loss, "test_f1_macro": test_f1, "test_accuracy": test_acc,
        "best_val_f1": best_f1, "classes": classes, "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    plot_confusion(cm, classes, out_dir / "confusion_matrix.png")
    print(f"测试集: F1={test_f1*100:.2f}% | acc={test_acc*100:.2f}%")

    if args.export_onnx:
        export_onnx(best_model, out_dir / "model.onnx", device)


if __name__ == "__main__":
    main()

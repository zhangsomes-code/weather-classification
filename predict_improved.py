"""天气分类推理脚本：单图 / 批量 / 置信度 / TTA / 命令行入口。

命令行示例：
    python predict_improved.py --image path/to/img.jpg
    python predict_improved.py --dir path/to/images --output preds.csv
    python predict_improved.py --image img.jpg --no-tta --top 2

代码调用（向后兼容）：
    import predict_improved
    predict_improved.predict(cv2.imread("img.jpg"))  -> "sunny"
    predict_improved.predict_with_confidence(X)      -> {"label": ..., "confidence": ..., "probs": {...}}
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

from config import CHECKPOINT, IMAGE_SIZE, MEAN, STD
from model import load_checkpoint

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=4)
def _get_model(checkpoint_path=str(CHECKPOINT)):
    """全局只加载一次权重；key 为权重路径，切换权重自动重建。"""
    return load_checkpoint(checkpoint_path, DEVICE)


def _base_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def tta_transforms(x_rgb, enabled=True):
    """TTA：原图 + 水平翻转（+ 两种轻微缩放），返回 tensor 列表。"""
    h, w = x_rgb.shape[:2]
    crops = [x_rgb, cv2.flip(x_rgb, 1)]
    if enabled and h > 16 and w > 16:
        m = 8
        center = x_rgb[m:h - m, m:w - m]
        crops += [center, cv2.flip(center, 1)]
    tf = _base_transform()
    return [tf(c).unsqueeze(0).to(DEVICE) for c in crops]


def predict_with_confidence(X, checkpoint_path=str(CHECKPOINT), use_tta=True, top=1):
    """X: cv2.imread 读入的 BGR 图 (H,W,3)。返回标签、置信度与各类概率。"""
    if X is None:
        raise ValueError("图片为空或路径不正确")
    model, meta = _get_model(str(checkpoint_path))
    classes = meta["classes"]
    x_rgb = cv2.cvtColor(X, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        probs = []
        for t in tta_transforms(x_rgb, enabled=use_tta):
            probs.append(model(t).softmax(dim=1))
        avg = torch.stack(probs).mean(dim=0).cpu().numpy()[0]

    order = np.argsort(avg)[::-1][:max(1, top)]
    result = {
        "label": classes[int(order[0])],
        "confidence": float(avg[order[0]]),
        "probs": {classes[i]: float(avg[i]) for i in order},
    }
    return result


def predict(X):
    """向后兼容旧接口：只返回标签字符串。"""
    return predict_with_confidence(X)["label"]


def predict_file(path, checkpoint_path=str(CHECKPOINT), use_tta=True, top=1):
    X = cv2.imread(str(path))
    result = predict_with_confidence(X, checkpoint_path, use_tta, top)
    result["file"] = str(path)
    return result


def parse_args():
    p = argparse.ArgumentParser(description="Weather classification inference")
    p.add_argument("--image", type=Path, help="单张图片路径")
    p.add_argument("--dir", type=Path, help="批量预测目录（递归）")
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--output", type=Path, help="批量结果保存路径 .csv 或 .json")
    p.add_argument("--no-tta", action="store_true", help="关闭 TTA，仅用原图")
    p.add_argument("--top", type=int, default=1, help="输出 top-k 类别")
    p.add_argument("--ext", default="jpg,jpeg,png,bmp", help="批量扫描的扩展名")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.image and not args.dir:
        raise SystemExit("需指定 --image 或 --dir")

    use_tta = not args.no_tta
    if args.image:
        result = predict_file(args.image, args.checkpoint, use_tta, args.top)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return

    exts = {("." + e.strip().lower().lstrip(".")) for e in args.ext.split(",")}
    files = [p for p in args.dir.rglob("*") if p.suffix.lower() in exts]
    print(f"找到 {len(files)} 张图片")
    rows = []
    for path in files:
        try:
            r = predict_file(path, args.checkpoint, use_tta, args.top)
        except Exception as e:
            r = {"file": str(path), "label": "ERROR", "confidence": 0.0,
                 "probs": {}, "error": str(e)[:120]}
        rows.append(r)
        print(f"{r['label']:8s} {r['confidence']:.3f}  {path}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".json":
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        else:
            with open(args.output, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["file", "label", "confidence", "probs"])
                for r in rows:
                    w.writerow([r["file"], r["label"], f"{r['confidence']:.4f}",
                                json.dumps(r["probs"], ensure_ascii=False)])
        print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()

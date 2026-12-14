"""数据集质量检查：可打开性、尺寸、格式、重复图、类别分布。

    python check_data.py [--data-dir ...] [--json report.json]
只报告，不删除任何文件。
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from config import DATA_DIR, IMAGE_SIZE


def parse_args():
    p = argparse.ArgumentParser(description="Check image dataset quality")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--json", type=Path, default=None, help="保存 JSON 报告")
    return p.parse_args()


def main():
    args = parse_args()
    class_counts = Counter()
    sizes, formats = Counter(), Counter()
    bad, hashes = [], defaultdict(list)

    files = sorted(p for p in args.data_dir.rglob("*") if p.is_file())
    for path in files:
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                sizes[im.size] += 1
                formats[im.format] += 1
                if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                    bad.append({"file": str(path), "issue": f"尺寸 {im.size} != {(IMAGE_SIZE, IMAGE_SIZE)}"})
            class_counts[path.parent.name] += 1
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            hashes[digest].append(str(path))
        except Exception as e:
            bad.append({"file": str(path), "issue": f"无法打开: {e}"})

    duplicates = [v for v in hashes.values() if len(v) > 1]
    report = {
        "total_files": len(files),
        "class_distribution": dict(class_counts),
        "size_distribution": {str(k): v for k, v in sizes.items()},
        "format_distribution": dict(formats),
        "bad_files": bad,
        "duplicate_groups": duplicates,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已保存: {args.json}")


if __name__ == "__main__":
    main()

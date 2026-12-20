"""Convert official CrowdHuman ODGT full-body labels into one-class YOLO data."""

import argparse
import json
import os
import shutil
from pathlib import Path

from PIL import Image


def box(record, w, h):
    if record["tag"] != "person" or record.get("extra", {}).get("ignore"):
        return None
    x, y, width, height = record["fbox"]
    a, b = max(x, 0), max(y, 0)
    c, d = min(x + width, w), min(y + height, h)
    if c <= a or d <= b:
        return None
    return f"0 {(a + c) / (2 * w)} {(b + d) / (2 * h)} {(c - a) / w} {(d - b) / h}"


def convert(root, out):
    ids = set()
    for split in ["train", "val"]:
        images = out / "images" / split
        labels = out / "labels" / split
        for folder in [images, labels]:
            folder.mkdir(parents=True, exist_ok=False)
        with (root / f"annotation_{split}.odgt").open() as f:
            for line in f:
                entry = json.loads(line)
                key = entry["ID"]
                if not key or Path(key).name != key or key in ids:
                    raise ValueError("Invalid or repeated image ID")
                ids.add(key)
                source = root / "Images" / (key + ".jpg")
                with Image.open(source) as im:
                    lines = [box(r, *im.size) for r in entry["gtboxes"]]
                try:
                    os.link(source, images / source.name)
                except OSError:
                    shutil.copyfile(source, images / source.name)
                (labels / (key + ".txt")).write_text("\n".join(filter(None, lines)))
    (out / "data.yaml").write_text(
        json.dumps(
            dict(
                path=str(out.resolve()),
                train="images/train",
                val="images/val",
                names=["person"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/raw/CrowdHuman"))
    args = parser.parse_args()
    convert(args.source, args.out)

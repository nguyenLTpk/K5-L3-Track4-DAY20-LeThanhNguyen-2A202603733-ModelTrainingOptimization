r"""Gắn mã nguồn vào tên ảnh construction-ppe để prepare_data.py --group chia tập không rò rỉ.

    python tools/group_ppe.py --src /content/datasets/construction-ppe --out data/ppe_src
    python tools/prepare_data.py --source data/ppe_src --name ppe --group "^((?:tpl|cam)\d+)_"
    python tools/group_ppe.py --check data/ppe

Vì sao cần: bản construction-ppe tháng 11/2026 có 707 ảnh sinh tự động (ultralytics-ppe-nov2026-NNN) lặp theo
50 mẫu. Các ảnh có cùng NNN mod 50 thường chung người, xe hoặc bố cục. Năm ảnh source-* chụp từ cùng một camera cổng.
Chia ngẫu nhiên từng ảnh sẽ đưa ảnh cùng mẫu vào cả train lẫn val/test, làm điểm val cao giả.
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from common import images_in, load_yaml

TEMPLATES = 50
# Cùng camera cổng: tìm bằng dHash (khoảng cách 24-48/256 bit), sau đó xác nhận bằng mắt.
GATE_CAMERA = {
    "source-3978abe9cfed5d8a5faa5a98dfe4b00a", "source-efc23273c04e007083114c0f217335f0",
    "source-9e10b0409f922546c35b276eb5a5756e", "source-40471b5afe759eb420a90db737aa9a93",
    "source-9ec80cefaef867295b0c9b5b6c7757c8",
}


def prefix(stem: str) -> str:
    if stem in GATE_CAMERA:
        return "cam01_"
    m = re.fullmatch(r"ultralytics-ppe-nov2026-(\d+)", stem)
    return f"tpl{int(m[1]) % TEMPLATES:02d}_" if m else ""


def dhash(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (512, 512))
        g = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((17, 16), Image.LANCZOS), float)
    return (g[:, 1:] > g[:, :-1]).ravel()


def build(src: Path, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"đã có {out}. Xoá hoặc chọn --out khác.")
    names = load_yaml(src / "data.yaml")["names"]
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    groups = Counter()
    for image in images_in(src / "images"):
        p = prefix(image.stem)
        groups[p or image.stem] += 1
        shutil.copy2(image, out / "images" / (p + image.name))
        label = src / "labels" / image.parent.name / (image.stem + ".txt")
        shutil.copy2(label, out / "labels" / (p + label.name))
    ordered = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    (out / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
    print(f"{sum(groups.values())} ảnh, {len(groups)} nhóm nguồn, nhóm lớn nhất {max(groups.values())} ảnh -> {out}")


def check(data: Path, limit: int) -> None:
    """In số ảnh / số box từng lớp mỗi split và dừng nếu còn nhóm hay ảnh gần trùng nằm ở hai split."""
    names = load_yaml(data / "data.yaml")["names"]
    files, boxes = [], {}
    for split in ("train", "val", "test"):
        images = images_in(data / "images" / split)
        files += [(split, f) for f in images]
        boxes[split] = Counter(int(line.split()[0]) for f in images
                               for line in (data / "labels" / split / (f.stem + ".txt")).read_text().splitlines())
        print(f"{split:5s} {len(images)} ảnh, {sum(boxes[split].values())} box")
    for k, n in names.items():
        print(f"  {n:10s}" + "".join(f"{boxes[s][k]:6d}" for s in boxes))
    where = {}
    for split, f in files:
        m = re.match(r"((?:tpl|cam)\d+)_", f.name)
        if m and where.setdefault(m[1], split) != split:
            raise SystemExit(f"RÒ RỈ: nhóm {m[1]} nằm ở cả {where[m[1]]} và {split}")
    h = np.stack([dhash(f) for _, f in files])
    near = [(int((h[i] != h[j]).sum()), files[i], files[j]) for i in range(len(h))
            for j in np.where((h[i] != h[i + 1:]).sum(1) <= limit)[0] + i + 1 if files[i][0] != files[j][0]]
    for d, a, b in near:
        print(f"gần trùng (dHash {d}): {a[0]}/{a[1].name}  {b[0]}/{b[1].name}")
    if near:
        raise SystemExit("RÒ RỈ: còn ảnh gần trùng giữa hai split")
    print(f"OK: không nhóm nào nằm ở hai split, không cặp ảnh nào khác split có dHash <= {limit}/256")


def leak(src: Path) -> None:
    """Đếm ảnh val/test cùng nhóm với train nếu chia ngẫu nhiên từng ảnh (mặc định của prepare_data.py, seed 0)."""
    origin = {re.sub(r"^(tpl|cam)\d+_", "", p.stem).casefold(): p.stem.split("_")[0] if "_" in p.stem else None
              for p in images_in(src / "images")}
    keys = sorted(origin)
    random.Random(0).shuffle(keys)
    a, b = round(len(keys) * 0.6), round(len(keys) * 0.2)
    train = {origin[k] for k in keys[:a]} - {None}
    for name, part in (("val", keys[a:a + b]), ("test", keys[a + b:])):
        print(f"chia ngẫu nhiên từng ảnh: {sum(origin[k] in train for k in part)}/{len(part)} ảnh {name} cùng nhóm với train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="thư mục construction-ppe gốc (có data.yaml, images/, labels/)")
    ap.add_argument("--out", type=Path, default=Path("data/ppe_src"))
    ap.add_argument("--check", type=Path, help="data/<tên> đã chia: kiểm rò rỉ và in phân bố lớp")
    ap.add_argument("--leak", type=Path, help="data/ppe_src: đo rò rỉ nếu chia ngẫu nhiên từng ảnh")
    ap.add_argument("--limit", type=int, default=60, help="khoảng cách dHash (trên 256) coi là gần trùng")
    a = ap.parse_args()
    if a.check:
        check(a.check, a.limit)
    elif a.leak:
        leak(a.leak)
    elif a.src:
        build(a.src, a.out)
    else:
        ap.error("cần --src, --check hoặc --leak")


if __name__ == "__main__":
    main()

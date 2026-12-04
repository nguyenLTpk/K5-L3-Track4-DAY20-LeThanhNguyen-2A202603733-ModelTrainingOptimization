r"""Tạo danh sách ảnh train cho hai phần cộng thêm: learning curve và Repeat Factor Sampling (RFS).

    python tools/make_lists.py            # cần data/ppe đã chia theo nhóm

- lc25 / lc50, seed 0-1: lấy 25% / 50% ảnh train theo NHÓM NGUỒN (giữ trọn nhóm, tập 25% nằm trong tập 50%).
  Seed khác nhau lấy tập con khác nhau, nên dao động gồm cả may rủi khi chọn ảnh.
- rfs, seed 0-2: lặp ảnh có lớp hiếm theo Gupta, Dollár, Girshick (LVIS, CVPR 2019, arXiv:1908.03195):
  r(lớp) = max(1, sqrt(t / f(lớp))), f = tỷ lệ ảnh chứa lớp, r(ảnh) = max r(lớp) trong ảnh.
  Bài gốc làm tròn ngẫu nhiên lại ở mỗi epoch; ở đây làm tròn một lần theo seed và giữ cố định cả run.
Val không đổi. Ghi data/ppe/lists/<tên>_s<seed>.{txt,yaml}.
"""
from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter, defaultdict

from common import LAB, images_in, load_yaml, save_yaml

DATA = LAB / "data/ppe"


def write(name: str, images: list, cfg: dict) -> None:
    out = DATA / "lists"
    out.mkdir(exist_ok=True)
    (out / f"{name}.txt").write_text("".join(p.as_posix() + "\n" for p in images), encoding="utf-8")
    save_yaml({"path": DATA.as_posix(), "train": f"lists/{name}.txt", "val": "images/val", "names": cfg["names"]},
              out / f"{name}.yaml")
    print(f"{name}: {len(images)} dòng, {len(set(images))} ảnh khác nhau")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t", type=float, default=0.5, help="ngưỡng tần suất t của RFS")
    a = ap.parse_args()
    cfg = load_yaml(DATA / "data.yaml")
    images = images_in(DATA / "images/train")

    groups = defaultdict(list)
    for p in images:
        m = re.match(r"((?:tpl|cam)\d+)_", p.name)
        groups[m[1] if m else p.stem].append(p)
    for seed in (0, 1):
        keys = sorted(groups)
        random.Random(100 + seed).shuffle(keys)
        for pct in (25, 50):
            chosen = []
            for k in keys:
                if len(chosen) >= len(images) * pct / 100:
                    break
                chosen += groups[k]
            write(f"lc{pct}_s{seed}", sorted(chosen), cfg)

    has = {p: {int(line.split()[0]) for line in (DATA / "labels/train" / f"{p.stem}.txt").read_text().splitlines()}
           for p in images}
    freq = Counter(c for s in has.values() for c in s)
    r = {c: max(1.0, math.sqrt(a.t * len(images) / n)) for c, n in freq.items()}
    print("r(lớp):", {cfg["names"][c]: round(v, 2) for c, v in sorted(r.items()) if v > 1})
    for seed in (0, 1, 2):
        rng = random.Random(200 + seed)
        out = []
        for p in images:
            x = max((r[c] for c in has[p]), default=1.0)
            out += [p] * (int(x) + (rng.random() < x - int(x)))
        write(f"rfs_s{seed}", out, cfg)


if __name__ == "__main__":
    main()

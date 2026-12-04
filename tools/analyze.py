"""Phân tích lỗi trên VAL: AP từng lớp, recall theo cỡ vật, ms/ảnh và ảnh lỗi trước/sau.

    python tools/analyze.py base_s0 hires_s0 big_s0 nomos_s0 --errors base_s0 big_s0

Cỡ vật = căn bậc hai diện tích box khi cạnh dài của ảnh là 640 px (cùng một thước cho mọi run).
Một nhãn được tính là bắt đúng khi có dự đoán cùng lớp, IoU >= 0.5, confidence >= --conf.
Ghi figures/analysis_val.json và các hình trong figures/. Không đọc tập test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import LAB, RUNS, images_in, load_yaml, read_json

DATA = LAB / "data/ppe/data.yaml"
BINS = [("<16", 0, 16), ("16-32", 16, 32), ("32-96", 32, 96), (">96", 96, 1e9)]
FIGS = LAB / "figures"
# Ảnh val được xem ở phần chẩn đoán base_s0: hai ảnh sót nhiều vật nhỏ và một ảnh sót no_goggle dù mặt lớn.
ERRORS = [("source-b1fefd20600e005c88cb47ae2e41b8a6", (0.40, 0.17, 0.55, 0.38)),
          ("source-93168c9434209cfd03d41783e32cd24a", None),
          ("tpl05_ultralytics-ppe-nov2026-555", None)]


def labels(image: Path, w: int, h: int):
    a = np.loadtxt(LAB / "data/ppe/labels/val" / (image.stem + ".txt"), ndmin=2)
    xy, wh = a[:, 1:3] * [w, h], a[:, 3:5] * [w, h]
    return a[:, 0].astype(int), np.concatenate([xy - wh / 2, xy + wh / 2], 1)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def hits(result, image: Path):
    h, w = result.orig_shape
    cls, box = labels(image, w, h)
    pb, pc = result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)
    m = iou(box, pb) >= 0.5 if len(pb) else np.zeros((len(box), 0), bool)
    ok = (m & (pc[None] == cls[:, None])).any(1) if len(pb) else np.zeros(len(box), bool)
    side = np.sqrt((box[:, 2:] - box[:, :2]).prod(1)) * 640 / max(h, w)
    return cls, box, ok, side


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--errors", nargs=2, metavar=("TRƯỚC", "SAU"), help="vẽ ảnh lỗi của hai run cạnh nhau")
    ap.add_argument("--name", default="analysis_val", help="tên file kết quả trong figures/")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    FIGS.mkdir(exist_ok=True)
    names = load_yaml(DATA)["names"]
    images = images_in(LAB / "data/ppe/images/val")
    out, models = {}, {}
    for run in a.runs:
        model = models[run] = YOLO(str(RUNS / run / "weights/best.pt"))
        size = int(read_json(RUNS / run / "eval_val.json")["imgsz"])
        r = model.val(data=str(DATA), split="val", imgsz=size, conf=0.001, plots=False, verbose=False,
                      project=str(RUNS / "_val"), name=f"{run}_analyze", exist_ok=True)
        ap_cls = {names[int(c)]: round(float(r.box.maps[int(c)]), 4) for c in r.box.ap_class_index}
        for f in images[:20]:  # khởi động trước khi đo thời gian
            model.predict(f, imgsz=size, conf=a.conf, verbose=False)
        ms, side, ok, cls = [], [], [], []
        for f in images:
            p = model.predict(f, imgsz=size, conf=a.conf, verbose=False)[0]
            ms.append(sum(p.speed.values()))
            c, _, o, s = hits(p, f)
            cls.append(c), ok.append(o), side.append(s)
        ok, side = np.concatenate(ok), np.concatenate(side)
        rec = {n: [round(float(ok[(side >= lo) & (side < hi)].mean()), 4), int(((side >= lo) & (side < hi)).sum())]
               for n, lo, hi in BINS}
        out[run] = {"imgsz": size, "ap50_95_per_class": ap_cls, "recall_by_size": rec, "conf": a.conf,
                    "median_ms_per_image_batch1": round(float(np.median(ms)), 2),
                    "params_M": round(sum(x.numel() for x in model.model.parameters()) / 1e6, 2)}
        print(run, json.dumps(out[run], ensure_ascii=False), flush=True)
    (FIGS / f"{a.name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    colors = ["#718096", "#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), dpi=130, width_ratios=[1, 2])
    w = 0.8 / len(out)
    for j, (run, d) in enumerate(out.items()):
        x = np.arange(len(BINS)) + (j - (len(out) - 1) / 2) * w
        ax[0].bar(x, [d["recall_by_size"][n][0] for n, *_ in BINS], w * 0.92, color=colors[j], label=run)
        x = np.arange(len(names)) + (j - (len(out) - 1) / 2) * w
        ax[1].bar(x, [d["ap50_95_per_class"].get(n, 0) for n in names.values()], w * 0.92, color=colors[j])
    n_box = next(iter(out.values()))["recall_by_size"]
    ax[0].set_xticks(range(len(BINS)), [f"{n} px\n({n_box[n][1]} box)" for n, *_ in BINS], fontsize=8)
    ax[0].set_title(f"val recall by object size (conf {a.conf}, IoU 0.5)", fontsize=10)
    ax[1].set_xticks(range(len(names)), names.values(), rotation=30, ha="right", fontsize=8)
    ax[1].set_title("val AP50-95 per class", fontsize=10)
    ax[0].legend(fontsize=7)
    for x in ax:
        x.grid(axis="y", alpha=0.25)
        x.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(FIGS / f"{a.name}.png")

    for stem, crop in ERRORS if a.errors else []:
        f = next(p for p in images if p.stem == stem)
        panels = []
        for run in a.errors:
            p = models[run].predict(f, imgsz=out[run]["imgsz"], conf=a.conf, verbose=False)[0]
            cls, box, ok, _ = hits(p, f)
            im = Image.open(f).convert("RGB")
            W, H = im.size
            x0, y0, x1, y1 = [v * s for v, s in zip(crop or (0, 0, 1, 1), (W, H, W, H))]
            k = 900 / (x1 - x0)
            im = im.crop((int(x0), int(y0), int(x1), int(y1))).resize((900, round((y1 - y0) * k)))
            d = ImageDraw.Draw(im)
            for c, b, o in zip(cls, box, ok):
                q = [(b[0] - x0) * k, (b[1] - y0) * k, (b[2] - x0) * k, (b[3] - y0) * k]
                d.rectangle(q, outline=(40, 200, 80) if o else (255, 40, 40), width=2)
                if not o:
                    d.text((q[0] + 2, q[1] - 12), names[int(c)], fill=(255, 40, 40))
            d.rectangle((0, 0, 260, 18), fill="black")
            d.text((5, 3), f"{run}: bat dung {ok.sum()}/{len(ok)} nhan", fill="white")
            panels.append(im)
            print(stem, run, f"{ok.sum()}/{len(ok)}")
        sheet = Image.new("RGB", (1810, panels[0].height), "white")
        sheet.paste(panels[0], (0, 0))
        sheet.paste(panels[1], (910, 0))
        sheet.save(FIGS / f"error_{stem.split('-')[-1][:8]}.jpg", quality=82)


if __name__ == "__main__":
    main()

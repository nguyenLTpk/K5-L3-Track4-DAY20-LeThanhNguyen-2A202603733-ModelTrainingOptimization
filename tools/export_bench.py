"""Export model chốt sang ONNX / OpenVINO FP32 / OpenVINO INT8 rồi so mAP, recall và ms/ảnh trên VAL, cùng CPU.

    python tools/export_bench.py runs/big_s0

- INT8 hiệu chuẩn bằng ảnh TRAIN (Ultralytics mặc định lấy val, tức là tập dùng để đo), không dùng test.
- ms/ảnh: batch 1, CPU, trung vị trên toàn bộ val sau 20 ảnh khởi động, gồm tiền xử lý + suy luận + hậu xử lý.
- Recall theo lớp và cỡ vật: confidence = ngưỡng đã chốt trong threshold.json, IoU 0.5.
Ghi runs/<run>/eval_val_<định dạng>.json (qua evaluate.py) và figures/export_bench.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from analyze import BINS, DATA, FIGS, hits
from calibrate import at, pick
from common import LAB, images_in, load_yaml, read_json, save_yaml


def size_mb(p: Path) -> float:
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    return round(sum(f.stat().st_size for f in files) / 1e6, 1)


def main() -> None:
    from ultralytics import YOLO

    run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/big_s0")
    best = run / "weights/best.pt"
    conf = read_json(run / "threshold.json")["chosen"]["conf"]
    cfg = load_yaml(DATA)
    calib = DATA.parent / "calib_train.yaml"
    save_yaml({**cfg, "val": cfg["train"]}, calib)
    calib_cfg = load_yaml(calib)
    calib_cfg.pop("test", None)
    save_yaml(calib_cfg, calib)

    paths = {"pt": best}
    paths["onnx"] = Path(YOLO(str(best)).export(format="onnx", imgsz=640, device="cpu"))
    paths["ovfp32"] = Path(YOLO(str(best)).export(format="openvino", imgsz=640, device="cpu"))
    paths["ovint8"] = Path(YOLO(str(best)).export(format="openvino", imgsz=640, device="cpu", int8=True, data=str(calib)))

    names = cfg["names"]
    images = images_in(LAB / "data/ppe/images/val")
    out = {}
    for tag, path in paths.items():
        subprocess.run([sys.executable, "tools/evaluate.py", str(path if tag != "pt" else run), "--data", str(DATA),
                        "--imgsz", "640", "--device", "cpu", "--tag", tag], cwd=LAB, check=True)
        e = read_json(run / f"eval_val_{tag}.json")
        c = e["curves"]
        i, _ = pick(c, "recall", 0.75)
        fixed = int(np.argmin(np.abs(np.array(c["conf"]) - conf)))
        model = YOLO(str(path), task="detect")
        for f in images[:20]:
            model.predict(f, imgsz=640, conf=conf, device="cpu", verbose=False)
        total, infer, ok, cls, side = [], [], [], [], []
        for f in images:
            p = model.predict(f, imgsz=640, conf=conf, device="cpu", verbose=False)[0]
            total.append(sum(p.speed.values())), infer.append(p.speed["inference"])
            k, _, o, s = hits(p, f)
            ok.append(o), cls.append(k), side.append(s)
        ok, cls, side = map(np.concatenate, (ok, cls, side))
        out[tag] = {
            "file": str(path), "size_MB": size_mb(path), "map50_95": round(e["map50_95"], 4), "map50": round(e["map50"], 4),
            "at_locked_threshold": at(c, fixed), "rechosen_recall_0.75": at(c, i),
            "ms_median": round(float(np.median(total)), 1), "ms_p95": round(float(np.percentile(total, 95)), 1),
            "ms_inference_median": round(float(np.median(infer)), 1),
            "recall_by_size": {n: round(float(ok[(side >= lo) & (side < hi)].mean()), 4) for n, lo, hi in BINS},
            "recall_by_class": {n: round(float(ok[cls == j].mean()), 4) for j, n in names.items()},
        }
        print(tag, json.dumps(out[tag]), flush=True)
    import platform
    cpu = next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
               platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    import os
    FIGS.mkdir(exist_ok=True)
    (FIGS / "export_bench.json").write_text(json.dumps({"cpu": cpu, "cores": os.cpu_count(), "conf": conf, "models": out},
                                                       indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

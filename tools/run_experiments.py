"""Chạy các run trong bảng thí nghiệm của REPORT: train rồi đo trên val, cùng một cấu hình chung.

    python tools/run_experiments.py base_s0
    python tools/run_experiments.py wsd_s0 base_s1

Mỗi cấu hình chỉ đổi MỘT yếu tố so với base. Run đã xong được dùng lại (--reuse), nên chạy lại lệnh là an toàn.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
DATA = "data/ppe/data.yaml"
# optimizer và lr0 đặt tay cho mọi run: optimizer=auto bỏ qua lr0.
COMMON = {"model": "yolo26n.pt", "epochs": 30, "imgsz": 640, "batch": 16, "optimizer": "AdamW", "lr0": 0.002,
          "cache": "ram", "workers": 2}
# tên: (tham số riêng của tools/train.py, tham số Ultralytics đổi so với COMMON)
EXPERIMENTS: dict[str, tuple[list[str], dict]] = {
    "base": ([], {}),
    # Giả thuyết viết sau khi chẩn đoán base_s0 và trước khi chạy các run dưới đây:
    # H1: recall của vật < 16 px chỉ 0.245 (24% số box), vật lớn > 0.93 -> ảnh 640 làm mất chi tiết.
    "hires": ([], {"imgsz": 960}),
    # H2: train loss còn cao, không overfit -> model n (2.5M tham số) quá nhỏ.
    "big": ([], {"model": "yolo26s.pt"}),
    # H3: mAP tốt nhất ở epoch cuối, val loss còn giảm -> chưa hội tụ ở 30 epoch.
    "long": ([], {"epochs": 60}),
    # H4: lịch linear giảm LR ngay sau warmup -> giữ LR cao lâu hơn (WSD) rồi mới giảm.
    "wsd": (["--schedule", "wsd", "--decay", "0.2"], {}),
    # H5: mosaic ghép 4 ảnh làm vật nhỏ còn nhỏ hơn -> tắt mosaic giúp vật nhỏ.
    "nomos": ([], {"mosaic": 0.0}),
}
BIG = {"model": "yolo26s.pt"}
# PHẦN CỘNG THÊM: chạy sau khi đã chốt big và đã đo test. Chỉ đo trên val, không đổi cấu hình chốt, không đo lại test.
# Mọi cấu hình dưới đây so với big. Quy tắc viết trước khi chạy:
# B1 Tìm LR trong ngân sách 5 run ngắn: 10 epoch, seed 0, warmup và close_mosaic thu ngắn theo tỷ lệ. LR có
#    val mAP50-95 cao nhất được chạy lại đủ 30 epoch ở 3 seed ghép cặp với big. Nếu LR thắng là 0.002 thì giữ big.
LRS = {"05": 0.0005, "10": 0.001, "20": 0.002, "40": 0.004, "80": 0.008}
for k, lr in LRS.items():
    EXPERIMENTS[f"scr{k}"] = ([], {**BIG, "lr0": lr, "epochs": 10, "warmup_epochs": 1, "close_mosaic": 3})
    if lr != COMMON["lr0"]:
        EXPERIMENTS[f"lr{k}"] = ([], {**BIG, "lr0": lr})
# B2 Repeat Factor Sampling (ngoài menu, LVIS 2019), giả thuyết: no_goggle kém vì hiếm -> lặp ảnh có lớp hiếm giúp
#    lớp hiếm. ~764 dòng/epoch thay vì 597, nên 24 epoch để tổng số bước gần bằng 30 epoch của big.
EXPERIMENTS["rfs"] = ([], {**BIG, "data": "data/ppe/lists/rfs_s{seed}.yaml", "epochs": 24})
# B3 Learning curve: 25% / 50% ảnh train, số epoch tăng tỷ lệ nghịch để số bước cập nhật xấp xỉ bằng big.
EXPERIMENTS["lc25"] = ([], {**BIG, "data": "data/ppe/lists/lc25_s{seed}.yaml", "epochs": 120, "warmup_epochs": 12,
                            "close_mosaic": 40, "patience": 0})
EXPERIMENTS["lc50"] = ([], {**BIG, "data": "data/ppe/lists/lc50_s{seed}.yaml", "epochs": 60, "warmup_epochs": 6,
                            "close_mosaic": 20, "patience": 0})
# Quy tắc chốt (đặt trước): val mAP50-95 cao nhất ở seed 0 và recall không thấp hơn base.
# Sau đó chạy ghép cặp seed 1 và 2 cho base và cấu hình chốt.


def tool(name: str, *args: str) -> None:
    cmd = [sys.executable, "-u", f"tools/{name}.py", *args]
    print("$", "python", *cmd[2:], flush=True)
    subprocess.run(cmd, cwd=LAB, check=True)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__ + "\nCấu hình: " + ", ".join(EXPERIMENTS))
    for run in sys.argv[1:]:
        m = re.fullmatch(r"(\w+)_s(\d+)", run)
        if not m or m[1] not in EXPERIMENTS:
            raise SystemExit(f"{run}: cần dạng <cấu hình>_s<seed>, cấu hình thuộc {list(EXPERIMENTS)}")
        flags, change = EXPERIMENTS[m[1]]
        kv = {"data": DATA, **COMMON, **change, "seed": m[2]}
        kv["data"] = kv["data"].format(seed=m[2])
        tool("train", "--name", run, "--reuse", *flags, *(f"{k}={v}" for k, v in kv.items()))
        tool("evaluate", f"runs/{run}", "--data", DATA, "--reuse", *(["--preview"] if m[2] == "0" else []))


if __name__ == "__main__":
    main()

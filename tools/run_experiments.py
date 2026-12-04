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
}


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
        kv = {**COMMON, **change, "seed": m[2]}
        tool("train", "--name", run, "--reuse", *flags, f"data={DATA}", *(f"{k}={v}" for k, v in kv.items()))
        tool("evaluate", f"runs/{run}", "--data", DATA, "--reuse", *(["--preview"] if m[2] == "0" else []))


if __name__ == "__main__":
    main()

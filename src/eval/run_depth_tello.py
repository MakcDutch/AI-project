"""Запуск моделей глибини на валідаційних кадрах Tello.

Використовує ті самі обгортки, що й жовтнева валідація на телефоні
(src/depth_models), тож результати телефона і Tello можна порівнювати напряму.
Фокусна відстань береться з калібрування Tello.

Запуск з кореня репозиторію (потрібні torch, depth_anything_3 і доступ до ваг):
    python src/eval/run_depth_tello.py
    python src/eval/run_depth_tello.py --models da3          # лише одна модель

Результат: results/tello_depth/<модель>__<кадр>.npz  (глибина в метрах, float16)
           results/tello_depth/manifest.json             (час, пристрій, версії)
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.intrinsics import load_focal  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frames", default="data/tello/val_frames")
ap.add_argument("--calib", default="results/calib_tello_960.json")
ap.add_argument("--out", default="results/tello_depth")
ap.add_argument("--models", default="da3,metric3d", help="через кому: da3, metric3d")
ap.add_argument("--device", default=None, help="cuda / cpu (за замовчуванням — cuda, якщо є)")
args = ap.parse_args()

frames_dir, out = ROOT / args.frames, ROOT / args.out
out.mkdir(parents=True, exist_ok=True)
calib = ROOT / args.calib
with open(frames_dir / "frames.csv", newline="", encoding="utf-8") as f:
    frames = list(csv.DictReader(f))


def make(name):
    if name == "da3":
        from depth_models.da3 import DA3Metric
        return DA3Metric(device=args.device)
    if name == "metric3d":
        from depth_models.metric3d import Metric3D
        return Metric3D("metric3d_vit_small", device=args.device)
    sys.exit(f"Невідома модель: {name}")


manifest_path = out / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"runs": {}}

for name in [m.strip() for m in args.models.split(",") if m.strip()]:
    print(f"\n=== {name}: завантаження моделі ===")
    model = make(name)
    times = {}
    for i, fr in enumerate(frames, 1):
        bgr = cv2.imread(str(frames_dir / fr["image"]))
        if bgr is None:
            sys.exit(f"Не прочитано {fr['image']}")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w = rgb.shape[:2]
        fx = load_focal(calib, w, h)
        t0 = time.perf_counter()
        depth = np.asarray(model.predict(rgb, fx), dtype=np.float32)
        dt = time.perf_counter() - t0
        if depth.shape != (h, w):
            sys.exit(f"{name}/{fr['label']}: розмір глибини {depth.shape} ≠ кадру {(h, w)}")
        np.savez_compressed(out / f"{model.name}__{fr['label']}.npz", depth=depth.astype(np.float16))
        times[fr["label"]] = round(dt, 4)
        print(f"  [{i:2d}/{len(frames)}] {fr['label']:15s} {dt:6.2f} с   "
              f"центр {float(depth[h // 2, w // 2]):.2f} м   (рулетка {fr['distance_m']} м)")
    try:
        import torch
        dev = str(getattr(model, "device", "?"))
        tv = torch.__version__
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        dev, tv, gpu = "?", None, None
    manifest["runs"][model.name] = {
        "wrapper": name, "fx_px": round(fx, 2), "calibration": args.calib,
        "device": dev, "gpu": gpu, "torch": tv, "python": platform.python_version(),
        "frames": len(frames), "seconds_per_frame": times,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    del model

print(f"\nГотово: {out}")

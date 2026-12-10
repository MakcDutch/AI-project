"""Вибір одного чистого кадру на кожну позицію валідаційної зйомки Tello.

Скрипт захоплення знімає серію з 3 кадрів і зберігає найрізкіший як основний,
решту — в extra/. Але артефакти декодування H.264 (кольорові квадрати) теж
«різкі», тож на білій стіні критерій різкості може вибрати саме зіпсований кадр.

Тут критерій інший: сцена нерухома, отже чисті кадри серії майже збігаються,
а артефакт сильно відхиляється від їхньої медіани. Беремо кадр із найменшим
відхиленням (99.9-й перцентиль |кадр − медіана серії|).

    python src/validation/select_frames.py --height 0.75
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default="data/tello/validation", help="тека зі зйомкою (основні кадри + extra/)")
ap.add_argument("--out", default="data/tello/val_frames", help="куди покласти вибрані кадри")
ap.add_argument("--height", type=float, help="виміряна висота лінзи над підлогою, м (замінює значення зі списку)")
args = ap.parse_args()

src, out = Path(args.src), Path(args.out)
out.mkdir(parents=True, exist_ok=True)

# останній запис на кожну мітку (повторна зйомка перезаписує попередню)
shots = {}
with open(src / "shots_taken.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        shots[r["label"]] = r


def gray(path):
    return cv2.GaussianBlur(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32), (5, 5), 0)


rows = []
for label, r in shots.items():
    cands = [src / f"{label}.jpg"] + sorted((src / "extra").glob(f"{label}_*.jpg"))
    cands = [p for p in cands if p.exists()]
    if not cands:
        print(f"{label}: немає файлів, пропущено")
        continue
    g = [gray(p) for p in cands]
    med = np.median(np.stack(g), axis=0)
    dev = [float(np.percentile(np.abs(x - med), 99.9)) for x in g]
    best = int(np.argmin(dev))
    shutil.copyfile(cands[best], out / f"{label}.jpg")   # без перекодування
    rows.append({
        "image": f"{label}.jpg", "label": label, "distance_m": r["distance_m"], "target": r["target"],
        "height_m": f"{args.height:.2f}" if args.height else r["height_m"],
        "source": cands[best].relative_to(src).as_posix(),
        "deviation": f"{dev[best]:.1f}", "worst_deviation": f"{max(dev):.1f}",
    })
    flag = "   <- основний кадр мав артефакт" if best != 0 and dev[0] > 3 * dev[best] else ""
    print(f"{label:15s} обрано {cands[best].name:22s} відхилення {dev[best]:5.1f} (найгірше {max(dev):5.1f}){flag}")

with open(out / "frames.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\n{len(rows)} позицій -> {out}")

"""Калібрування камери за знімками шахівниці.

Телефон (як у жовтні, значення за замовчуванням):
    python src/calibration/calibrate.py
Tello:
    python src/calibration/calibrate.py --images data/tello/calibration \
        --out results/calib_tello_960.json --camera "DJI Tello"
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--images", default="data/calibration/from_camera_check", help="тека зі знімками шахівниці")
ap.add_argument("--out", default="results/calib_iphone_960.json", help="куди зберегти JSON")
ap.add_argument("--camera", default="smartphone (iPhone)", help="назва камери для JSON")
ap.add_argument("--pattern", default="7x7", help="внутрішні кути шахівниці, напр. 7x7")
ap.add_argument("--square-mm", type=float, default=52.0, help="розмір клітинки, мм")
ap.add_argument("--long-side", type=int, default=960, help="до якого довгого боку масштабувати")
args = ap.parse_args()

IMG_DIR = args.images
PATTERN = tuple(int(x) for x in args.pattern.lower().split("x"))
SQUARE_MM = args.square_mm
LONG_SIDE = args.long_side
OUT_JSON = args.out

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_MM
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints, imgpoints, used = [], [], []
size = None

for p in sorted(glob.glob(os.path.join(IMG_DIR, "*.*"))):
    img = cv2.imread(p)
    if img is None:
        continue
    h, w = img.shape[:2]
    s = LONG_SIDE / max(h, w)
    new_size = (round(w * s), round(h * s))
    if size is None:
        size = new_size
    elif new_size != size:
        print(f"missed; another size of photo {new_size}): {os.path.basename(p)}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        print(f"angles not found: {os.path.basename(p)}")
        continue

    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    objpoints.append(objp)
    imgpoints.append((corners * s).astype(np.float32))
    used.append(os.path.basename(p))

print(f"\nphotos used: {len(used)}, size: {size}")
if len(used) < 10:
    raise SystemExit("Too few succeed photos (at least 10-15 needed")

rms, K, dist, rvecs, tvecs, std_int, std_ext, per_view = cv2.calibrateCameraExtended(
    objpoints, imgpoints, size, None, None, flags=cv2.CALIB_FIX_K3)
errs = per_view.ravel()

print(f"fx = {K[0, 0]:.1f} ± {std_int[0, 0]:.1f}   fy = {K[1, 1]:.1f} ± {std_int[1, 0]:.1f}")
print(f"cx = {K[0, 2]:.1f} ± {std_int[2, 0]:.1f}   cy = {K[1, 2]:.1f} ± {std_int[3, 0]:.1f}")
print("distortion:", np.round(dist.ravel(), 4))
print(f"reprojection RMS: {rms:.3f} px; through photos: average {errs.mean():.3f}, "
      f"The worst {errs.max():.3f} ({used[int(np.argmax(errs))]})")

med = float(np.median(errs))
bad = [(n, e) for n, e in zip(used, errs) if e > max(2 * med, 0.5)]
if bad:
    print("Знімки з помилкою > 2× медіани (можна прибрати й перекалібрувати):")
    for n, e in sorted(bad, key=lambda t: -t[1]):
        print(f"  {n}: {e:.3f} px")

hfov = math.degrees(2 * math.atan(size[0] / (2 * K[0, 0])))
vfov = math.degrees(2 * math.atan(size[1] / (2 * K[1, 1])))
print(f"поле зору: {hfov:.1f}° по горизонталі, {vfov:.1f}° по вертикалі")

os.makedirs(os.path.dirname(OUT_JSON) or ".", exist_ok=True)
with open(OUT_JSON, "w") as f:
    json.dump({"camera": args.camera, "size": size, "K": K.tolist(), "dist": dist.ravel().tolist(),
               "rms": rms, "pattern": list(PATTERN), "square_mm": SQUARE_MM,
               "fov_deg": [round(hfov, 2), round(vfov, 2)],
               "per_view_rms": {n: round(float(e), 4) for n, e in zip(used, errs)},
               "images": used}, f, indent=2, ensure_ascii=False)
print("Saved:", OUT_JSON)
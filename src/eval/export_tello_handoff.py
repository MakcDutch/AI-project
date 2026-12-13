"""Моделі глибини на відео підльотів Tello -> пакети для replay-стенда.

Для кожного запису з data/tello/approach:
  1. проріджує відео (кожен N-й кадр, за замовчуванням 10, тобто ~3 кадри/с, плюс усі кадри з мітками),
     бо кожен кадр пакета — 2.7 МБ float32, а камеру котили повільно (~6 см/с);
  2. проганяє обрані моделі (обгортки src/depth_models) на кожному кадрі;
  3. зберігає пакет у форматі v1 з docs/software/TEAM_INTEGRATION_HANDOFF.md
     через PredictionExporter Марка;
  4. дописує сценарії в scenarios.json, який приймає `python -m tello_nav --manifest`.

Запуск з кореня репозиторію на машині з GPU і моделями:
    python src/eval/export_tello_handoff.py                       # усі записи, обидві моделі
    python src/eval/export_tello_handoff.py --models da3          # лише DA3
    python src/eval/export_tello_handoff.py --names approach_glass

Готові пакети не перераховуються. Якщо запуск обірвався посередині, скрипт
скаже, яку теку видалити.

Результат: outputs/tello_handoff/<запис>/{video.avi, timestamps.csv, marks.csv,
           <модель>/predictions.json, <модель>/depth/*.npy, <модель>/center.csv},
           outputs/tello_handoff/scenarios.json
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from calibration.intrinsics import load_focal  # noqa: E402
from tello_nav.replay.predictions import PredictionExporter  # noqa: E402
from tello_nav.replay.video import VideoReader  # noqa: E402

CALIBRATION_ID = "tello-960x720-2026-12-09"
CAMERA_ID = "dji-tello-team"

MODELS = {
    "da3": {
        "checkpoint_id": "depth-anything/DA3METRIC-LARGE",
        "checkpoint_revision": "huggingface-main-as-downloaded",
        "saturation_m": None,
        "preprocessing": {
            "description": "src/depth_models/da3.py: RGB->BGR PNG, DepthAnything3.inference "
                           "(internal resize of the library), metric = fx_proc * raw / 300 with "
                           "fx_proc = fx * raw_width / original_width, bilinear resize to original size",
        },
    },
    "metric3d": {
        "checkpoint_id": "yvanyin/metric3d:metric3d_vit_small",
        "checkpoint_revision": "torch-hub-main-as-downloaded",
        "saturation_m": 300.0,
        "preprocessing": {
            "description": "src/depth_models/metric3d.py: aspect-preserving resize into 616x1064, "
                           "pad with ImageNet mean, normalize mean/std, canonical focal 1000, "
                           "crop padding, bilinear resize to original size, clamp 0..300 m",
        },
    },
}


def make(kind, device):
    if kind == "da3":
        from depth_models.da3 import DA3Metric
        return DA3Metric(device=device)
    from depth_models.metric3d import Metric3D
    return Metric3D("metric3d_vit_small", device=device)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def decimate(src_dir, name, dst, every):
    """Кожен every-й кадр у новий MJPG (якість 100) з оригінальними часовими мітками."""
    video, times = src_dir / f"{name}.avi", src_dir / f"{name}_times.csv"
    out_video, out_times = dst / "video.avi", dst / "timestamps.csv"
    if out_video.exists() and out_times.exists():
        return out_video, out_times
    dst.mkdir(parents=True, exist_ok=True)
    marks = src_dir / f"{name}_marks.csv"
    # кадри з мітками (точна відстань) зберігаємо завжди, незалежно від проріджування
    mark_frames = {int(r["frame_index"]) for r in read_csv(marks)} if marks.exists() else set()
    writer, kept = None, []
    for frame in VideoReader(video, times):
        if frame.index % every and frame.index not in mark_frames:
            continue
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        if writer is None:
            h, w = bgr.shape[:2]
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"MJPG"), 30 / every, (w, h))
            writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 100)
        writer.write(bgr)
        kept.append((frame.index, frame.timestamp))
    if writer is None:
        sys.exit(f"{name}: відео порожнє")
    writer.release()
    with open(out_times, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "timestamp_s"])
        w.writerows((i, f"{t:.4f}") for i, (_, t) in enumerate(kept))
    with open(dst / "source_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "source_frame_index", "timestamp_s"])
        w.writerows((i, s, f"{t:.4f}") for i, (s, t) in enumerate(kept))
    if marks.exists():
        shutil.copyfile(marks, dst / "marks.csv")
    meta = src_dir / f"{name}_meta.json"
    if meta.exists():
        shutil.copyfile(meta, dst / "capture_meta.json")
    print(f"  {name}: {len(kept)} кадрів після проріджування (кожен {every}-й)")
    return out_video, out_times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="data/tello/approach")
    ap.add_argument("--names", default="", help="через кому; за замовчуванням усі записи в --videos")
    ap.add_argument("--models", default="da3,metric3d")
    ap.add_argument("--every", type=int, default=10,
                    help="брати кожен N-й кадр (кадри з мітками беруться завжди)")
    ap.add_argument("--calib", default="results/calib_tello_960.json")
    ap.add_argument("--out", default="outputs/tello_handoff")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pack", action="store_true",
                    help="лише запакувати --out у легкий zip без карт глибини (*.npy) і вийти")
    args = ap.parse_args()

    src_dir, out = ROOT / args.videos, ROOT / args.out
    if args.pack:
        import zipfile
        dst = out.with_name(out.name + "_light.zip")
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.suffix != ".npy":
                    z.write(p, p.relative_to(out.parent))
        print(f"Архів: {dst}  ({dst.stat().st_size / 1e6:.1f} МБ)")
        return
    names = [n.strip() for n in args.names.split(",") if n.strip()] or sorted(
        p.name[: -len("_times.csv")] for p in src_dir.glob("*_times.csv"))
    if not names:
        sys.exit(f"У {src_dir} немає записів (*_times.csv)")
    kinds = [m.strip() for m in args.models.split(",") if m.strip()]
    for k in kinds:
        if k not in MODELS:
            sys.exit(f"Невідома модель: {k}")

    out.mkdir(parents=True, exist_ok=True)
    calib = out / "calibration_tello_960.json"
    if not calib.exists():
        shutil.copyfile(ROOT / args.calib, calib)
    cal = json.loads(calib.read_text(encoding="utf-8"))
    w0, h0 = cal["size"]

    print("Проріджування відео:")
    sources = {n: decimate(src_dir, n, out / n, args.every) for n in names}

    for kind in kinds:
        todo = []
        for n in names:
            bundle = out / n / kind
            if (bundle / "predictions.json").exists():
                print(f"  {n}/{kind}: вже є, пропускаю")
            elif bundle.exists():
                sys.exit(f"{bundle} лишився від обірваного запуску. Видали цю теку і запусти ще раз.")
            else:
                todo.append(n)
        if not todo:
            continue
        print(f"\n=== {kind}: завантаження моделі ===")
        model = make(kind, args.device)
        spec = MODELS[kind]
        for n in todo:
            video, times = sources[n]
            frames = list(VideoReader(video, times))
            h, w = frames[0].rgb.shape[:2]
            if [w, h] != [w0, h0]:
                sys.exit(f"{n}: кадр {w}x{h}, а калібрування для {w0}x{h0}")
            fx = load_focal(calib, w, h)
            K = np.asarray(cal["K"], dtype=float).tolist()
            exporter = PredictionExporter(
                out / n / kind, scenario_id=n, frame_count=len(frames), video_path=video,
                model={"kind": kind, "name": model.name, "checkpoint_id": spec["checkpoint_id"],
                       "checkpoint_revision": spec["checkpoint_revision"], "origin": "pretrained"},
                calibration_path=calib, calibration_id=CALIBRATION_ID, camera_id=CAMERA_ID,
                calibration_status="verified", calibration_geometry="distorted",
                depth={"dtype": "float32", "units": "m", "convention": "optical_axis_z",
                       "invalid_values": "nonfinite_or_nonpositive", "saturation_m": spec["saturation_m"]},
            )
            rows, t_all = [], time.perf_counter()
            for i, frame in enumerate(frames):
                t0 = time.perf_counter()
                depth = np.asarray(model.predict(frame.rgb, fx), dtype=np.float32)
                dt = time.perf_counter() - t0
                if depth.shape != (h, w):
                    sys.exit(f"{n}/{kind}: розмір глибини {depth.shape} ≠ кадру {(h, w)}")
                exporter.add(frame, depth, camera_intrinsics=K, inference_focal_px=float(fx),
                             preprocessing={"input_color": "RGB", "output_alignment": "original_rgb",
                                            **spec["preprocessing"]},
                             inference_latency_s=round(dt, 4))
                c = depth[h // 2 - 3: h // 2 + 4, w // 2 - 3: w // 2 + 4]
                rows.append((frame.index, f"{frame.timestamp:.4f}", f"{float(np.median(c)):.3f}", f"{dt:.4f}"))
                if i % 25 == 0 or i == len(frames) - 1:
                    print(f"  {n}/{kind}: {i + 1}/{len(frames)}  центр {float(np.median(c)):.2f} м  {dt:.2f} с")
            exporter.finalize()
            with open(out / n / kind / "center.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["frame_index", "timestamp_s", "center_median_m", "inference_s"])
                wr.writerows(rows)
            print(f"  {n}/{kind}: готово за {time.perf_counter() - t_all:.0f} с")
        del model

    # сценарії для replay: усі готові пакети
    specs = []
    for n in names:
        for kind in MODELS:
            if (out / n / kind / "predictions.json").exists():
                specs.append({"id": f"{n}-{kind}", "scenario_id": n,
                              "video": f"{n}/video.avi", "timestamps": f"{n}/timestamps.csv",
                              "predictions": f"{n}/{kind}/predictions.json",
                              "calibration": calib.name, "calibration_id": CALIBRATION_ID,
                              "camera_id": CAMERA_ID})
    (out / "scenarios.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    print(f"\nГотово: {len(specs)} сценаріїв у {out / 'scenarios.json'}")


if __name__ == "__main__":
    main()

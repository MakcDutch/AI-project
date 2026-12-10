"""Розмітка точок на кадрах валідації Tello.

Кадри зі стіною з маркерами (target = marker_wall): клікаєш 8 хрестів по черзі,
    1  2  3  4      ← верхній ряд, зліва направо
    5  6  7  8      ← нижній ряд
  невидимий маркер пропускаєш правою кнопкою миші.
Решта кадрів (скло, шафа, сушарка, ...): клікаєш 3–5 точок на самій цілі.

Керування не залежить від розкладки клавіатури:
    ліва кнопка  — поставити точку
    права кнопка — пропустити маркер (лише для стіни)
    Backspace    — скасувати останню точку
    Enter        — кадр готовий, далі
    Esc          — зберегти зроблене й вийти (наступного разу продовжиться з того ж місця)

    python src/validation/annotate_points.py
    python src/validation/annotate_points.py --redo wall_d150    # перерозмітити один кадр
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", default="data/tello/val_frames", help="тека з кадрами і frames.csv")
ap.add_argument("--redo", nargs="*", default=[], help="мітки кадрів, які перерозмітити")
args = ap.parse_args()

D = Path(args.dir)
N_MARKERS = 8
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZOOM, HALF = 5, 24          # лупа: 48×48 пікселів навколо курсора, збільшено в 5 разів
BAND = 40                   # півширина смуги для тонких цілей, пікселів

HINTS = {
    "plain_wall": "Клікни 4–5 точок на стіні поблизу центру кадру.",
    "glass": "Клікни 4–5 точок на склі — там, де крізь нього видно вулицю.",
    "mirror": "Клікни 4–5 точок на поверхні дзеркала.",
    "thin_legs": "Клікни 3–4 точки на найближчій трубці ТІЛЬКИ всередині жовтої смуги — на висоті камери, де міряли рулеткою.",
    "object": "Клікни 4–5 точок на передній грані шафи поблизу центру кадру.",
    "corridor_end": "Клікни 4–5 точок на дверях або стіні в кінці коридору.",
}


def load(path, key):
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r[key], []).append(r)
    return out


def save(path, fields, groups):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rows in groups.values():
            w.writerows(rows)


def put(img, text, y, color=(255, 255, 255)):
    (w, h), b = cv2.getTextSize(text, FONT, 0.55, 1)
    cv2.rectangle(img, (4, y - h - 5), (14 + w, y + b + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (9, y), FONT, 0.55, color, 1, cv2.LINE_AA)


def annotate(frame_row):
    img = cv2.imread(str(D / frame_row["image"]))
    h, w = img.shape[:2]
    is_wall = frame_row["target"] == "marker_wall"
    pts = []                      # (id, x, y) ; для пропущеного маркера x = None
    state = {"mx": w // 2, "my": h // 2, "done": False}

    def redraw():
        view = img.copy()
        if frame_row["target"] == "thin_legs":
            # смуга на висоті камери: рулеткою міряли саме тут, а трубка похила
            band = view.copy()
            cv2.rectangle(band, (0, h // 2 - BAND), (w, h // 2 + BAND), (0, 255, 255), -1)
            view = cv2.addWeighted(band, 0.18, view, 0.82, 0)
            cv2.line(view, (0, h // 2 - BAND), (w, h // 2 - BAND), (0, 255, 255), 1)
            cv2.line(view, (0, h // 2 + BAND), (w, h // 2 + BAND), (0, 255, 255), 1)
        cv2.drawMarker(view, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
        for pid, x, y in pts:
            if x is None:
                continue
            cv2.circle(view, (int(round(x)), int(round(y))), 3, (0, 0, 255), -1)
            cv2.putText(view, str(pid), (int(x) + 6, int(y) - 6), FONT, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        if is_wall:
            nxt = len(pts) + 1
            msg = (f"marker {nxt}/8  (LMB - postavyty, RMB - nevydymyi)" if nxt <= N_MARKERS
                   else "vsi 8 - Enter")
        else:
            msg = f"tochok: {len(pts)}  (3-5 na tsili, potim Enter)"
        put(view, f"{frame_row['label']}  {frame_row['distance_m']} m   {msg}", 24, (0, 255, 255))
        put(view, "Backspace - skasuvaty   Esc - zberehty i vyity", 50)
        # лупа
        mx, my = state["mx"], state["my"]
        x0, y0 = max(0, min(w - 2 * HALF, mx - HALF)), max(0, min(h - 2 * HALF, my - HALF))
        patch = img[y0:y0 + 2 * HALF, x0:x0 + 2 * HALF]
        big = cv2.resize(patch, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        c = (mx - x0) * ZOOM + ZOOM // 2, (my - y0) * ZOOM + ZOOM // 2
        cv2.line(big, (c[0], 0), (c[0], big.shape[0]), (0, 255, 0), 1)
        cv2.line(big, (0, c[1]), (big.shape[1], c[1]), (0, 255, 0), 1)
        bx = w - big.shape[1] - 8 if mx < w // 2 else 8
        by = h - big.shape[0] - 8
        view[by:by + big.shape[0], bx:bx + big.shape[1]] = big
        cv2.rectangle(view, (bx, by), (bx + big.shape[1], by + big.shape[0]), (0, 255, 0), 1)
        cv2.imshow("rozmitka", view)

    def on_mouse(event, x, y, flags, param):
        state["mx"], state["my"] = x, y
        full = is_wall and len(pts) >= N_MARKERS
        if event == cv2.EVENT_LBUTTONDOWN and not full:
            pts.append((len(pts) + 1, float(x), float(y)))
        elif event == cv2.EVENT_RBUTTONDOWN and is_wall and not full:
            pts.append((len(pts) + 1, None, None))
        redraw()

    cv2.namedWindow("rozmitka", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("rozmitka", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(30)
        if k == -1:
            if cv2.getWindowProperty("rozmitka", cv2.WND_PROP_VISIBLE) < 1:
                return "quit", None
            continue
        k &= 0xFF
        if k == 27:
            return "quit", None
        if k == 8 and pts:
            pts.pop()
            redraw()
        elif k in (13, 10):
            if is_wall and len(pts) < N_MARKERS:
                print(f"    розмічено {len(pts)} з 8 — постав або пропусти (права кнопка) решту")
                continue
            if not is_wall and not pts:
                print("    постав хоча б одну точку")
                continue
            return "ok", [(pid, x, y, w, h) for pid, x, y in pts if x is not None]


def main():
    with open(D / "frames.csv", newline="", encoding="utf-8") as f:
        frames = list(csv.DictReader(f))
    markers = load(D / "markers.csv", "image")
    targets = load(D / "target_points.csv", "image")
    redo = {f"{r}.jpg" if not r.endswith(".jpg") else r for r in args.redo}

    todo = [r for r in frames
            if r["image"] in redo or (r["image"] not in markers and r["image"] not in targets)]
    print(f"Кадрів до розмітки: {len(todo)} з {len(frames)}")
    for i, r in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {r['label']} — {r['distance_m']} м")
        if r["target"] == "marker_wall":
            print("    Клікни центри хрестів 1→8 (верхній ряд зліва направо, потім нижній). "
                  "Невидимий — права кнопка. Наводь по лупі в кутку.")
        else:
            print("    " + HINTS.get(r["target"], "Клікни 3–5 точок на цілі."))
        status, res = annotate(r)
        if status == "quit":
            print("\nЗупинено. Зроблене збережено — наступний запуск продовжить з цього кадру.")
            break
        markers.pop(r["image"], None)
        targets.pop(r["image"], None)
        if r["target"] == "marker_wall":
            markers[r["image"]] = [{"image": r["image"], "marker_id": pid, "x": f"{x:.1f}", "y": f"{y:.1f}",
                                    "w": w, "h": h} for pid, x, y, w, h in res]
        else:
            targets[r["image"]] = [{"image": r["image"], "point_id": pid, "x": f"{x:.1f}", "y": f"{y:.1f}"}
                                   for pid, x, y, w, h in res]
        save(D / "markers.csv", ["image", "marker_id", "x", "y", "w", "h"], markers)
        save(D / "target_points.csv", ["image", "point_id", "x", "y"], targets)
        print(f"    збережено {len(res)} точок")
    cv2.destroyAllWindows()
    left = [r for r in frames if r["image"] not in markers and r["image"] not in targets]
    print(f"\nГотово. Лишилось нерозмічених: {len(left)}")


if __name__ == "__main__":
    main()

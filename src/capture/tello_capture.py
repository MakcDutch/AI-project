"""Захоплення кадрів з камери DJI Tello: калібрування, валідація, запис підльоту.

Мотори НЕ вмикаються: скрипт лише читає відеопотік. Дрон можна тримати в руках
або поставити на підставку.

Встановлення (один раз):
    pip install djitellopy opencv-python numpy

Підключення: увімкнути Tello, під'єднати ноутбук до Wi-Fi мережі TELLO-XXXXXX.
На Windows при першому запуску дозволити Python у брандмауері (і приватні,
і публічні мережі), інакше відео не дійде (UDP-порт 11111).

Режими (запуск з кореня репозиторію):
    python src/capture/tello_capture.py calib --out data/tello/calibration --pattern 9x6
    python src/capture/tello_capture.py photo --out data/tello/validation --shots data/tello/shot_list.csv
    python src/capture/tello_capture.py video --out data/tello/approach --name approach_01

Клавіші (вікно прев'ю має бути у фокусі):
    calib : SPACE — зберегти кадр (лише якщо дошку знайдено), Q/Esc — вийти
    photo : SPACE — зняти поточний кадр зі списку, N — пропустити, B — назад, Q/Esc — вийти
    video : SPACE — старт/стоп запису, M — позначка відстані, Q/Esc — вийти
"""

import argparse
import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 720          # роздільність відеопотоку Tello
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEY_QUIT = (ord("q"), ord("Q"), 27)
# Потік Tello вже стиснений H.264, тож JPEG q95 нічого суттєвого не втрачає, а важить ~4× менше за PNG.
JPG = [cv2.IMWRITE_JPEG_QUALITY, 95]


# ---------------------------------------------------------------- з'єднання

class TelloLink:
    """Підключення до Tello лише для відео й телеметрії; мотори не вмикаються."""

    def __init__(self, with_queue=False):
        try:
            from djitellopy import Tello
        except ImportError:
            sys.exit("Не знайдено djitellopy. Встанови: pip install djitellopy")
        self.tello = Tello()
        try:
            self.tello.connect()
        except Exception as e:
            sys.exit(f"Не вдалося підключитися до Tello: {e}\n"
                     "Перевір, що ноутбук під'єднаний до Wi-Fi TELLO-XXXXXX, а дрон увімкнений.")
        print(f"Підключено. Батарея {self.tello.get_battery()} %, "
              f"температура {self.tello.get_temperature():.0f} °C")
        self.tello.streamon()
        self.reader = self.tello.get_frame_read(with_queue=with_queue, max_queue_len=512)
        self.with_queue = with_queue
        self._stop = threading.Event()
        # Tello розриває SDK-сесію без команд; дешевий запит раз на 10 с тримає її живою.
        threading.Thread(target=self._keepalive, daemon=True).start()
        self._wait_first_frame()

    def _keepalive(self):
        while not self._stop.wait(10):
            try:
                self.tello.query_battery()
            except Exception:
                pass

    def _wait_first_frame(self):
        deadline = time.time() + 20
        while time.time() < deadline:
            f = self.reader.frame
            if f is not None and f.shape[:2] == (H, W):
                return
            time.sleep(0.1)
        self.close()
        sys.exit("Відео не надходить. Найчастіша причина на Windows — брандмауер блокує "
                 "UDP 11111: дозволь Python у «Брандмауер Windows → Дозволити програму».")

    def frame_bgr(self):
        """Останній кадр у форматі OpenCV (BGR). djitellopy віддає RGB."""
        f = self.reader.frame
        if f is None or f.shape[:2] != (H, W):
            return None
        return cv2.cvtColor(f, cv2.COLOR_RGB2BGR)

    def status(self):
        try:
            return self.tello.get_battery(), self.tello.get_temperature()
        except Exception:
            return None, None

    def close(self):
        self._stop.set()
        for fn in (self.reader.stop, self.tello.streamoff):
            try:
                fn()
            except Exception:
                pass


# ---------------------------------------------------------------- допоміжне

def sharpness(bgr):
    """Різкість кадру: дисперсія лапласіана. Більше — різкіше."""
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def put(img, text, y, color=(255, 255, 255), scale=0.6):
    # Темна підкладка замість обводки: товстий і тонкий текст у OpenCV мають різну ширину й роз'їжджаються.
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    cv2.rectangle(img, (6, y - h - 6), (18 + w, y + base + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (12, y), FONT, scale, color, 1, cv2.LINE_AA)


def status_line(img, link):
    bat, temp = link.status()
    if bat is None:
        return
    color = (0, 0, 255) if bat < 15 else (255, 255, 255)
    put(img, f"bat {bat}%  temp {temp:.0f}C", H - 14, color, 0.55)


def fresh_burst(link, n=3, gap=0.2):
    """n різних кадрів з інтервалом gap секунд (дрон має стояти нерухомо)."""
    frames, last = [], None
    deadline = time.time() + n * gap + 3
    while len(frames) < n and time.time() < deadline:
        f = link.frame_bgr()
        if f is not None and (last is None or not np.array_equal(f[::40, ::40], last[::40, ::40])):
            frames.append(f.copy())
            last = f
            time.sleep(gap)
        else:
            time.sleep(0.02)
    return frames


# ---------------------------------------------------------------- calib

def run_calib(link, out, pattern):
    out.mkdir(parents=True, exist_ok=True)
    saved = len(list(out.glob("calib_*.jpg")))
    coverage = np.zeros((H, W), np.uint8)
    msg, msg_until = "", 0.0
    flags_fast = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    flags_full = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    print(f"Шахівниця: {pattern[0]}×{pattern[1]} внутрішніх кутів.")
    print("Калібрування: показуй шахівницю під різними кутами і в різних частинах кадру, "
          "особливо біля країв. Тримай нерухомо, коли тиснеш SPACE. Ціль — 30–40 кадрів.")
    while True:
        frame = link.frame_bgr()
        if frame is None:
            if cv2.waitKey(10) & 0xFF in KEY_QUIT:
                break
            continue
        view = frame.copy()
        small = cv2.cvtColor(cv2.resize(frame, (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(small, pattern, flags_fast)

        tint = view.copy()
        tint[coverage > 0] = (0, 160, 0)
        view = cv2.addWeighted(tint, 0.25, view, 0.75, 0)
        if found:
            cv2.drawChessboardCorners(view, pattern, corners * 2, True)

        put(view, f"zberezheno: {saved}  (tsil 30-40)   doshka: {'TAK' if found else 'ni'}", 28,
            (0, 255, 0) if found else (0, 165, 255))
        put(view, f"rizkist: {sharpness(frame):.0f}   zelenym - pokryti zony kadru", 54)
        if time.time() < msg_until:
            put(view, msg, 84, (0, 255, 255))
        status_line(view, link)
        cv2.imshow("tello calib", view)

        key = cv2.waitKey(1) & 0xFF
        if key in KEY_QUIT:
            break
        if key == ord(" "):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok, full = cv2.findChessboardCorners(gray, pattern, flags_full)
            if not ok:
                msg, msg_until = "doshku ne znaydeno na povnomu kadri - ne zberezheno", time.time() + 2
                continue
            saved += 1
            cv2.imwrite(str(out / f"calib_{saved:03d}.jpg"), frame, JPG)
            hull = cv2.convexHull(full.reshape(-1, 2).astype(np.int32))
            cv2.fillConvexPoly(coverage, hull, 255)
            msg, msg_until = f"zberezheno calib_{saved:03d}.jpg", time.time() + 1.5
            print(f"  calib_{saved:03d}.jpg  (різкість {sharpness(frame):.0f})")
    print(f"Готово: {saved} кадрів у {out}")


# ---------------------------------------------------------------- photo

def load_shots(path):
    if path is None:
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("label", "").strip()]
    if not rows:
        sys.exit(f"Список кадрів {path} порожній.")
    return rows


def run_photo(link, out, shots):
    out.mkdir(parents=True, exist_ok=True)
    (out / "extra").mkdir(exist_ok=True)
    log_path = out / "shots_taken.csv"
    fields = ["image", "label", "distance_m", "target", "height_m", "note",
              "sharpness", "timestamp", "battery"]
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(log, fieldnames=fields)
    if new_log:
        writer.writeheader()

    i, free_count, announced = 0, 0, -1
    msg, msg_until = "", 0.0
    print("Валідація: став дрон на позначену відстань, перевір кадр і тисни SPACE.")
    while True:
        if shots is not None and i != announced:
            announced = i
            if i < len(shots):
                s = shots[i]
                print(f"\n[{i + 1}/{len(shots)}] {s['label']}: {s['distance_m']} м, ціль {s['target']}, "
                      f"висота {s.get('height_m', '?')} м")
                if s.get("note"):
                    print(f"    {s['note']}")
            else:
                print("\nУсі кадри зі списку знято. Q — вийти.")
        frame = link.frame_bgr()
        if frame is None:
            if cv2.waitKey(10) & 0xFF in KEY_QUIT:
                break
            continue
        view = frame.copy()
        cx, cy = W // 2, H // 2
        cv2.line(view, (cx - 20, cy), (cx + 20, cy), (0, 255, 255), 1)
        cv2.line(view, (cx, cy - 20), (cx, cy + 20), (0, 255, 255), 1)

        if shots is not None:
            if i < len(shots):
                s = shots[i]
                put(view, f"[{i + 1}/{len(shots)}] {s['label']}  -  {s['distance_m']} m  -  {s['target']}", 28,
                    (0, 255, 255))
                put(view, "pidkazka - v konsoli", 54)
            else:
                put(view, "VSE ZNYATO. Q - vyity", 28, (0, 255, 0))
        else:
            put(view, f"vilnyi rezhym, znyato: {free_count}", 28, (0, 255, 255))
        put(view, f"rizkist: {sharpness(frame):.0f}", 80)
        if time.time() < msg_until:
            put(view, msg, 108, (0, 255, 0))
        status_line(view, link)
        cv2.imshow("tello photo", view)

        key = cv2.waitKey(1) & 0xFF
        if key in KEY_QUIT:
            break
        if shots is not None and key in (ord("n"), ord("N")):
            i = min(i + 1, len(shots))
        elif shots is not None and key in (ord("b"), ord("B")):
            i = max(i - 1, 0)
        elif key == ord(" "):
            if shots is not None and i >= len(shots):
                continue
            burst = fresh_burst(link)
            if not burst:
                msg, msg_until = "kadry ne nadkhodyat - sprobuy shche", time.time() + 2
                continue
            scores = [sharpness(f) for f in burst]
            best = int(np.argmax(scores))
            if shots is not None:
                s = shots[i]
                label = s["label"].strip()
            else:
                free_count += 1
                s = {}
                label = f"shot_{free_count:03d}"
            cv2.imwrite(str(out / f"{label}.jpg"), burst[best], JPG)
            for k, f in enumerate(burst):
                if k != best:
                    cv2.imwrite(str(out / "extra" / f"{label}_{k}.jpg"), f, JPG)
            bat, _ = link.status()
            writer.writerow({
                "image": f"{label}.jpg", "label": label,
                "distance_m": s.get("distance_m", ""), "target": s.get("target", ""),
                "height_m": s.get("height_m", ""), "note": s.get("note", ""),
                "sharpness": f"{scores[best]:.0f}",
                "timestamp": datetime.now().isoformat(timespec="seconds"), "battery": bat,
            })
            log.flush()
            print(f"  {label}.jpg  (різкість {scores[best]:.0f})")
            msg, msg_until = f"zberezheno {label}.jpg", time.time() + 1.5
            if shots is not None:
                i += 1
    log.close()
    print(f"Готово. Журнал: {log_path}")


# ---------------------------------------------------------------- video

def run_video(link, out, name, marks):
    out.mkdir(parents=True, exist_ok=True)
    recording, writer = False, None
    idx, t0, mark_i = 0, None, 0
    ts_rows, mark_rows = [], []
    print("Запис: SPACE — старт/стоп. Під час руху до стіни натискай M на кожній "
          "позначці на підлозі (відстані з --marks, по черзі).")
    last = None
    while True:
        # у режимі черги забираємо всі декодовані кадри, щоб індекси збігалися
        got = False
        for _ in range(240):  # запобіжник: не застрягти, якщо кадри не закінчуються
            f = link.reader.frame
            if f is None:
                break
            if f.shape[:2] != (H, W):
                continue
            got = True
            bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            last = bgr
            if recording:
                writer.write(bgr)
                ts_rows.append((idx, time.monotonic() - t0))
                idx += 1
        if last is None:
            if cv2.waitKey(10) & 0xFF in KEY_QUIT:
                break
            continue
        view = last.copy()
        if recording:
            cv2.circle(view, (W - 30, 30), 10, (0, 0, 255), -1)
            put(view, f"REC  kadriv: {idx}", 28, (0, 0, 255))
        else:
            put(view, "SPACE - pochaty zapys", 28, (0, 255, 255))
        nxt = f"{marks[mark_i]} m" if mark_i < len(marks) else "vsi poznachky"
        put(view, f"nastupna poznachka (M): {nxt}", 54)
        status_line(view, link)
        cv2.imshow("tello video", view)

        key = cv2.waitKey(1 if got else 5) & 0xFF
        if key in KEY_QUIT:
            break
        if key == ord(" "):
            if not recording:
                path = out / f"{name}.avi"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
                recording, idx, t0 = True, 0, time.monotonic()
                ts_rows, mark_rows, mark_i = [], [], 0
                print(f"  запис {path}")
            else:
                break
        elif key in (ord("m"), ord("M")) and recording and mark_i < len(marks):
            mark_rows.append((max(idx - 1, 0), time.monotonic() - t0, marks[mark_i]))
            print(f"  позначка {marks[mark_i]} м на кадрі {max(idx - 1, 0)}")
            mark_i += 1

    if writer is not None:
        writer.release()
        with open(out / f"{name}_times.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "timestamp_s"])
            w.writerows((i, f"{t:.4f}") for i, t in ts_rows)
        with open(out / f"{name}_marks.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "timestamp_s", "distance_m"])
            w.writerows((i, f"{t:.4f}", d) for i, t, d in mark_rows)
        meta = {
            "frames": len(ts_rows), "marks": len(mark_rows),
            "timestamp_source": "host receive time (djitellopy), not sensor capture time",
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"Готово: {len(ts_rows)} кадрів, {len(mark_rows)} позначок у {out}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["calib", "photo", "video"])
    ap.add_argument("--out", required=True, help="тека для збереження")
    ap.add_argument("--pattern", default="9x6",
                    help="calib: внутрішні кути шахівниці (друкована A4 — 9x6, дошка Яреми — 7x7)")
    ap.add_argument("--shots", help="photo: CSV зі списком кадрів (label,distance_m,target,height_m,note)")
    ap.add_argument("--name", default="approach_01", help="video: назва запису")
    ap.add_argument("--marks", default="3.5,3.0,2.5,2.0,1.75,1.5,1.25,1.0,0.75,0.5",
                    help="video: відстані позначок на підлозі по черзі, м")
    args = ap.parse_args()

    out = Path(args.out)
    shots = load_shots(args.shots) if args.mode == "photo" else None
    link = TelloLink(with_queue=(args.mode == "video"))
    try:
        if args.mode == "calib":
            run_calib(link, out, tuple(int(x) for x in args.pattern.lower().split("x")))
        elif args.mode == "photo":
            run_photo(link, out, shots)
        else:
            marks = [float(x) for x in args.marks.split(",") if x.strip()]
            run_video(link, out, args.name, marks)
    finally:
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

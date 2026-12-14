"""Автономний підліт Tello до перешкоди: DA3 -> контролер Марка -> крок або зупинка.

Єдине джерело сприйняття — DA3 на кадрі з камери дрона. Рішення приймає
ReactiveController з tello_nav (той самий, що в replay) з зоною без підлоги
(src/eval/configs/tello_replay_1.8_roi.json, поріг 1.8 м).

Цикл (крок за кроком, дрон стоїть під час інференсу):
    зависання -> свіжий кадр -> DA3 -> контролер -> FORWARD? крок 20 см : ЗУПИНКА
Після ЗУПИНКИ дрон зависає 2 с і сідає.

Незалежна межа безпеки: дрон не пролетить більше --max-forward-m (2.5 м) за
жодних умов. Старт рівно за 3.5 м від стіни (рулеткою) — тоді навіть при повній
помилці DA3 він сяде не ближче ~1.0 м, а DA3 за replay має зупинити його на 1.5–2.0 м.
Після посадки поміряй відстань від камери до стіни — це справжня дистанція зупинки.

Керування у вікні (працює в будь-якій розкладці):
  Enter  1-й раз — зліт і зависання; 2-й раз — старт підльоту
  Space  сісти зараз
  Esc    АВАРІЙНО вимкнути мотори (дрон упаде з поточної висоти!)

Запуск з кореня репозиторію (ноутбук з GPU, підключений до Wi-Fi дрона):
  python src/flight/fly_da3.py --dry-run          # без зльоту, дрон у руках
  python src/flight/fly_da3.py --name wall_1      # політ
Запис: data/tello/flights/<name>/{flight.avi, log.csv, args.json}
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from calibration.intrinsics import load_focal  # noqa: E402
from tello_nav.controller import ControllerConfig, ReactiveController  # noqa: E402
from tello_nav.controller.sectors import SectorConfig, sector_rectangles  # noqa: E402

KEY_ENTER, KEY_SPACE, KEY_ESC = (13, 10), 32, 27
MIN_BATTERY_START, MIN_BATTERY_FLY = 40, 25
STALE_FRAME_S = 1.0
SETTLE_S = 0.8      # пауза після кроку: дрон стабілізується, відео встигає оновитись
HOLD_S = 2.0        # зависання після зупинки перед посадкою
PHASES = {"ground": "ON GROUND  (Enter = takeoff)", "dry": "DRY-RUN  (no flight)",
          "hover": "HOVER  (Enter = start)", "auto": "AUTO", "stop": "STOPPED  (hover, then land)",
          "landing": "LANDING"}


def load_controller(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "sectors" in data:
        data["sectors"] = SectorConfig(**{k: tuple(v) if isinstance(v, list) else v
                                          for k, v in data["sectors"].items()})
    return ControllerConfig(**data)


class Frames:
    """Останній кадр djitellopy і час його останнього оновлення."""

    def __init__(self, reader):
        self.reader, self.last_obj, self.last_new = reader, None, time.monotonic()

    def get(self):
        f = self.reader.frame
        if f is not None and f is not self.last_obj:
            self.last_obj, self.last_new = f, time.monotonic()
        return f

    def age(self):
        return time.monotonic() - self.last_new

    def settle(self, seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            self.get()
            time.sleep(0.02)
        return self.get()


def draw(rgb, depth, cmd, ctrl, sectors_cfg, phase, status):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    for name, (x0, y0, x1, y1) in sector_rectangles(depth.shape, sectors_cfg).items():
        s = ctrl.sectors.get(name)
        color = (0, 0, 255) if s is not None and not s.clear(ctrl.safe_distance_m) else (0, 200, 0)
        cv2.rectangle(bgr, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        if s is not None and s.distance_m is not None:
            cv2.putText(bgr, f"{s.distance_m:.2f}/{s.minimum_m:.2f} m", (x0 + 8, y1 - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    d = np.clip(depth / 5.0, 0, 1)
    dvis = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    panel = np.hstack([bgr, cv2.resize(dvis, (w, h))])
    panel = cv2.resize(panel, (panel.shape[1] * 2 // 3, panel.shape[0] * 2 // 3))
    bar = np.full((74, panel.shape[1], 3), 32, np.uint8)
    col = (0, 170, 0) if cmd.state == "FORWARD" else (0, 0, 230)
    cv2.putText(bar, f"{PHASES[phase]}   |   {cmd.state}", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2)
    cv2.putText(bar, status, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    return np.vstack([panel, bar])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="не злітати: лише DA3 і рішення на екрані")
    ap.add_argument("--step-cm", type=int, default=20, help="крок уперед, 20..50 см")
    ap.add_argument("--speed-cms", type=int, default=20, help="швидкість під час кроку, 10..30 см/с")
    ap.add_argument("--max-forward-m", type=float, default=2.5, help="незалежна межа пройденої відстані")
    ap.add_argument("--max-flight-s", type=float, default=90.0, help="автопосадка після стількох секунд у повітрі")
    ap.add_argument("--config", default="src/eval/configs/tello_replay_1.8_roi.json")
    ap.add_argument("--calib", default="results/calib_tello_960.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None, help="назва запису в data/tello/flights/")
    a = ap.parse_args()
    if not 20 <= a.step_cm <= 50 or not 10 <= a.speed_cms <= 30 or not 0 < a.max_forward_m <= 3.0:
        sys.exit("Обмеження: --step-cm 20..50, --speed-cms 10..30, --max-forward-m до 3.0")

    cfg = load_controller(ROOT / a.config)
    from djitellopy import Tello
    from depth_models.da3 import DA3Metric

    print("Завантаження DA3...")
    model = DA3Metric(device=a.device)
    out = ROOT / "data/tello/flights" / (a.name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2, ensure_ascii=False), encoding="utf-8")
    log = open(out / "log.csv", "w", newline="", encoding="utf-8")
    logw = csv.writer(log)
    logw.writerow(["t_s", "phase", "state", "reason", "center_p10_m", "center_min_m", "left_p10_m",
                   "right_p10_m", "forward_m", "inference_s", "battery", "height_cm", "event"])

    tello = Tello()
    tello.connect()
    st = {"battery": tello.get_battery(), "height": 0, "forward": 0.0, "flying": False,
          "phase": "dry" if a.dry_run else "ground", "done": None, "t0": time.monotonic()}
    print(f"Батарея {st['battery']}%, температура {tello.get_highest_temperature()} °C")
    if not a.dry_run and st["battery"] < MIN_BATTERY_START:
        sys.exit(f"Батарея {st['battery']}% < {MIN_BATTERY_START}%: зарядіть перед польотом")

    def event(msg):
        print(msg)
        logw.writerow([f"{time.monotonic() - st['t0']:.3f}", st["phase"], "", "", "", "", "", "",
                       f"{st['forward']:.2f}", "", st["battery"], st["height"], msg])
        log.flush()

    def land(reason):
        if st["flying"]:
            for attempt in range(2):
                try:
                    tello.send_rc_control(0, 0, 0, 0)
                    tello.land()
                    break
                except Exception as e:
                    print(f"land() помилка ({e}), спроба {attempt + 2}")
            st["flying"] = False
        st["done"], st["phase"] = reason, "landing"
        event(f"посадка: {reason}")

    tello.streamoff()
    tello.streamon()
    frames = Frames(tello.get_frame_read())
    ctrl, writer, fx = ReactiveController(cfg), None, None
    t_takeoff = t_hold = None
    last_query = 0.0
    try:
        t_wait = time.monotonic()
        while frames.get() is None or frames.get().shape[0] < 700:
            if time.monotonic() - t_wait > 10:
                raise RuntimeError("немає відео з дрона (брандмауер / Wi-Fi?)")
            time.sleep(0.05)

        while True:
            now = time.monotonic()
            if now - last_query > 3:
                last_query = now
                try:
                    st["battery"], st["height"] = tello.get_battery(), tello.get_height()
                except Exception:
                    pass

            # 1. сприйняття і рішення
            rgb = frames.settle(SETTLE_S) if st["phase"] == "auto" else frames.get()
            stamp = time.monotonic()
            if fx is None:
                fx = load_focal(ROOT / a.calib, rgb.shape[1], rgb.shape[0])
            t_inf = time.perf_counter()
            depth = np.asarray(model.predict(rgb, fx), dtype=np.float32)
            t_inf = time.perf_counter() - t_inf
            cmd = ctrl.compute(depth, stamp)
            now = time.monotonic()

            # 2. запобіжники
            if st["flying"]:
                if frames.age() > STALE_FRAME_S:
                    land("відео зупинилось")
                elif st["battery"] < MIN_BATTERY_FLY:
                    land(f"батарея {st['battery']}%")
                elif now - t_takeoff > a.max_flight_s:
                    land("ліміт часу польоту")

            # 3. дія
            if st["flying"] and st["phase"] == "auto":
                if cmd.state != "FORWARD":
                    tello.send_rc_control(0, 0, 0, 0)
                    st["phase"], t_hold = "stop", now
                    event(f"ЗУПИНКА після {st['forward']:.2f} м: {cmd.state} ({cmd.reason})")
                elif st["forward"] + a.step_cm / 100 > a.max_forward_m + 1e-6:
                    land(f"межа {a.max_forward_m} м пройдена без зупинки — DA3 не побачила перешкоду")
                else:
                    tello.move_forward(a.step_cm)
                    st["forward"] += a.step_cm / 100
            elif st["flying"]:
                tello.send_rc_control(0, 0, 0, 0)  # зависання + keepalive
                if st["phase"] == "stop" and now - t_hold > HOLD_S:
                    land("перешкода попереду, рух зупинено")

            # 4. журнал і екран
            s = ctrl.sectors
            vals = [f"{s[k].distance_m:.3f}" if s and s[k].distance_m is not None else "" for k in ("center",)] + \
                   [f"{s['center'].minimum_m:.3f}" if s and s["center"].minimum_m is not None else ""] + \
                   [f"{s[k].distance_m:.3f}" if s and s[k].distance_m is not None else "" for k in ("left", "right")]
            logw.writerow([f"{now - st['t0']:.3f}", st["phase"], cmd.state, cmd.reason, *vals,
                           f"{st['forward']:.2f}", f"{t_inf:.3f}", st["battery"], st["height"], ""])
            status = (f"bat {st['battery']}%  h {st['height']} cm  moved {st['forward']:.2f} m  DA3 {t_inf:.2f} s"
                      f"   |   Enter: takeoff/start   Space: land   Esc: EMERGENCY")
            vis = draw(rgb, depth, cmd, ctrl, cfg.sectors, st["phase"], status)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "flight.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 4,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            cv2.imshow("fly_da3", vis)
            key = cv2.waitKey(1) & 0xFF

            # 5. клавіші
            if key == KEY_ESC:
                if st["flying"]:
                    tello.emergency()
                    st["flying"] = False
                event("АВАРІЙНЕ ВИМКНЕННЯ МОТОРІВ (Esc)")
                break
            if key == KEY_SPACE:
                land("Space")
            if key in KEY_ENTER and not a.dry_run:
                if st["phase"] == "ground":
                    event("зліт")
                    tello.takeoff()
                    tello.set_speed(a.speed_cms)
                    st["flying"], st["phase"], t_takeoff = True, "hover", time.monotonic()
                elif st["phase"] == "hover":
                    if cmd.state == "FORWARD":
                        st["phase"] = "auto"
                        event("старт автономного підльоту")
                    else:
                        event(f"старт відхилено: контролер каже {cmd.state} ({cmd.reason})")
            if st["done"] is not None and not st["flying"]:
                time.sleep(1.0)
                break
            if cv2.getWindowProperty("fly_da3", cv2.WND_PROP_VISIBLE) < 1:
                land("вікно закрито")
                break
    except KeyboardInterrupt:
        land("Ctrl+C")
    except Exception as e:
        land(f"помилка: {e!r}")
        raise
    finally:
        if st["flying"]:
            land("вихід")
        try:
            tello.streamoff()
        except Exception:
            pass
        if writer is not None:
            writer.release()
        log.close()
        cv2.destroyAllWindows()
        print(f"Запис: {out}")


if __name__ == "__main__":
    main()

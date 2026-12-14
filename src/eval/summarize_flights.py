"""Підсумок автономних польотів fly_da3.py.

Вхід:  data/tello/flights/<політ>/{log.csv, args.json}, data/tello/flights/measured.csv
Вихід: results/tello_flights/summary.csv
    python src/eval/summarize_flights.py

Для кожного польоту: чим закінчився (зупинка DA3 / межа відстані / dry-run),
скільки кроків скомандовано, що DA3 бачила в центральному секторі на початку,
перед зупинкою і в момент зупинки, і справжня відстань, якщо її поміряли.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/tello/flights"
OUT = ROOT / "results/tello_flights"


def f(x):
    return float(x) if x not in ("", None) else None


def main():
    measured = {r["flight"]: r for r in csv.DictReader(open(D / "measured.csv", encoding="utf-8"))}
    rows = []
    for d in sorted(p for p in D.iterdir() if (p / "log.csv").exists()):
        log = list(csv.DictReader(open(d / "log.csv", encoding="utf-8")))
        args = json.loads((d / "args.json").read_text(encoding="utf-8"))
        events = [r["event"] for r in log if r["event"]]
        m = measured.get(d.name, {})
        true_m = f(m.get("measured_stop_m"))
        if args["dry_run"]:
            # у руках: перший кадр, де контролер перейшов із FORWARD у BRAKE
            brakes = [i for i, r in enumerate(log) if r["state"] == "BRAKE" and i and log[i - 1]["state"] == "FORWARD"]
            rows.append(dict(flight=d.name, mode="dry-run (у руках)", outcome="див. примітку",
                             commanded_forward_m="", da3_center_start_m="", da3_center_before_stop_m="",
                             da3_center_at_stop_m="", measured_stop_m=true_m, da3_error_m="",
                             note=m.get("note", "")))
            continue
        auto = [r for r in log if r["phase"] in ("auto", "stop") and r["state"]]
        if not auto:
            rows.append(dict(flight=d.name, mode="політ", outcome="не стартував", note=m.get("note", "")))
            continue
        decisions = [r for r in auto if r["phase"] == "auto"]
        stop = next((r for r in auto if r["phase"] == "stop"), None)
        end = stop or decisions[-1]
        outcome = ("зупинка DA3 (BRAKE)" if stop else
                   "посадка за межею відстані, DA3 не гальмувала" if any("межа" in e for e in events) else
                   "; ".join(events[-1:]))
        at_stop = f(end["center_p10_m"])
        rows.append(dict(
            flight=d.name, mode="політ", outcome=outcome,
            commanded_forward_m=f(end["forward_m"]),
            da3_center_start_m=f(decisions[0]["center_p10_m"]),
            da3_center_before_stop_m=f(decisions[-1]["center_p10_m"]) if stop else "",
            da3_center_at_stop_m=at_stop,
            measured_stop_m=true_m,
            da3_error_m=round(at_stop - true_m, 2) if true_m is not None and at_stop is not None else "",
            note=m.get("note", "")))
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["flight", "mode", "outcome", "commanded_forward_m", "da3_center_start_m", "da3_center_before_stop_m",
            "da3_center_at_stop_m", "measured_stop_m", "da3_error_m", "note"]
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    for r in rows:
        print({k: r.get(k, "") for k in keys if k != "note"})


if __name__ == "__main__":
    main()

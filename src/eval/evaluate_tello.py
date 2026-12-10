"""Оцінка моделей глибини на реальних кадрах DJI Tello.

Читає вибрані кадри, розмітку, ground truth і карти глибини від
src/eval/run_depth_tello.py. Нейромережі не запускає, тож відтворюється
однією командою без GPU (потрібні лише results/tello_depth/*.npz).

    python src/eval/evaluate_tello.py

Вихід у results/tello_eval/:
    points.csv       кожна точка: передбачення, рулетка, геометрія
    summary.csv      кожен кадр × модель: зміщення, AbsRel
    rescale.csv      чи виправляє похибку один коефіцієнт масштабу (як на телефоні)
    controller.csv   рішення справжнього секторного контролера на кожному кадрі
    *.png            графіки для постера
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tello_nav.controller.sectors import SectorConfig, analyze, sector_rectangles  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = ROOT / "data/tello/val_frames"
DEPTH = ROOT / "results/tello_depth"
OUT = ROOT / "results/tello_eval"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {"DA3-metric-large": "DA3", "metric3d_vit_small": "Metric3D"}
THRESHOLD = 1.8                 # поріг гальмування з експериментів Марка в Gazebo
TARGETS = {                      # порядок і підписи для таблиць і графіків
    "marker_wall": "Стіна з маркерами", "plain_wall": "Однотонна стіна", "glass": "Скло",
    "thin_legs": "Тонка трубка", "object": "Шафа (текстура)", "corridor_end": "Двері в коридорі",
}
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1a1a19", "#6e6d68", "#e3e2de"
COLOR = {"DA3": BLUE, "Metric3D": ORANGE}


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample(depth, x, y, win):
    r = win // 2
    xi, yi = int(round(x)), int(round(y))
    return float(np.median(depth[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]))


def load_depth(model, label):
    return np.load(DEPTH / f"{model}__{label}.npz")["depth"].astype(np.float32)


# ------------------------------------------------------------------ дані
frames = rows(V / "frames.csv")
pts = defaultdict(list)
for r in rows(V / "markers.csv"):
    pts[r["image"]].append((f"m{r['marker_id']}", float(r["x"]), float(r["y"])))
for r in rows(V / "target_points.csv"):
    pts[r["image"]].append((f"p{r['point_id']}", float(r["x"]), float(r["y"])))
geo = {(r["image"], f"m{r['marker_id']}"): float(r["z_geo_m"]) for r in rows(V / "gt_points.csv")}

# ------------------------------------------------------------------ точки
point_rows = []
for fr in frames:
    win = 3 if fr["target"] == "thin_legs" else 7     # тонку трубку не змішуємо з тлом
    tape = float(fr["distance_m"])
    for model, short in MODELS.items():
        depth = load_depth(model, fr["label"])
        for pid, x, y in pts[fr["image"]]:
            z_geo = geo.get((fr["image"], pid))
            point_rows.append({
                "label": fr["label"], "target": fr["target"], "model": short, "point": pid,
                "x": x, "y": y, "z_tape": tape, "z_geo": z_geo,
                "z_gt": z_geo if z_geo is not None else tape,     # геометрія, де є; інакше рулетка
                "z_pred": sample(depth, x, y, win),
            })

with open(OUT / "points.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(point_rows[0].keys()))
    w.writeheader()
    w.writerows(point_rows)

# ------------------------------------------------------------------ кадри
summary = []
for fr in frames:
    for short in MODELS.values():
        p = [r for r in point_rows if r["label"] == fr["label"] and r["model"] == short]
        gt = np.array([r["z_gt"] for r in p])
        pr = np.array([r["z_pred"] for r in p])
        rel = (pr - gt) / gt
        near = float(fr["distance_m"]) < THRESHOLD
        summary.append({
            "label": fr["label"], "target": fr["target"], "model": short, "n": len(p),
            "distance_m": float(fr["distance_m"]), "gt_m": float(np.median(gt)),
            "pred_m": float(np.median(pr)), "bias": float(np.median(rel)),
            "absrel": float(np.mean(np.abs(rel))), "gt_source": "geometry" if p[0]["z_geo"] else "tape",
            # чи ставить модель саму перешкоду ближче порогу, коли вона справді ближче
            "obstacle_detected": (float(np.median(pr)) < THRESHOLD) if near else "",
        })
with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

# ------------------------------------------------------------------ перемасштабування
# На телефоні один коефіцієнт масштабу знижував AbsRel DA3 у 7 разів. Перевіряємо те саме на Tello:
# коефіцієнт рахуємо лише по стіні з маркерами (leave-one-frame-out) і застосовуємо до всіх кадрів.
rescale = []
for short in MODELS.values():
    wall = [r for r in point_rows if r["model"] == short and r["target"] == "marker_wall"]
    by_target = defaultdict(lambda: [[], []])
    for fr in frames:
        ref = [r for r in wall if r["label"] != fr["label"]]
        s = float(np.median([r["z_gt"] / r["z_pred"] for r in ref]))
        for r in point_rows:
            if r["model"] == short and r["label"] == fr["label"]:
                by_target[fr["target"]][0].append(abs(r["z_pred"] - r["z_gt"]) / r["z_gt"])
                by_target[fr["target"]][1].append(abs(r["z_pred"] * s - r["z_gt"]) / r["z_gt"])
    for t, (before, after) in by_target.items():
        rescale.append({"model": short, "target": t, "absrel_before": float(np.mean(before)),
                        "absrel_after": float(np.mean(after))})
with open(OUT / "rescale.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rescale[0].keys()))
    w.writeheader()
    w.writerows(rescale)

# ------------------------------------------------------------------ контролер
# Справжній секторний аналізатор Марка на повній карті глибини: центральний сектор вільний,
# якщо і 10-й перцентиль, і мінімум > порогу. Перешкода в центрі ближче порогу -> треба гальмувати.
ctrl = []
for fr in frames:
    d = float(fr["distance_m"])
    for model, short in MODELS.items():
        depth = load_depth(model, fr["label"])
        c = analyze(depth, SectorConfig())["center"]
        clear = c.clear(THRESHOLD)
        # де в центральному секторі найближча точка: перешкода, підлога, батарея чи одвірок
        x0, y0, x1, y1 = sector_rectangles(depth.shape, SectorConfig())["center"]
        iy, ix = np.unravel_index(np.argmin(depth[y0:y1, x0:x1]), (y1 - y0, x1 - x0))
        should_brake = d < THRESHOLD
        outcome = ("ПРОПУЩЕНО" if should_brake and clear else
                   "хибна зупинка" if not should_brake and not clear else "правильно")
        ctrl.append({"label": fr["label"], "target": fr["target"], "model": short, "distance_m": d,
                     "center_p10_m": round(c.distance_m, 3), "center_min_m": round(c.minimum_m, 3),
                     "min_at_x": round((x0 + ix) / depth.shape[1], 2),
                     "min_at_y": round((y0 + iy) / depth.shape[0], 2),
                     "decision": "вільно" if clear else "ГАЛЬМУВАТИ",
                     "should_brake": should_brake, "outcome": outcome})
with open(OUT / "controller.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(ctrl[0].keys()))
    w.writeheader()
    w.writerows(ctrl)


# ------------------------------------------------------------------ графіки
def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c3")
    ax.tick_params(colors=MUTED, labelsize=9.5, length=0)


S = {(r["label"], r["model"]): r for r in summary}

# 1. зміщення від відстані: стіна з маркерами, Tello проти телефона (жовтень)
phone = defaultdict(list)
for r in rows(ROOT / "results/validation_summary.csv"):
    if "z≈" in r["scope"]:
        z = float(r["scope"].split("z≈")[1].split()[0])
        phone[MODELS.get(r["model"], r["model"])].append((z, float(r["bias"]) * 100))

fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
ax.axvspan(0.4, THRESHOLD, color="#fbe9e0", lw=0, zorder=0)
ax.text((0.4 + THRESHOLD) / 2, -27, "зона гальмування (< 1.8 м)", ha="center", fontsize=9, color="#b0532c")
for short in MODELS.values():
    wl = sorted((s["distance_m"], s["bias"] * 100) for (lab, m), s in S.items()
                if m == short and s["target"] == "marker_wall")
    x, y = zip(*wl)
    ax.plot(x, y, color=COLOR[short], lw=2, marker="o", ms=7, mec="white", mew=1.5,
            label=f"{short} — Tello", zorder=3)
    if phone.get(short):
        px, py = zip(*sorted(phone[short]))
        ax.plot(px, py, color=COLOR[short], lw=1.4, ls="--", marker="s", ms=5, mec="white", mew=1,
                alpha=0.75, label=f"{short} — телефон (жовтень)", zorder=2)
ax.axhline(0, color="#c9c8c3", lw=1)
ax.set_xlim(0.4, 3.65)
ax.set_ylim(-32, 330)
ax.set_xlabel("справжня відстань до стіни, м", fontsize=10, color=MUTED)
ax.set_ylabel("зміщення передбачення, %", fontsize=10, color=MUTED)
ax.set_title("Зблизька обидві моделі «відсувають» стіну — на Tello значно сильніше, ніж на телефоні",
             fontsize=10.5, color=INK, fontweight="bold", loc="left", pad=12)
style(ax)
ax.legend(frameon=False, fontsize=8.8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "bias_vs_distance.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)

# 2. рішення «гальмувати чи ні»: справжня відстань проти передбаченої на самій перешкоді
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=200, sharey=True)
markers = {"marker_wall": "o", "plain_wall": "s", "glass": "D", "thin_legs": "^", "object": "P",
           "corridor_end": "v"}
for ax, short in zip(axes, MODELS.values()):
    ax.fill_between([0, THRESHOLD], THRESHOLD, 4.6, color="#fbe9e0", lw=0, zorder=0)
    ax.text(0.45, 4.3, "НЕБЕЗПЕЧНО:\nперешкода ближче 1.8 м,\nа модель каже «далі»", fontsize=8,
            color="#b0532c", va="top")
    ax.plot([0, 4.6], [0, 4.6], color="#c9c8c3", lw=1, ls=":")
    ax.axhline(THRESHOLD, color="#b0532c", lw=0.8, ls="--")
    ax.axvline(THRESHOLD, color="#b0532c", lw=0.8, ls="--")
    for t, lab in TARGETS.items():
        sel = [s for (l, m), s in S.items() if m == short and s["target"] == t]
        if sel:
            ax.scatter([s["distance_m"] for s in sel], [s["pred_m"] for s in sel], marker=markers[t],
                       s=46, color=COLOR[short], edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    ax.set_xlim(0.35, 3.7)
    ax.set_ylim(0.35, 4.6)
    ax.set_title(short, fontsize=11, color=COLOR[short], fontweight="bold", loc="left")
    ax.set_xlabel("справжня відстань, м", fontsize=9.5, color=MUTED)
    style(ax)
axes[0].set_ylabel("передбачена відстань на перешкоді, м", fontsize=9.5, color=MUTED)
from matplotlib.lines import Line2D
handles = [Line2D([], [], ls="", marker=markers[t], markersize=7, color="#6b6a66",
                  markeredgecolor="white", label=lab) for t, lab in TARGETS.items()]
fig.suptitle("Чи загальмує дрон вчасно? Кожна точка — одна перешкода", fontsize=11, color=INK,
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.4)
fig.savefig(OUT / "brake_decision.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)

# 3. приклади: кадр | DA3 | Metric3D
examples = [l for l in ("wall_d075", "glass_d075", "object_d075") if any(f["label"] == l for f in frames)]
fig, axes = plt.subplots(len(examples), 3, figsize=(10.5, 2.75 * len(examples)), dpi=170)
for i, lab in enumerate(examples):
    fr = next(f for f in frames if f["label"] == lab)
    rgb = cv2.cvtColor(cv2.imread(str(V / fr["image"])), cv2.COLOR_BGR2RGB)
    axes[i, 0].imshow(rgb)
    axes[i, 0].set_title(f"{TARGETS[fr['target']]}, рулетка {float(fr['distance_m']):.2f} м",
                         fontsize=9, loc="left", color=INK)
    for j, (model, short) in enumerate(MODELS.items(), start=1):
        im = axes[i, j].imshow(load_depth(model, lab), cmap="turbo", vmin=0.3, vmax=4.0)
        axes[i, j].set_title(f"{short}: {S[(lab, short)]['pred_m']:.2f} м", fontsize=9, loc="left",
                             color=COLOR[short])
    for a in axes[i]:
        a.axis("off")
cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
cb.set_label("глибина, м", fontsize=9)
fig.savefig(OUT / "examples.png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

# ------------------------------------------------------------------ звіт у консоль
print("Зміщення по кадрах (медіана по точках):")
print(f"  {'кадр':15s} {'істина':>7s}   {'DA3':>6s} {'зміщ':>6s}   {'M3D':>6s} {'зміщ':>6s}")
for fr in frames:
    a, b = S[(fr["label"], "DA3")], S[(fr["label"], "Metric3D")]
    print(f"  {fr['label']:15s} {a['gt_m']:7.2f}   {a['pred_m']:6.2f} {a['bias']*100:+5.0f}%   "
          f"{b['pred_m']:6.2f} {b['bias']*100:+5.0f}%")
print("\nПеремасштабування (коефіцієнт зі стіни, leave-one-frame-out), AbsRel до -> після:")
for r in rescale:
    print(f"  {r['model']:9s} {TARGETS[r['target']]:20s} {r['absrel_before']*100:5.1f}% -> {r['absrel_after']*100:5.1f}%")
print(f"\nКонтролер (поріг {THRESHOLD} м), підсумок:")
for short in MODELS.values():
    c = [r for r in ctrl if r["model"] == short]
    k = defaultdict(int)
    for r in c:
        k[r["outcome"]] += 1
    missed = [r["label"] for r in c if r["outcome"] == "ПРОПУЩЕНО"]
    print(f"  {short:9s} правильно {k['правильно']:2d}, пропущено гальмувань {k['ПРОПУЩЕНО']:2d}, "
          f"хибних зупинок {k['хибна зупинка']:2d}   пропущені: {', '.join(missed) or '—'}")
print(f"\nВиявлення самої перешкоди (передбачення на цілі < {THRESHOLD} м, коли вона справді ближче):")
for short in MODELS.values():
    near = [s for s in summary if s["model"] == short and s["obstacle_detected"] != ""]
    miss = [s for s in near if not s["obstacle_detected"]]
    ladder = sorted((s["distance_m"], s["obstacle_detected"]) for s in near if s["target"] == "marker_wall")
    first = max((d for d, ok in ladder if ok), default=None)
    missed = ", ".join("%s (%.2f м)" % (s["label"], s["pred_m"]) for s in miss) or "—"
    print(f"  {short:9s} виявлено {len(near) - len(miss)}/{len(near)}; пропущено: {missed}")
    if first:
        print(f"            на стіні виявляє лише з {first} м і ближче, замість {THRESHOLD} м")
json.dump({"threshold_m": THRESHOLD, "frames": len(frames), "points": len(point_rows) // len(MODELS)},
          open(OUT / "meta.json", "w"), indent=2)
print(f"\nФайли: {OUT}")

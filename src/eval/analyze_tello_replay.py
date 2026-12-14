"""Аналіз підльотів Tello: глибина й рішення контролера на мітках відстані.

Вхід: розпакований outputs/tello_handoff_light.zip (replay_*.json, */marks.csv,
*/source_frames.csv, */<модель>/center.csv).
    python src/eval/analyze_tello_replay.py --handoff outputs/tello_handoff

Відстань відома лише на кадрах з мітками (між мітками камеру котили нерівномірно,
з зупинками), тому все рахується на мітках.
Вихід: results/tello_replay/{marks_table.csv, first_brake.csv, approach_depth.png}
"""
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCENES = [("marker_wall", "Стіна з маркерами"), ("plain_wall", "Однотонна стіна"),
          ("plain_wall_2", "Однотонна стіна (повтор)"), ("glass", "Скло"),
          ("cabinet", "Шафа"), ("thin", "Сушарка (у центрі кадру — фон)"),
          ("corridor", "Коридор, двері"), ("clear", "Вільний простір")]
MODELS = {"da3": ("DA3", "#2a78d6", "o"), "metric3d": ("Metric3D", "#eb6834", "s")}
INK, MUTED, GRID = "#1f1f1d", "#6b6a66", "#e4e2dc"


def table(handoff, configs):
    rows = []
    for cfg in configs:
        recs = json.load(open(handoff / f"replay_{cfg}.json", encoding="utf-8"))["records"]
        by = {(r["scenario_id"], r["frame_index"]): r for r in recs}
        for scene, _ in SCENES:
            n = f"approach_{scene}"
            src = {int(r["source_frame_index"]): int(r["frame_index"])
                   for r in csv.DictReader(open(handoff / n / "source_frames.csv"))}
            for kind in MODELS:
                cen = {int(r["frame_index"]): float(r["center_median_m"])
                       for r in csv.DictReader(open(handoff / n / kind / "center.csv"))}
                for m in csv.DictReader(open(handoff / n / "marks.csv")):
                    fi = src[int(m["frame_index"])]
                    r, s = by[(f"{n}-{kind}", fi)], by[(f"{n}-{kind}", fi)]["sectors"]
                    rows.append(dict(config=cfg, scene=scene, model=kind, true_m=float(m["distance_m"]),
                                     frame=fi, state=r["controller_state"],
                                     center_median_m=round(cen[fi], 3),
                                     center_p10_m=round(s["center"]["distance_m"], 3),
                                     center_min_m=round(s["center"]["minimum_m"], 3),
                                     left_p10_m=round(s["left"]["distance_m"], 3),
                                     right_p10_m=round(s["right"]["distance_m"], 3)))
    return pd.DataFrame(rows)


def first_brake(df):
    out = []
    for (cfg, scene, model), g in df.groupby(["config", "scene", "model"], sort=False):
        g = g.sort_values("true_m", ascending=False)
        braking = g[g.state != "FORWARD"]
        out.append(dict(config=cfg, scene=scene, model=model,
                        first_braking_mark_m=braking.true_m.max() if len(braking) else "",
                        braking_marks=f"{len(braking)}/{len(g)}",
                        forward_at_last_mark=g.iloc[-1].state == "FORWARD"))
    return pd.DataFrame(out)


def figure(df, cfg, out):
    d = df[df.config == cfg]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, (scene, title) in zip(axes.flat, SCENES):
        g = d[d.scene == scene]
        lo, hi = g.true_m.min(), g.true_m.max()
        top = 4.5 if hi < 4 else 7.2
        ax.plot([0, 6.2], [0, 6.2], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axhline(1.8, color=GRID, lw=6, zorder=0)
        for kind, (label, color, marker) in MODELS.items():
            k = g[g.model == kind].sort_values("true_m")
            y = k.center_median_m.clip(upper=top - 0.1)
            ax.plot(k.true_m, y, color=color, lw=2, marker=marker, ms=6,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3, label=f"{label}: центр кадру")
            for x, v in zip(k.true_m, k.center_median_m):
                if v > top - 0.1:
                    ax.annotate(f"{v:.1f} м", (x, top - 0.1), xytext=(4, -2), textcoords="offset points",
                                fontsize=7.5, color=INK, va="top")
        p = g[g.model == "da3"].sort_values("true_m")
        ax.plot(p.true_m, p.center_p10_m, color=INK, lw=1.2, ls=(0, (1, 2)), zorder=2,
                label="DA3: сектор контролера (P10, з підлогою)")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(hi + 0.15, lo - 0.15)
        ax.set_ylim(0, top)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("передбачена відстань, м", fontsize=9, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("справжня відстань (мітка), м", fontsize=9, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3))))
    l.append("ідеально (передбачено = справжнє)")
    h.append(plt.Line2D([], [], color=GRID, lw=6))
    l.append("поріг гальмування 1.8 м")
    fig.suptitle("Підльоти Tello: що бачать моделі на кожній мітці відстані", fontsize=12,
                 color=INK, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", default="outputs/tello_handoff")
    ap.add_argument("--configs", default="t18,t10")
    ap.add_argument("--out", default="results/tello_replay")
    a = ap.parse_args()
    handoff, out = Path(a.handoff), ROOT / a.out
    if not handoff.is_absolute():
        handoff = ROOT / handoff
    out.mkdir(parents=True, exist_ok=True)
    configs = [c for c in a.configs.split(",") if (handoff / f"replay_{c}.json").exists()]
    df = table(handoff, configs)
    df.to_csv(out / "marks_table.csv", index=False)
    fb = first_brake(df)
    fb.to_csv(out / "first_brake.csv", index=False)
    print(fb.to_string(index=False))
    figure(df, configs[0], out / "approach_depth.png")


if __name__ == "__main__":
    main()

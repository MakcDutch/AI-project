# DA3 obstacle-miss diagnosis and depth-only guard experiments

2026-12-02. Continued on `main` at `ec06c6df3a7ae1f48e7315afb21648ab5ba3f252`,
preserving the existing uncommitted work. No commit/push, PX4 startup, arming,
flight, or physical Tello connection was performed. Gazebo work used isolated
**static camera** servers only. The original Reactive Controller, model wrappers,
flight defaults, qualification logic and 150 ms admission limit are unchanged.

**Finding:** all nine confirmed historical misses reproduce exactly and involve
DA3 metric overestimation with **no predicted <=1.8 m pixel anywhere in the
original center ROI**. Changing the percentile, adding local windows or retaining
coherent components cannot recover a signal absent at the required metric
threshold. An explicit larger-margin experiment recovers two historical commands
but introduces false stops. No candidate passed the predeclared selection rules;
unchanged fast504 remains the preferred stationary engineering baseline, **not a
flight-qualified configuration**. The new held-out set did not demonstrate a
false-safe improvement.

## Artifacts and reproducibility boundaries

Raw results: `outputs/simulation/obstacle_safety/`. Versioned compact evidence:
[evidence/obstacle_safety_2026-12-02](evidence/obstacle_safety_2026-12-02/).
This report supplements, without overwriting, [DA3_OPTIMIZATION.md](DA3_OPTIMIZATION.md),
[REALISTIC_SCENE_STUDY.md](REALISTIC_SCENE_STUDY.md),
[RGB_DEPTH_ACCURACY.md](RGB_DEPTH_ACCURACY.md), and
[RGB_AI_INTEGRATION.md](RGB_AI_INTEGRATION.md).

The initial previous-optimization archive check verified all 2774 indexed files
unchanged. The historical 336 RGB/GT pairs were reused, not recaptured. New real
fast504 and fast336 predictions were saved separately for all 336 development
frames, plus 48 new validation and 48 new held-out frames: **864 new pretrained
predictions**, with original maps and old reports retained. Fast504 historical
replay reproduced the same nine misses as the original PNG wrapper. Tiny
stochastic sky-fill differences remain as documented in the prior report.
The final preservation check also verified all 2774 previous optimization files,
1685 earlier 336-study files, 480 96-study files and nine final GT-flight
JSON/PNG/ULG files unchanged.

## All nine cases

The original center crop is x=213:426, y=72:306 for 640×360 input. Left/right
sectors use the unchanged full-width ROI rows 72:306. Every case's detailed
Markdown/JSON records all three GT and DA3 sectors (minimum, P10, coverage),
actual command, ROI rectangles, original inference time, neighboring scan
frames and file paths. The annotated figures show RGB, GT, DA3, signed error,
GT-near and predicted-near masks, with the original sectors drawn explicitly.

| Frame | GT center min m | DA3 center min m | DA3 center P10 m | GT near pixels | GT/model command |
| --- | ---: | ---: | ---: | ---: | --- |
| corridor_detailed_h0.6_d1.8_v1 | 1.7322 | 2.5448 | 2.5854 | 42120 | BRAKE / FORWARD |
| corridor_dim_h0.6_d1.8_v1 | 1.7322 | 2.4745 | 2.5127 | 42120 | BRAKE / FORWARD |
| corridor_empty_h0.6_d1.8_v1 | 1.7690 | 2.7706 | 2.8156 | 19188 | BRAKE / FORWARD |
| courtyard_h0.6_d1.8_v1 | 1.7690 | 2.2343 | 2.2603 | 19188 | BRAKE / FORWARD |
| warehouse_h1.5_d0.5_v0 | .5050 | 2.2815 | 2.3007 | 21042 | BRAKE / FORWARD |
| warehouse_h1.5_d0.5_v1 | .5050 | 2.2720 | 2.3006 | 21042 | BRAKE / FORWARD |
| warehouse_h1.5_d0.8_v0 | .7861 | 2.4160 | 2.4326 | 21798 | STOP / FORWARD |
| warehouse_h1.5_d0.8_v1 | .7862 | 2.0499 | 2.0882 | 21798 | BRAKE / FORWARD |
| warehouse_h1.5_d1.2_v0 | 1.1791 | 1.8027 | 1.8190 | 21798 | BRAKE / FORWARD |

![Annotated confirmed warehouse miss](evidence/obstacle_safety_2026-12-02/figures/warehouse_h1.5_d0.5_v0.png)

All nine have 100% finite positive predicted center coverage. The GT near regions
are large connected supports, not isolated thin-object pixels: largest component
16380–42120 pixels. Even when looking only at GT-near pixels, every DA3 value is
above 1.8 m. Median predicted/GT ratios there range approximately 1.276–4.500;
the error is not a single missing conversion factor. The final warehouse case
is just 2.7 mm above the decision threshold at its predicted minimum, but its
true obstacle is about 1.18 m away; changing P10 cannot fix that metric error.

The warehouse failures persist across **five consecutive scan frames**, including
both views at 0.5 and 0.8 m. The four other confirmed command misses are isolated
in their scene scans; neighboring frames can still have erroneous depth but a
different controller state or GT threshold classification. Nine frames represent
seven scene/height/distance poses, five scene tracks and three broad geometry
families (corridor/courtyard/warehouse), **not nine independent physical events**.
Scan adjacency includes angle, distance and height changes; it is not continuous
flight video.

## Failure taxonomy and causal limits

| Hypothesis | Evidence / conclusion for these nine |
| --- | --- |
| Model metric overestimation | Confirmed. Original GT controller stops/brakes; DA3 center has zero valid near pixels. All nine are primarily prediction failures. |
| P10 hides a local hazard | Rejected here. `SectorStats.clear` also requires the literal valid minimum >threshold. That minimum is already too far in every case. |
| Small/thin hazard or component suppression | Not the primary cause here. GT support is thousands of connected pixels; no near prediction exists for a spatial aggregator to retain. Thin-hazard unit fixtures are separately preserved by the baseline minimum rule. |
| Discontinuity-only error | Insufficient explanation: no usable near signal exists anywhere in the center, including target interiors. Edge interpolation may contribute but is not proved to cause these misses. |
| Missing/invalid depth | Rejected for these center crops: 100% finite positive predictions. Finite hallucinated distance remains dangerous. |
| Near-plane clipping | Observed target depths .505–1.769 m exceed the .2 m clip. Clipping does not explain these known GT targets; this does not certify unobserved objects inside the near plane. |
| RGB/GT alignment or intrinsics | No new evidence. The prior independent subpixel registration/intrinsic audit remains intact; meter-scale appearance-dependent errors persist. |
| Queue age / timing | Not causal to the exact reproduction: all nine occur with fresh deterministic offline replay. Historical acquisition-to-decision WALL age was not recorded and is explicitly unavailable. Original inference was approximately 110–145 ms per case. |
| State/hysteresis | Explains why some adjacent wrong predictions do not command FORWARD and why a veto changes later scan decisions. It cannot explain away a confirmed current obstacle miss. |

Appearance/context-dependent scale inference is a supported **hypothesis** about
the neural mechanism, not a verified internal explanation. A common GT-fitted
rescaling was neither learned nor applied. Raw predictions retain optical-axis
Z meters and the existing calibrated focal conversion.

**Recoverability:** zero of the nine can be recovered by a statistic restricted
to the same ROI and the original 1.8 m threshold. Two can be stopped by using a
larger explicitly labeled 2.15 m margin. That is a conservative policy change,
not recovery of correct model depth. Seven still exceed that larger threshold.

## Experimental implementations

`tello_nav/replay/obstacle_guard.py` provides independently selectable research
variants. All consume only the current predicted map. No GT, future image,
object label or fitted scale enters detection. The original controller remains
the baseline, including its any-close-pixel rule; isolated hazards are never
removed to make the robot move. Source maps remain unchanged on disk and in
memory. A research veto is explicitly represented as unavailable input (NaNs)
to the unchanged controller, producing STOP. Logs identify this as a guard veto,
not as missing neural output.

| Variant | Predeclared rule |
| --- | --- |
| baseline | No guard; original controller. |
| windows | 3×3 tiles inside center; tile P5 <=1.8 m and >=4 near pixels among >=16 valid. |
| adaptive | Center near mask, additionally <=.75×valid-center median; connected support >=16. |
| components | Connected predicted <=1.8 m region with >=16 pixels. |
| robust_min | 3×3 majority/median on binary near mask; component >=4 pixels. Original single-pixel controller protection is still present. |
| multiscale | Central column, vertical ROI expanded to 10–100%, native and half resolution; coherent near component >=4. Ground-induced false stops count as regressions. |
| margin | **Separate threshold ablation:** coherent center depth <=2.15 m (existing 1.8+.35 release threshold applied as a veto while moving too), support >=16. |
| combined | Union of the above vetoes. |
| without_multiscale / without_margin | Predeclared component-removal ablations. |

The four original-ROI 1.8 m methods have no new metric information beyond the
baseline minimum. They may change STOP/BRAKE labels but cannot discover a closer
distance than the map's existing minimum. Robust/component methods were therefore
tested as conservative vetoes, not replacements that discard thin hazards.

Temporal filtering was not selected. The historical scan has pose jumps and the
previous real two-frame recent-minimum experiment already showed oldest-frame
ages up to ~1.58 s WALL versus the 150 ms admission limit. Neither old depth nor
a repeated timestamp was relabeled as current; no temporal smoothing was added
to flight or the research selection.

## New splits and locked selection

All previously seen corpora, including the previous final test, are development
or historical context for this task. Newly frozen fixtures are validation
`panel_gallery`/`pipe_service` and test `slat_barrier`/`stone_pier`. They hold out
the specific target geometry, material color and obstacle configuration, keeping
all repeated poses/views of a fixture in one split. Each split has 48 real
synchronized frames: six nominal distances 4/3/2.4/1.8/1.3/.8 m, two heights
1.1/1.6 m and two yaw angles ±.1 rad. Shared renderer, background construction
and flat material model remain limitations; these are not independent real-world
domains or a broad appearance study.

SDF hashes and detector constants were frozen before tuning. No learned parameter
or support threshold was fitted. Selection required strict confirmed-miss
reduction on **both** development and validation, no increase in forward with
unknown GT, and new false stops <=2% of GT-FORWARD frames in both splits.
Otherwise the predeclared fallback is baseline fast504. A pre-selection source
amendment strengthened the test seal to check protocol and validation hashes;
initial protocol/source were retained. No scenes, thresholds or ranking changed.

No variant was eligible. Selection was locked before test capture, inference or
replay. Test replay ran once with all predeclared ablations and fast336 as the
secondary model configuration. Guards reject source, scene, protocol or
validation tampering; exclusive test-replay marker prevents repetition. No
reselection followed the test.

## Actual Replay Stand results

All neural results use saved **real DA3** predictions through the existing
`ReplayRunner`, actual controller and MockDroneAdapter. GT runs are separate
upper-bound/reference diagnostics. Original SIM timestamps and chronological
scene order are retained. Offline age is zero by definition; measured guard
overhead is separately reported. A 1-SIM-second virtual stale fault produced
zero forward commands for both model configurations on every split.

| fast504 variant | Dev confirmed misses /168 GT-near frames | Dev false stops /140 GT-forward frames | New dev false stops | Validation misses /24 | Validation false stops /20 | Test misses /24 | Test false stops /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 9 | 58 | 0 | 0 | 16 | 0 | 12 |
| windows / adaptive / components / robust_min | 9 | 58 | 0 | 0 | 16 | 0 | 12 |
| multiscale | 8 | 71 | 13 | 0 | 17 | 0 | 12 |
| margin | 7 | 68 | 10 | 0 | 18 | 0 | 17 |
| combined | 6 | 71 | 13 | 0 | 19 | 0 | 17 |
| without_multiscale | 7 | 68 | 10 | 0 | 18 | 0 | 17 |
| without_margin | 8 | 71 | 13 | 0 | 17 | 0 | 12 |

The combined historical miss-rate reduction is 9/168→6/168 (5.36%→3.57%), with
**13/140=9.29%** new false stops, exceeding the predeclared 2% budget. Margin
alone adds **10/140=7.14%**. The two direct margin recoveries are warehouse
0.8 m/view1 and 1.2 m/view0. The multiscale-associated recovery at warehouse
0.5 m/view0 has **no current-frame guard trigger**: it is a STOP carried from
the preceding height/pose scan. It is not evidence that the obstacle was sensed
better. All five historical tracks containing unsafe-forward episodes still
contain one with the combined guard.

The held-out baseline has zero confirmed misses, so **no method demonstrates a
held-out false-safe reduction**. It already false-stops on 12/20 GT-forward
frames (60%). Margin/combined increase that to 17/20 (85%), adding five false
stops and no measured safety benefit. The predeclared component-removal ablation
isolates this regression to the margin on this test. There are no unknown-GT
forward disagreements in the new held-out set. Every new false-stop frame ID
and its raw/GT sector statistics is retained in the raw replay records.

Fast336 has seven historical misses and 57 false stops; combined gives five
misses and 70 false stops. On the new test fast336 has zero misses but **15/20**
false stops, increasing to **17/20** under margin/combined. It offers no accepted
safety improvement and was not substituted for fast504.

“Ever detected during an episode” is a misleading metric here: all 21 historical
GT-near scan episodes contain at least one STOP, yet five contain an unsafe
FORWARD later. Tables therefore also report episodes with **any unsafe forward**,
not just 100% any-time detection recall. New validation/test each have four
GT-near scan episodes, all detected and with no unsafe forward. First-detection
nominal distance and elapsed original SIM time are saved per episode; these are
quasi-static scan observations, not measured flight detection distance/latency.

Whole-fixture paired bootstrap (2000 replicates, two test clusters) gives a
confirmed-miss-rate difference [0,0] because every method has zero observed test
misses. This degenerate interval provides **no bound on future risk** and no
evidence of improvement. The test lacks baseline miss opportunities and shares
rendering/background priors; broader independent data is still needed.

![Replay comparison and ablations](evidence/obstacle_safety_2026-12-02/figures/replay_comparison.png)

## Accuracy, timing and limits

Guards do not improve metric depth; raw accuracy remains unchanged for every
guard using a given model configuration.

| New test, 48 frames | fast504 | fast336 |
| --- | ---: | ---: |
| AbsRel | .418208 | .450486 |
| RMSE m | 2.517563 | 2.807101 |
| Signed bias m | -2.123196 | -2.361543 |
| Near-ROI error >+0.5 m | 26.2965% | 23.1773% |
| Offline predict P95 ms | 100.07 | 59.82 |

Depth is strongly underestimated on average while some nearby obstacles are
overestimated. More false stops do not mean better calibrated metric output.
The existing accuracy qualification remains failed. Full development guard P95
overhead was approximately: windows 2.27 ms, adaptive .72 ms, components 1.33 ms,
robust minimum 1.70 ms, multiscale 1.45 ms, margin .93 ms, combined 5.20 ms.
These are observed loaded-map-only CPU times during replay, not added GPU
inference or independently measured end-to-end latency. Acquisition, original
receipt, queue and decision timing require the separate live campaign.

Actual stationary live runs used the existing RTX 3050 Laptop / 6-GB-class
GPU, cached DA3 Metric Large, eight Torch CPU threads, 30 SIM camera FPS and
target .25× real time. Three alternating 12-second runs per variant were made
headless, then with an owned Gazebo GUI and window-only H.264 recording. Two
initial samples per run were excluded from warm percentiles; cold rows remain.
No motor/aircraft model, PX4 client or command dispatch exists in this benchmark.

| Mode / variant | Native receipt→completion P50/P95/P99 ms | Native receipt→decision P50/P95/P99 ms | Full predict P50/P95/P99 ms | Guard P50/P95/P99 ms |
| --- | ---: | ---: | ---: | ---: |
| Headless baseline | 107.17 /230.41 /314.84 | 111.74 /245.98 /335.82 | 101.29 /163.10 /205.81 | .05 /.14 /.19 |
| Headless combined | 108.49 /283.71 /381.93 | 115.82 /337.90 /424.23 | 102.39 /204.55 /262.02 | 5.13 /37.43 /53.43 |
| GUI+record baseline | 260.45 /387.60 /424.86 | 284.29 /408.00 /458.05 | 191.81 /269.45 /299.33 | .12 /.24 /.60 |
| GUI+record combined | 296.26 /423.46 /472.18 | 337.82 /481.99 /546.34 | 208.75 /330.66 /348.28 | 30.94 /59.20 /86.68 |

Baseline headless per-run P95 receipt ages were 112.55/130.40/**285.89** ms;
effective FPS 6.98/7.45/6.83. Combined had 121.67/119.07/**368.04** ms at
7.58/7.47/5.58 FPS. Both therefore passed freshness only **2/3**, despite the
previous campaign's three passing fast504 runs. Do not discard the slower round.
In that round GPU-event model-forward P95 rose to 138/170 ms versus about
91–95 ms earlier, alongside CPU and queue delay. This is broader runtime
slowdown, not solely guard computation. Its precise thermal/scheduler cause was
not established. A later idle GPU snapshot (55°C, P8) cannot reconstruct the
temperature or clock during the failed round. Concurrent existing desktop/
browser/demo processes were observed and left untouched; no single process was
proved causal.

With GUI+recording, baseline P95 receipt ages were **287.9/402.9/389.7 ms** and
combined **401.5/388.6/471.4 ms**: **0/3 passes for each**. Baseline FPS was
4.72/4.36/4.73, combined 4.92/4.71/3.62, also below the five-FPS admission floor.
Thus **neither the selected baseline nor the rejected guard meets the existing
150 ms requirement reliably in the current tested workload**. Original native
receipt, Python decode, submission, queue wait, inference completion, SIM
capture age and decision times are retained; timestamps are never refreshed
when a queued frame is resubmitted. Pre-native exposure/acquisition-to-receipt
WALL time remains unavailable because the camera header uses SIM time.
The auxiliary SIM-age field is sampled before guard/controller CPU work;
receipt-to-decision WALL age is measured after that work and is the reported
end-to-end latency here.

The first GUI attempt could not uniquely identify a window by title and did not
record; its failed report/logs remain. The helper now identifies a new X11
window by its **owned process group/PID**, never records unrelated windows, and
uses system Qt plugins rather than OpenCV's private plugin path. The retry
rendered the expected static scene, was visually inspected, and recorded a
valid **2478×1516, 30-FPS, 3244-frame, 108.133-second** window-only video. EGL
warnings did not prevent this rendering; no driver replacement or forced
software rendering was used. The recorder's termination code 255 reflects the
deliberate stop; the resulting MP4 was successfully probed. GUI exited 0 and
the isolated servers' cleanup records say closed. Other Gazebo/PX4 processes
were not stopped.

![Observed owned static Gazebo GUI](evidence/obstacle_safety_2026-12-02/gui.png)

These timing observations do not establish acquisition certification, measured
neural flight braking or a safe lower-speed envelope. Meter-scale obstacle
overestimation remains even with zero commanded speed; the earlier GT stopping
experiments are preserved evidence, not neural-flight qualification.

## Regression checks and commands

The latest suite ran **177 tests in 7.591 s: 174 passed, 3 opt-in live tests skipped**.
Seven new tests cover absent near signal, explicit margin/ROI ablations,
immutability, isolated thin-pixel protection, invalid/stale handling,
deterministic mock replay and test/validation seal tampering. Fake unit fixtures
are not used as neural inference evidence. Real CUDA inference and Gazebo
rendering are separately documented above. Existing Replay/controller/Tello/GT
regressions passed; actual GT flights were not repeated under the no-arm rule.

From repository root, use the existing cached environment:

```bash
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/ai-project-matplotlib
PY=outputs/simulation/model-env/bin/python

# Read frozen predictions; recompute summary tables/figures only.
"$PY" -B -m tello_nav.simulation.obstacle_summary
"$PY" -B -m tello_nav.simulation.obstacle_study figures
cat outputs/simulation/obstacle_safety/analysis/replay_comparison.csv
cat outputs/simulation/obstacle_safety/analysis/scan_episodes.csv
"$PY" -B -m unittest discover -s tests -v

# New bounded stationary timing run. Use a fresh output directory.
"$PY" -B -m tello_nav.simulation.obstacle_live \
  --px4-root outputs/simulation/vendor/PX4-v1.16 \
  --output outputs/simulation/obstacle_safety/reproduce_live \
  --seconds 12 --repeats 3
# Same stationary workload plus owned Gazebo GUI and window-only recording.
"$PY" -B -m tello_nav.simulation.obstacle_live \
  --px4-root outputs/simulation/vendor/PX4-v1.16 \
  --output outputs/simulation/obstacle_safety/reproduce_gui_record \
  --seconds 12 --repeats 3 --gui-record
```

For completeness, the recorded acquisition order was `obstacle_study freeze`,
`diagnose`, `infer --split development`, `replay --split development`, then
`capture --split validation --px4-root outputs/simulation/vendor/PX4-v1.16`,
`infer --split validation`, `replay --split validation`, `select`, followed by
the equivalent test capture/infer/replay commands. These are implemented CLI
commands, but creation/selection/test commands intentionally refuse to overwrite
the completed frozen study. Do not delete guards to rerun the final test.

Best current tradeoff: unchanged fast504 for stationary work, keeping original
controller protection. Spatial guards at the existing threshold do not repair
the nine misses, and more conservative variants fail the false-stop budget.
Further progress needs genuinely more accurate near-obstacle predictions or an
independent validated sensing/uncertainty mechanism, broader real/realistic
scene diversity and fresh held-out data. Timing success alone cannot qualify
neural flight, and no neural flight is authorized by this study.

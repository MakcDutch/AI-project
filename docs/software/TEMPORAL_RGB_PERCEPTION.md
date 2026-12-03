# Temporal RGB perception: optical flow, TTC and DA3

2026-12-02. Offline, non-flying research on the existing `main` checkout.
Original controller, DA3 fast504, calibration, GT flights and qualification checks
are preserved. No PX4 was launched, no drone armed or flown, no physical Tello
connected, and no commits or pushes were made.

## Architecture and scope

`tello_nav/temporal/flow.py` implements a bounded two-image RGB-only estimator.
`study.py` provides camera-only capture, real cached DA3 inference, development
selection and mock replay. `report.py` summarizes saved results and creates
RGB/flow/GT/DA3 preview videos. None is wired into flight or qualifies navigation.

Sparse pyramidal Lucas–Kanade uses up to 350 Shi–Tomasi features, a 21-pixel
window and three pyramid levels. Correspondences require successful forward and
backward tracking, finite coordinates, image bounds and <1 pixel round-trip
error at 320×180 working resolution. Dense Farneback uses a fixed grid with
texture and forward/backward consistency filtering. Insufficient spatial spread
or fewer than 20 distributed tracks makes motion unobservable. No neural flow
model, additional checkpoint or training was introduced.

A robust partial-affine/similarity fit separates in-plane rotation, translation
and isotropic scale. Expansion `alpha=(trace(A)/2-1)/dt` gives approximate
`TTC=1/alpha` when positive. The fitted focus solves `(I-A)f=b`. Validity requires
>=60% inliers, median fit residual <1.5 pixels, positive expansion >.001/s,
focus within 90 pixels of image center and fitted in-plane rotation <.03 rad.
These are heuristic observability checks, **not calibrated confidence**.
Per-sector radial expansion diagnostics use the original normalized ROI and
thirds. The primary fit still uses distributed full-image features and can be
dominated by background; it is not a local obstacle segmenter.

The separate flow-energy alarm is P75 motion >10 pixels/s. Motion energy alone
is not obstacle approach: lateral movement and rotation can trigger it. Flow
validity is distinct from valid TTC. Missing flow/TTC is UNKNOWN, never evidence
of clearance. Standalone flow/TTC rows are **risk-classifier diagnostics**, not
metric depth providers or flight commands. No metric distance is fabricated
from TTC. Fusion rows run the actual ReplayRunner, ReactiveController and
MockDroneAdapter; an explicit research risk veto passes unavailable depth to
produce STOP. Original maps remain unchanged. When temporal evidence is unknown,
fusion retains the DA3 baseline and records the uncertainty; it does not certify
that baseline as clear or safe.

No metric DA3/TTC disagreement score is computed: TTC is not distance, and no
independent runtime ego-velocity was supplied. Trajectory GT velocity is used
only for evaluation labels, never to correct DA3 or the detector.

Six comparisons are implemented: DA3; flow energy; valid TTC; DA3+flow;
DA3+TTC; DA3+flow+TTC. The default 1.8 m controller threshold and all flight
admission checks remain unchanged. TTC thresholds 2/3/4 SIM seconds were compared
only on development. The locked choice is 2 SIM seconds, minimizing confirmed misses
then new false stops for sparse-LK DA3+TTC. This tie-break does not establish an
acceptable operating envelope. Dense flow is a separate classical baseline.

## Historical data and new trajectories

The nine historical misses have isolated scan frames and pose/angle/height
changes, not usable continuous onboard RGB history. The previous 42-frame
approach corpus is also a stepwise scan. The available GUI video records an
external stationary scene view, not the onboard camera trajectory.
**Zero of the nine historical cases is temporally evaluable. Zero historical
recoveries can be claimed.** Their existing evidence was not overwritten.

The new dataset uses isolated Gazebo static-camera servers and the verified
RGB/depth pinhole rig. A scripted kinematic trajectory places the camera at
closely spaced sampled poses while the world is paused and advanced by known
simulation steps. Each saved RGB/depth pair has original native receipt and SIM
stamps, observed model pose/quaternion, optical-camera x and yaw. Observed model
positions must match the intended pose within 2 mm before saving. Translation
and velocity labels derive from **observed pose differences and actual RGB
stamp differences**, not commanded velocity alone.

This is a **frame-sampled offline renderer**: poses are updated discretely;
intermediate 30-Hz native publications are decimated, no motion blur or inertial
camera/drone dynamics is simulated. It is not a continuous physical velocity
experiment. Stored frames form a coherent prescribed sampled trajectory; they
are not unrelated stationary images paired to invent flow. The paused-clock
wait condition was corrected during capture to use rendered image timestamps;
all initial captures remain intact. Sampling jitter is retained in the original
stamps. It must not be hidden by replacing stamps with frame-index/FPS.

Ten modes are captured in each context: textured wall, ambiguous wall, small
central obstacle, thin pole, clutter, stationary camera, yaw rotation only,
translation+yaw, lateral movement and dim illumination. Each has 18 frames.
Nominal sampled rates are 5 or 10 SIM FPS, nominal forward speeds .5 or .25
m/SIM-second; rate and speed are paired, not a full factorial ablation. Camera
height is 1.3 m. Some slower sequences do not enter the controller's near region
within their short duration and serve as prehazard controls. Pose/timestamp
metadata supports checking what motion actually occurred.

Separate generated development, validation and test contexts keep every mode/
view of one context in the same split. Context wall dimensions, material colors
and surrounding geometry differ, but share procedural templates, obstacle
families and rendering. Thus this is a **limited fixture-context holdout**, not
strong evidence on unseen geometry families or real imagery. No random
frame-wise split was used. Test pixels were captured only after selection was
locked; test evaluation has an exclusive once-only marker. The RGB algorithm
hash is checked before evaluation. No threshold was selected from validation or
test. Template reuse and small event count limit any generalization claim.

A separate warehouse trajectory at 1.5 m camera height approaches from nominal
1.5 to .65 m. It uses the old warehouse geometry but **new temporal RGB**, with
locked thresholds and no reselection. It is a post-selection diagnostic analogue,
not a held-out result or actual recovery of an original historical frame.

All TTC quantities use seconds of the original SIM capture clock, not elapsed
WALL processing time. Preview videos play at the nominal sampled SIM rate.

GT depth is used only for evaluation and GT ReplayRunner diagnostics. Geometric
TTC labels are provided only for unrotated planar wall approaches with positive
observed x closing speed. They use distance to the reference x=6 m wall plane
divided by observed interframe closing speed. This assumes continuation of the
sampled motion, not measured instantaneous velocity or guaranteed collision time.
Small objects, clutter, rotation, lateral motion and stationary views have no
claimed simple plane TTC truth. Partial-affine TTC also assumes approximately
rigid expansion and suitable scene structure. Perspective yaw, moving objects,
parallax, occlusion, points near the focus and texturelessness can violate it.
No gyro/IMU compensation was implemented and no Tello IMU capability is claimed.

## Evaluation semantics and limitations

All DA3 results use actual cached pretrained Metric Large fast504, official RGB
preprocessing and existing metric/focal adapter. No weights or packages were
downloaded, no GT scaling was applied, and DA3 was not retrained. Controller
sectors and original timestamps are retained. Standalone temporal methods report
alarm-classification misses/false alarms separately from actual fusion commands;
UNKNOWN is excluded from confident negative decisions and reported explicitly.

A confirmed fusion miss means forward request with known GT center depth <=1.8 m.
False stop means GT controller FORWARD but fused controller not FORWARD. Unknown
coverage and insufficient tracks must not be counted as successful obstacle
detection. Any-time STOP can arise from startup/recovery or wrong DA3 depth;
it does not establish event detection recall. Sequence-level unsafe-forward
counts are reported alongside frame counts. Detection/lead-time certification
and independent event confidence intervals are not established by these short
sampled trajectories. Ground-truth-only replay is an upper-bound reference, not
neural model performance.

The threshold is temporal, not a distance replacement: a 2-second TTC alarm
can remain off for an obstacle inside 1.8 m at a slow approach. Standalone TTC
must not replace metric protection. Flow-only and TTC-only experimental outputs
are not exposed as metric maps or used to command any vehicle.

## Timing and safety

Optical flow is CPU-only. The saved per-frame wall runtimes include extraction,
forward/backward checking and TTC fitting; extraction versus TTC was not timed
with separate fences. Resource profiling records process CPU time, peak RSS and
OpenCV thread count. DA3 inference records wall time; later inference processes
also record Torch allocated VRAM, process RSS and CPU time. These are footprints
and cumulative CPU measurements, not continuous GPU-utilization telemetry.

A sum of separately measured DA3 and temporal compute durations is explicitly
labeled **offline sequential compute estimate**. It excludes live acquisition,
transport, queuing, controller and dispatch overhead and is not a measured frame
age. Original receipt stamps are preserved; cached data was not relabeled fresh.
A separate stationary technical live benchmark measured native receipt through
real flow/DA3/controller computation (results below). It did not exercise moving
hazard response or repeat GUI/recording qualification. The previous actual
GUI/recording campaign failed the 150 ms limit; adding temporal work does not
repair or supersede those results. The admission
limit stays 150 ms. GPU contention is avoided by classical CPU flow, but CPU
thread contention can still increase total latency.

## Executed results

All three 10-sequence contexts and the separate warehouse analogue completed:
**31 sequences, 558 synchronized RGB/depth pairs and 558 real fast504 predictions**.
Capture checks found strictly increasing timestamps and matching RGB/depth
stamps. The reference planar-wall checks agree with observed optical x to
approximately 1 micrometer in the development examples; exact per-sequence
quality values and actual finite-difference velocities are archived.

| Held-out test, 180 frames /27 GT-near frames | Confirmed/classifier misses | False stops/alarms | TTC UNKNOWN |
| --- | ---: | ---: | ---: |
| DA3 actual controller | 0 | 143 | N/A |
| LK flow energy classifier | 0 | 68 | 85 flow-UNKNOWN |
| LK TTC classifier | 8 | 0 | 155 |
| DA3 + LK flow | 0 | 143 | 155 TTC-UNKNOWN |
| DA3 + LK TTC | 0 | 143 | 155 |
| DA3 + LK flow + TTC | 0 | 143 | 155 |
| DA3 + Farneback TTC | 0 | 143 | 180 |

Standalone classifier rows exclude UNKNOWN from confident negative decisions:
zero misses with many UNKNOWNs is **not zero risk** or comparable coverage.
No standalone temporal output is a vehicle command. The DA3 baseline already
stopped on **all 143 GT-FORWARD frames**: the fusion result is a saturated false-
stop baseline, not demonstrated safety. No held-out DA3 miss was recovered,
and no new false stop could be introduced in frames already stopped. All
fusion variants are observationally unchanged in this test. Scene-template
reuse, short clips and absent baseline miss opportunities prevent a claim of
independent generalization or a fair robust false-stop budget certification.

Sparse LK produced 25/180 valid test TTC estimates; only **12** have eligible
planar GT. Their conditional mean absolute TTC error is **0.02388 SIM seconds**.
This describes a small observable subset, not overall TTC accuracy. Farneback
has **zero** valid TTC estimates on the held-out contexts under the predeclared
checks. Validation LK had 12 eligible GT pairs with MAE .02762 SIM seconds.
Missing estimates remain failures of observability, never successful detection.

The warehouse diagnostic reproduced **eight DA3 unsafe-forward frames out of
18 GT-near frames**. Both LK and Farneback fusion leave all eight misses in place:
**zero recovered analogue frames**. Both produce nominally valid TTC on 17/18
frames, yet LK estimates are around 17–19 seconds and dense estimates around
22–27 seconds, far too large to trigger the locked 2-second alarm. A GT-only
post-hoc track audit shows why good global fit is insufficient: across the
sequence only **21/1539 LK center tracks** and **3/535 dense center tracks** lie
on GT-near surfaces in their source images. Track totals reuse features across
frames and are not independent samples. The background dominates expansion;
large untextured foreground hazards remain weakly observed. Neither tracking
confidence nor a small global fit residual proves nearest-obstacle observability.
GT was used for this audit only, never feature selection or prediction.

All test contexts and the analogue retain full mode-level raw results, timestamps,
tracks, states and risk values. No post-test threshold adjustment was made.
The 2-second policy is also not a substitute for 1.8 m protection at low speed.
The current approach is promising as a **conditional motion cue**, but this
study does not demonstrate a navigation safety improvement. Foreground tracking,
local observability and rotation handling require more work before considering
heavier flow networks or flight.

### Actual stationary technical timing

One bounded 12-second run per method, 30 SIM FPS /target .25×, headless, real
native transport, cached DA3 CUDA inference and original controller; no dispatch.
Two initial outputs per run are excluded from warm percentiles, but cold rows
are saved. This is stationary observability/timing, not temporal hazard validation.

| Stage, P50/P95/P99 WALL ms | LK + DA3 | Farneback + DA3 |
| --- | ---: | ---: |
| Current native receipt → depth completion | 106.55 /112.58 /121.21 | 136.45 /169.77 /209.18 |
| Current native receipt → controller decision | 110.22 /117.14 /124.28 | 162.21 /191.70 /219.77 |
| Previous contributing receipt → decision | 239.46 /256.12 /261.74 | 292.39 /333.53 /352.22 |
| Flow + TTC computation | 5.83 /8.23 /11.32 | 30.47 /48.22 /54.88 |
| Real model predict | 96.79 /100.54 /102.56 | 100.85 /108.81 /138.39 |

Effective perception FPS was **6.91 /7.48** for LK/dense respectively. LK passed
current-frame receipt-completion P95 <=150 ms in this **single stationary run**;
dense failed. The previous contributor's older receipt is preserved separately,
not refreshed to the current time. That history span is descriptive; the existing
admission contract uses current-frame completion age. These observations do not
establish repeated-load reliability, exposure-to-native delay, moving hazard
latency or GUI/recording performance. No relaxed deadline or flight qualification
is inferred from LK's pass.

Held-out offline flow+fit P50/P95/P99 was **2.29/5.24/7.06 ms LK** versus
**24.53/36.56/43.46 ms dense**. The sequential offline compute sums in the
summary remain estimates, distinct from measured stationary receipt ages.
A separate development profile measured LK .126 s WALL/.673 s process CPU and
dense .584 s WALL/.681 s CPU over 18 frames including RGB loading; OpenCV used
16 threads, peak process RSS ~65/69 MiB. These are cumulative CPU times and
memory footprints, not a continuous utilization trace. Test DA3 inference used
~1466.42 MiB peak Torch allocation and ~3402.95 MiB peak process RSS; 180 saved
predictions took 20.16 s WALL and 34.84 s process CPU. Renderer/context/system
memory are additional. Continuous GPU utilization was not measured.

## Tests and preserved evidence

**184 tests in 8.245 s: 181 passed, 3 opt-in live tests skipped.** Seven added
unit tests cover stationary/textureless frames, controlled expansion, rotation,
lateral translation, missing/invalid frames, irregular stamps, failed tracking
and bounded-state reset. Known synthetic transforms are mechanical unit checks,
not neural or real-scene evidence. The captured trajectories, real predictions,
mock replays and stationary native timing are the separate executed experiments.

Hash checks verified unchanged: 1287 previous obstacle-study artifacts, 2774
optimization artifacts, 1685 historical 336-study artifacts, 480 96-study files
and all nine final GT-flight JSON/PNG/ULG files. The original source wrappers,
controller and drone adapters have no new changes. All owned camera servers
closed; unrelated existing simulation processes were left untouched.

Compact results and annotated previews are saved in
[evidence/temporal_rgb_2026-12-02](evidence/temporal_rgb_2026-12-02/).

![Temporal results and observability](evidence/temporal_rgb_2026-12-02/results.png)

[Warehouse preview video](evidence/temporal_rgb_2026-12-02/analogue_warehouse.mp4),
[textured approach](evidence/temporal_rgb_2026-12-02/test_textured.mp4),
[rotation control](evidence/temporal_rgb_2026-12-02/test_rotation.mp4).

![Warehouse failure analogue](evidence/temporal_rgb_2026-12-02/analogue_warehouse.png)

## Reproduction

From the repository root, with the existing model environment/cache:

```bash
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
PY=outputs/simulation/model-env/bin/python

# Read saved evaluation; create summaries, annotated images and AVI previews.
"$PY" -B -m tello_nav.temporal.report
"$PY" -B -m tello_nav.temporal.figures
cat outputs/simulation/temporal_rgb/analysis/summary.json
"$PY" -B -m unittest discover -s tests -v
```

A new stationary technical timing run requires a fresh output directory:

```bash
"$PY" -B -m tello_nav.temporal.live \
  --px4-root outputs/simulation/vendor/PX4-v1.16 \
  --output outputs/simulation/temporal_rgb/reproduce_stationary_live
```

The recorded campaign order is `python -m tello_nav.temporal.study freeze`, then
`capture --split development --px4-root outputs/simulation/vendor/PX4-v1.16`,
`infer --split development`, `evaluate --split development`; validation capture/
infer/evaluate follow, then test capture/infer/evaluate with the locked threshold.
The optional diagnostic uses `--split analogue --mode warehouse` with capture,
infer and evaluate. All are implemented CLI commands. Dataset/inference folders
and selection/test markers intentionally refuse overwriting the completed study.
Do not delete the guards to repeat the final test. Reports can be regenerated
from saved predictions. No flight-start command is part of this workflow.

## Interpretation

Optical expansion can provide a metric-scale-independent motion cue on textured,
approximately planar forward approaches. This does not prove that it recovers
DA3's confirmed obstacle misses. The original nine cannot be evaluated temporally;
new analogue outcomes must be identified separately. No system is qualified for
flight. Useful next work requires longer genuinely continuous RGB sequences,
well-observed localized hazards, independent scene families and acquisition-to-
decision timing under load, without weakening qualification.

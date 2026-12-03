# DA3 metric inference optimization and independent evaluation

Date: 2026-12-02. Repository: `main`, starting commit
`ec06c6df3a7ae1f48e7315afb21648ab5ba3f252`. No commits, pushes, training,
PX4 arming, neural flight, or physical Tello operations were performed.
Existing local work and all historical predictions were retained.

**Result:** avoidable inference overhead was reduced without changing metric
predictions at native resolution. A validation-selected lower resolution also
reduced near-obstacle positive errors, but **regressed on held-out overall depth
accuracy**. Neither result qualifies DA3 for flight. The 150 ms admission ceiling,
controller, qualification checks, original model wrappers and flight defaults
remain unchanged.

## Evidence and protocol

The raw experiment root is `outputs/simulation/da3_improvement/`; compact results,
CSV tables, plots, hashes and test logs are archived in
[evidence/da3_optimization_2026-12-02](evidence/da3_optimization_2026-12-02/).
This follows [REALISTIC_SCENE_STUDY.md](REALISTIC_SCENE_STUDY.md),
[RGB_DEPTH_ACCURACY.md](RGB_DEPTH_ACCURACY.md), and
[RGB_AI_INTEGRATION.md](RGB_AI_INTEGRATION.md).

All 336 historical frames had already been examined. They are explicitly
development/historical data, never a new test set. A balanced 112-frame subset
was used for configuration screening: all seven environments, heights 0.6/1.5 m,
wall distances 0.5/1.8/3/8 m, both viewing angles. The full 336 frames were
re-inferred through the unchanged original wrapper to reproduce the baseline.

Before selecting a configuration, four additional deterministic environments
were defined: `validation_office`, `validation_workshop`, `test_atrium`, and
`test_loading_court`. Whole environment identity separates the splits; repeated
poses, materials and illumination variants of an environment remain together.
Each split has 48 synchronized frames, two environments, six distances, two
heights and two angles. Test distances/heights/angles also differ from validation.
Materials are shared procedural assets, so these are separate simulated geometry
environments, not an independent real-world domain or a large statistical sample.

`protocol.json` records the predeclared non-regression predicates and ranking.
Candidates require unchanged coverage, non-increased actual-controller
forward/GT-not-forward disagreements, static false-clear counts and near-ROI
positive errors on **both** development and validation, plus offline predict-call
P95 <=150 ms. Ranking prioritizes validation controller disagreements, then near
positive error, AbsRel, and time. The selection was **fast336**; fast252 and
prediction-preserving fast504 were also eligible. The selector refuses to
overwrite `selection.json`. This lock includes implementation, validation-report
and protocol hashes. Test capture and inference were allowed only afterward.
Exclusive start/completion markers prevent repeating test inference. The final
test ran **once**, with original DA3, locked fast336, and Metric3D Small. No
configuration was reselected after reading test results. Later analysis and
plots read frozen predictions only. No GT values enter model inference.

## Frozen baseline and depth contract

The checkpoint is official `depth-anything/DA3METRIC-LARGE`, not an any-view
relative-depth variant. Weight SHA256:
`bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776`.
The local official source is pinned at
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`; exact installed identities and
wrapper/source hashes are in `frozen_baseline.json` and `raw_sky_audit.json`.
Metric3D uses the existing Small checkpoint, SHA256
`b34b2a2be9148054991cef7e417930e1320602ba7bc503b0ee4e7888543728f6`.

The shared adapter still accepts RGB uint8, calibrated 640×360 intrinsics, and
returns aligned 360×640 float32 **camera optical-axis Z meters**. The official
DA3 RGB/ImageNet preprocessing and upper-bound resize are retained. The focal
calculation is the original mean calibrated fx/fy multiplied by actual processed
width/original width; canonical metric conversion divides by 300. Scaling occurs
once, before the same bilinear resize to original dimensions. At fast336 the
actual patch-rounded input is 196×336; the adapter does not reuse the 504-pixel
focal length. Patch rounding changes vertical scale slightly; no GT-derived
intrinsic correction was introduced. Explicit precision/resolution changes are
research configurations, not presumed numerically equivalent.

Prior independent camera audit remains valid: maximum projection error 0.8768 px,
target-interior Z-depth RMSE 0.283 mm, registered half-pixel convention corrected,
matching RGB/depth timestamps, no demonstrated mounting/intrinsic scale error.
GT evaluation uses finite positive Z; NaN/Inf/nonpositive predictions are unknown
and coverage is reported. ROI is rows 72:306; near means valid GT <=1.8 m within
that ROI. Clipping limitations are unchanged: objects inside the 0.2 m near clip
can disappear and reveal background; the renderer's far cutoff uses ray length
even though reported depth is Z. No clipping hole is proof of free space.

| Full historical 336 | AbsRel | RMSE (m) | Signed bias (m) | Near ROI error >+0.5 m |
| --- | ---: | ---: | ---: | ---: |
| Previous saved DA3 | 0.423382485 | 1.586937 | approximately -0.6163 | 16.84597% |
| Unchanged wrapper reproduction | 0.423382533 | 1.586938 | -0.616289 | 16.84597% |

Maximum historical/reproduced difference was 0.006684 m. Raw-forward repeats
with five seeds on three development frames proved changes occurred **only in
the official sky-fill region**, never outside it; largest audit difference
0.006938 m. The official sky fill uses a sampled quantile. All modules were in
evaluation mode. Controlled per-frame seeds gave **exactly equal output arrays
for fast504 and the original wrapper on all 112 development frames** (max
difference 0 m). The baseline reproduction overlapped independent validation
capture: its timing is recorded, but is not used to claim a controlled speedup.

## Implemented optimizations and screening

`tello_nav/replay/da3_optimized.py` is opt-in and reuses the already loaded
official model and existing shared adapter. It removes temporary PNG encode,
write/read/decode, visualization denormalization and API logging; uses the
official input processor sequentially for a single image, reuses a pinned CPU
buffer, submits nonblocking GPU transfer, runs inference-only, and removes the
public API's redundant whole-device timing fences. The mandatory depth readback
still waits for its own output. No model weights, learned scale, or preprocessing
normalization were changed. CUDA-event measurements distinguish model forward
from the full provider call. CPU submission intervals are not misreported as GPU
execution times.

The existing asynchronous provider already uses **one running frame and one
replaceable latest pending frame**; it was retained, not rebuilt. Timing
bookkeeping is bounded to 128 entries. Duplicate submissions cannot refresh a
native receipt timestamp. A separate `decoded` timestamp measures transport
delivery without replacing the original `received` time. Per-configuration
metadata prevents reusing an original-model qualification for an optimized one.
The stationary CLI accepts `--da3-config`; the flight CLI/default is unchanged.

Screening results below are from 112 development frames. Native precision is the
official BF16 autocast on this GPU. Values are paired pixel weighted, not a mean
of per-scene RMSEs. Latencies are full provider predict calls with cached RGB,
excluding image acquisition, evaluation, and visualization.

| Configuration | AbsRel | RMSE m | Near error >+0.5m | Mean / P95 ms | Peak Torch allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original PNG/native504 | .54324 | 1.79477 | 34.26% | 111.66 / 120.12 | 1466.42 |
| Official array API504* | .54324 | 1.79477 | 34.26% | 100.51 / 104.51 | 1466.42 |
| fast252 | .49657 | 2.06461 | 13.19% | 40.77 / 41.37 | 1333.77 |
| fast336 | .49432 | 1.89922 | 21.15% | 56.23 / 59.24 | 1370.94 |
| fast392 | .52385 | 1.83980 | 28.62% | 68.36 / 70.88 | 1400.68 |
| fast504 (parity) | .54324 | 1.79477 | 34.26% | 96.00 / 100.83 | 1466.42 |
| fast672 | .53760 | 1.74984 | 31.28% | 164.19 / 182.81 | 1576.51 |
| fast504 FP16 | .54024 | 1.80124 | 32.16% | 95.96 / 99.63 | 1466.42 |
| fast504 FP32* | .54043 | 1.80144 | 32.23% | 183.66 / 188.83 | 1467.15 |
| fast504 sky→unknown | .54033 | 1.78405 | 34.26% | 96.61 / 101.39 | 1466.42 |

*Array API and FP32 are exploratory unseeded-sky measurements from the first
grid; tiny sky variation is documented, not a new accuracy gain. Corrected main
grid timing includes a small common per-frame seed overhead; current tool seeds
before starting the timer. Initial direct native calls failed because the
upstream forward default `export_feat_layers=None` enters an auxiliary loop;
using the official inference value `[]` fixed it. Failed grid records remain
saved. No failed frame was passed off as a successful measurement.

Sky→unknown retained only 98.59% paired coverage and did not improve near errors;
it was rejected. The raw head exposes `depth`, `sky`, and `aux`, not a calibrated
general metric-depth confidence. The sky score is semantic, not a probability
of distance correctness. FP16 near error slightly regressed on validation;
fast392 also regressed there; neither was eligible. FP32 and 672 failed timing.
VRAM above is framework allocated, not total GPU footprint; cumulative Python
peak RSS during screening was about 3405 MiB. Screened configurations without
a live run have **no measured full live age/FPS claim**.

## Once-only held-out test

| 48 frames, 2 new environments | Original DA3 504 | Locked fast336 | Metric3D Small |
| --- | ---: | ---: | ---: |
| AbsRel | .311757 | **.346485** | .415682 |
| RMSE m | 1.626832 | **2.000096** | 2.053262 |
| Signed bias m | -1.127637 | -1.419197 | -1.377790 |
| Near ROI error >+0.5m | 21.4576% | **15.3576%** | 34.1425% |
| Near ROI signed error P95 m | .769713 | .676686 | 1.523414 |
| Near ROI max positive error m | 2.920458 | 2.475008 | 2.785034 |
| Per-frame accuracy-gate passes /48 | 16 | 13 | 11 |
| Full provider mean/P95 ms | 120.57 /135.80 | 57.52 /61.26 | 315.53 /322.81 |
| Torch peak allocated MiB | 1466.42 | 1370.94 | 1986.97 |

Fast336 **worsened AbsRel by 11.1% and RMSE by 22.9%**, despite reducing the near
positive-error rate by 6.10 percentage points (28.4% relative). Both held-out
environments regressed: atrium AbsRel .35787→.38219, loading court
.26704→.31186. The hierarchical bootstrap (2000 replicates, whole environment
then pose clusters, both views together) gives paired mean-frame AbsRel delta
95% interval **[+.00286,+.06507]**. Near-positive-error delta interval is
**[-.15586,0]**. With only two environments, intervals are descriptive and do not
certify safety. Test results did not change the selected configuration.
The more negative signed bias shows that reduced overestimation accompanies
stronger overall underestimation; it is not a general metric-scale correction.

![Held-out metrics and actual controller replay](evidence/da3_optimization_2026-12-02/figures/heldout.png)

## Diagnosis and actual controller decisions

Calibration/preprocessing correction is not an evidence-supported explanation
for the remaining meter-scale errors. Prediction-preserving fast504 improves
time, not depth. The much larger response to appearance and resolution supports
learned appearance/scale priors and simulation domain shift as hypotheses, not
a proven decomposition of the network's internal errors.

On the full historical set, plain wall AbsRel .56316 versus textured wall .25439
and bias -1.80023 versus -.31939 m show a strong appearance effect. Warehouse
AbsRel .61444 and near positive errors 61.36% are much worse than courtyard
.23380 /0.17%. Detailed corridor versus its dim illumination variant has similar
average AbsRel (.42456/.42295), but near positive errors increase 28.85%→33.23%.
Thus illumination does not simply improve/worsen every metric together. These
are controlled scene contrasts where geometry is shared, not material-level
semantic ground truth. Occlusion, ground visibility, texture and view interact.

Held-out CSVs stratify scene, nominal wall distance, height and yaw. Lower
resolution regresses average error at both heights and both yaw signs, while
reducing near positive errors. Nominal wall distance is not every pixel's depth:
floor, foreground objects and background remain in the image. GT-gradient bands
(neighbor jump >max[0.1m,10% nearer depth], dilated one pixel, evaluation only)
also show no hidden edge improvement: edge AbsRel .33280→.35981 and edge RMSE
2.19143→2.51288 m; interior AbsRel .31135→.34623. No segmentation-based material
or surface-normal attribution was invented.

`da3_navigation.py` executes the actual unchanged `ReplayRunner`,
`ReactiveController`, and MockDroneAdapter on saved real neural maps. Original
capture timestamps and scan order are retained. Primary replay has no timing
perturbation; a second virtual replay adds measured inference and explicitly
assumed communication delay. A 1-SIM-second stale fault yielded zero forward
commands. This scan order is not a physical flight trajectory and has no actual
aircraft telemetry.

| Actual held-out controller replay | Original | fast336 | Metric3D |
| --- | ---: | ---: | ---: |
| NN FORWARD while GT controller not FORWARD | 10 | 10 | 8 |
| NN FORWARD with **known GT center obstacle** <=1.8m | 0 | 0 | 0 |
| NN FORWARD with GT unknown coverage | 10 | 10 | 8 |
| NN not FORWARD while GT FORWARD (false stop) | 0 | 2 | 4 |
| State transitions | 20 | 20 | 22 |

Unknown GT is an uncertainty disagreement, **not ten confirmed obstacle misses**.
Zero confirmed misses in these 48 frames is also not proof that the model is
safe. The actual controller uses center obstacle statistics and history; the
separate static all-sector 2.15 m diagnostic is not equivalent to that logic.
Its zero held-out false-clears cannot replace actual replay.
For comparison, development forward/GT-not-forward disagreements fell 10→7 and
validation 12→10, which drove selection. Validation false stops rose 2→4. The
held-out data did not reproduce a forward-disagreement improvement.

All **11** historical static false-clear cases and **15 actual stateful
forward/GT-not-forward cases** have individual RGB/GT/prediction/signed-error
figures plus full actual command and sector statistics in
`historical_false_safe_cases.json` and `historical_actual_false_safe_cases.json`.
The 15 actual cases include **nine known center-obstacle misses** and six
state/history disagreements; none is a GT-unknown disagreement. Six of those
nine obstacle misses occur in the static list, which also includes three cases
already stopped by controller history and two courtyard history disagreements.
The union contains 18 individual figures. For example,
`warehouse_h1.5_d0.5_v0`: actual FORWARD versus GT BRAKE, predicted center minimum
2.28 m versus GT 0.51 m. Repetitive object/material scale priors are a plausible
cause; they are not a verified internal mechanism. Case JSON distinguishes
these hypotheses from measured facts.

![Historical confirmed obstacle miss](evidence/da3_optimization_2026-12-02/figures/historical_cases/warehouse_h1.5_d0.5_v0.png)

An additional 42 rendered camera frames form two **stepwise** approach sequences
on development scenes (4→1 m, .15 m increments, original timestamps). Both
models had zero forward/GT-stop disagreements but 28 false stops and 34 state
transitions in that scan replay. This is not flight, motion blur, or a
controller-driven continuous trajectory. Replaying the chosen maps twice
produced identical complete decisions/sectors/mock results, excluding CPU
profiling duration.

## Temporal filtering and uncertainty

A research-only recent minimum uses at most two maps /0.5 SIM seconds, never
makes the current valid depth farther, and never fills a current unknown pixel
with history. It preserves the oldest contributing capture timestamp, expires
old data and rejects reordered timestamps. It is **not wired into navigation**.
In both stepwise sequences 20/21 counterfactual oldest-contributor wall ages
exceeded 150 ms (max 1.581/1.579 s). It can also retain obsolete obstacles and
increase false stops. It was rejected rather than relabeled fresh. Repeated
oldest timestamps remain subject to the controller's existing handling.

## Real stationary pipeline timing

Hardware: RTX 3050 Laptop, 6086262784 bytes (5.67 GiB) physical VRAM, approximately
15 GiB host RAM; Torch 2.14.1+cu130, CUDA runtime 13.0, driver 580.173.02,
Python 3.12, eight Torch CPU threads. Installed cached weights were used offline;
no new packages or checkpoints were downloaded. Optional xformers/MSLK and
gsplat warnings did not prevent this ordinary depth path. No dependency was
installed in response to those warnings.

Actual Gazebo Harmonic RGB/depth transport and real CUDA inference were measured
at 30 SIM camera FPS and target **0.25×** real time, on a stationary validation
scene. Three alternating 12-second runs per configuration, background resource
sampling, two initial samples excluded from warm percentiles; cold rows remain
saved. Controllers computed requests but **there was no command adapter, PX4
arming, or aircraft flight**. No GUI/screen-recording load was present.

Main comparison pooled warm percentiles, **P50 /P95 /P99 ms**:

| Stage | Original DA3 | fast336 |
| --- | ---: | ---: |
| CUDA event model-forward interval | 91.09 /94.87 /96.21 | 51.96 /53.69 /55.12 |
| Full provider predict | 122.54 /140.04 /153.86 | 60.39 /65.34 /85.44 |
| Native receipt→Python decode | 2.85 /5.41 /6.81 | 2.78 /4.75 /5.80 |
| Native receipt→submit | 4.21 /7.44 /8.92 | 4.30 /6.54 /7.56 |
| Submit→inference start (queue) | .142 /39.33 /63.28 | .076 /.120 /.287 |
| Native receipt→depth completion | 132.75 /174.63 /190.47 | 64.85 /70.65 /91.03 |
| Native receipt→controller decision | 138.66 /178.58 /194.31 | 68.46 /75.47 /95.90 |
| Controller CPU compute | 2.73 /5.42 /6.88 | 2.35 /3.71 /5.02 |

Fast336 passed P95 receipt-completion <=150 ms and >=5 effective FPS in all
three runs, at 7.58 FPS. Original runs achieved 6.64/7.47/7.45 FPS but failed
freshness all three. Torch peak allocated fell 1466.42→1370.94 MiB. This is a
**59.5% reduction in pooled P95 receipt age**, not qualification of accuracy.

A separate, predeclared **lossless native-resolution timing control** tested
fast504 on the validation scene after the locked test, without reselection or
new test inference. Controlled development parity was established before test.
It passed freshness all three runs (7.39/7.58/7.48 FPS):

| Stage P50 /P95 /P99 ms | Paired original runs | fast504 control |
| --- | ---: | ---: |
| Full provider predict | 123.91 /150.01 /160.38 | 98.49 /107.52 /111.91 |
| Native receipt→completion | 142.79 /201.05 /227.59 | 102.39 /113.76 /119.44 |
| Native receipt→decision | 147.80 /204.78 /231.25 | 105.98 /122.28 /127.40 |
| Queue wait | 6.22 /64.93 /98.48 | .072 /.151 /.431 |

Fast504 retains the same allocated VRAM and approximately the same model-forward
time; its gain isolates preprocessing/API/synchronization overhead. Differences
between the two campaigns' baseline times show host scheduling variability;
compare paired campaigns rather than mixing their minima.

Original native receipt, Python delivery, submission, inference start/end,
capture SIM stamp and decision wall times are all retained. **Exposure/capture
to native receipt wall time is not directly observable** from a Gazebo SIM
header. The report records this as unavailable, separately reports observed SIM
capture age and native→Python transport delivery, and does not fabricate a wall
capture timestamp. Cold start, GUI/recording contention, true real-time load,
hardware camera acquisition and actual MAVLink decision delivery are not
certified by these warm headless measurements.

## Safety margins and qualification

The existing accuracy gate requires every sample to meet AbsRel <=.25, median
scale ratio within [.75,1.25], paired coverage >=.9, and known sectors; plus
P95 receipt age <=.15 s WALL and >=5 FPS. Only 16/48 original, 13/48 fast336 and
11/48 Metric3D frames meet the accuracy portion. These research reports are
explicitly **not navigation qualification reports**. No timeout or accuracy
threshold was increased. Optimized configuration metadata differs from baseline
identity, so it cannot borrow an old model's qualification.

The original controller parameters remain 1.8 m minimum, .35 m hysteresis,
.5 SIM-second frame age, .15 SIM-second reaction parameter and .5 m/s² nominal
braking deceleration. Distinguish those SIM parameters from the additional
150 ms WALL admission ceiling. A conditional engineering bound is
`distance ≈ v*(age_wall*RTF + communication_wall*RTF + reaction_SIM) + v²/(2*a)`;
it assumes constant speed/deceleration and omits unmeasured actuator effects.
At .45 m/SIM-second and RTF .25, the measured main P95 age reduction saves only
about **1.17 cm** of travel (4.68 cm at hypothetical RTF1); remaining depth errors
are measured in meters. The selected model's observed positive near error
2.475 m already exceeds the 1.8 m threshold even before motion terms. No positive
safe operating speed can be justified from these data alone. Lower speed or
faster compute does not repair that obstacle-distance failure.

Historical actual GT-driven PX4 wall stopping travel .275226 m, navigation
clearance 1.393719 m and measured navigation peak speed .471610 m/s remain
preserved evidence at RTF~.25. They are **not a new neural braking experiment**.
The three historical flight artifacts were hash checked; no flight was rerun
under this task's no-arm instruction. A conservative neural closed-loop test
remains blocked and would also require separate explicit authorization.

## Smaller models and tuning feasibility

The [official API model table](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/API.md)
and [README](https://github.com/ByteDance-Seed/Depth-Anything-3) list
DA3METRIC-LARGE (~0.35B) as metric and DA3-SMALL/BASE as any-view models; there is
no documented lighter standalone metric variant in that table. The larger
DA3NESTED-GIANT-LARGE is not a lightweight substitute. No relative-depth
checkpoint was substituted or downloaded.

The [official metric checkpoint card](https://huggingface.co/depth-anything/DA3METRIC-LARGE/blob/main/README.md)
identifies Apache-2.0 licensing. Local inspection found no first-party metric
training/LoRA/PEFT recipe in the pinned inference checkout; its Gaussian-splat
adapter is not a fine-tuning adapter. The official
[training-code request #251](https://github.com/ByteDance-Seed/Depth-Anything-3/issues/251)
contains discussion, not a verified first-party training pipeline. The
[technical report](https://depth-anything-3.github.io/assets/da3_tech_report_2025.pdf)
does not establish an executable 6-GB metric adaptation recipe.

Measured parameter count is 334,171,394. Arithmetic lower bounds: FP32 weights
1.245 GiB; FP32 weights+gradients+two Adam moments **4.980 GiB**, excluding
activations, context, workspaces and optimizer temporaries. This leaves less than
.69 GiB of the physical 5.67 GiB before those costs and renderer contention.
These are estimates, not a training benchmark. Full tuning is not established
as practical on this machine; PEFT may reduce optimizer memory but support,
metric-head compatibility and activation memory remain unverified. No training
was improvised. A sensible future path is a separately versioned, larger and
independent metric RGB-D training corpus plus an explicitly supported recipe on
larger-memory compute, new validation environments and a **new** untouched test
set. The current final test is now consumed.

## Regression results and reproduction

Latest complete suite: **170 tests in 4.479 s; 167 passed, 3 opt-in live tests
skipped**. Added tests cover RGB/metric scaling and shape, rejecting relative
checkpoint/config misuse, unique configuration identity, split/lock guards,
old native timestamps, bounded timing records and conservative temporal
filtering/unknowns/expiry. CPU fake tensors in contract unit tests are not
presented as real model inference; the CUDA saved corpus runs and live timing
campaigns are the separate real evidence. The cached 42-frame replay was run
twice and matched exactly. GT/controller/Tello regression tests pass; current
live PX4 communication/flight regression was not rerun. Actual Gazebo rendering,
transport and CUDA inference were exercised without PX4.

All 1685 historical 336-study files, 480 earlier 96-study files and nine final GT
flight JSON/PNG/ULG artifacts were hash verified unchanged. New raw prediction,
corpus, selection and source hashes are archived. Existing teammates' wrappers,
controller, Tello adapter and verified safety logic were not rewritten.

Commands below run from the repository root, using the **existing** environment
and cached models. No install/download step is needed. Output directories for
new inference/timing runs must be unused; these examples do not overwrite the
completed study. Ordinary analysis/plot commands only read frozen predictions.

```bash
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
export MPLCONFIGDIR=/tmp/ai-project-matplotlib
PY=outputs/simulation/model-env/bin/python

# Recompute statistics, real controller replay and figures from saved maps.
"$PY" -B -m tello_nav.simulation.da3_analysis
"$PY" -B -m tello_nav.simulation.da3_figures
cat outputs/simulation/da3_improvement/analysis/test_summary.csv
cat outputs/simulation/da3_improvement/analysis/test_conditions.csv

# New offline DEVELOPMENT run only, on the already captured corpus.
"$PY" -B -m tello_nav.simulation.da3_study evaluate \
  --corpus outputs/simulation/realism_study/corpus_v2 \
  --output outputs/simulation/da3_improvement/reproduce_development \
  --subset development --configs baseline fast504 fast336

# Actual stationary Gazebo/CUDA timing; no PX4 or command adapter is created.
"$PY" -B -m tello_nav.simulation.da3_live \
  --px4-root outputs/simulation/vendor/PX4-v1.16 \
  --output outputs/simulation/da3_improvement/reproduce_live \
  --seconds 12 --repeats 3
"$PY" -B -m tello_nav.simulation.da3_live \
  --px4-root outputs/simulation/vendor/PX4-v1.16 \
  --output outputs/simulation/da3_improvement/reproduce_parity504 \
  --seconds 12 --repeats 3 --control-config fast504

# Automated regressions; opt-in live tests remain opt-in.
"$PY" -B -m unittest discover -s tests -v
```

For an **already prepared stationary** demo (do not start flight), the supported
stationary preview command is:

```bash
"$PY" -B -m tello_nav.simulation.perception --demo --sources da3 \
  --device cuda --allow-model-download --da3-config fast504 \
  --samples 10 --warmup 2 --preview --preview-seconds 30 \
  --output outputs/simulation/da3_improvement/manual_stationary_preview
```

`--allow-model-download` authorizes the existing wrapper constructor; the
offline Hugging Face environment above requires the already present cache.
The preview was not retested under GUI/recording load during this task and is
not flight admission. Do not invoke `demo_start.sh` for neural flight based on
these research reports. Test capture/evaluation commands deliberately remain
sealed by their existing markers; reproduce final metrics from saved test maps,
not by deleting the guards and repeating inference.

The next useful work is to keep fast504 as a prediction-preserving stationary
engineering option, collect independent diverse near-obstacle data, investigate
the confirmed historical misses, and measure acquisition/GUI/recording load
before any future qualification. Fast336 remains the locked research result,
including its reported held-out regressions; it is not a new flight default.

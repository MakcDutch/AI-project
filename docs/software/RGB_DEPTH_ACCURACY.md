# RGB depth accuracy investigation — 2026-12-02

Follow-up: [REALISTIC_SCENE_STUDY.md](REALISTIC_SCENE_STUDY.md) adds a separate
336-frame realistic-scene corpus and an independent known-3D-target audit.
The 96-frame measurements and artifacts below remain the frozen baseline.

## Decision

**Neither DA3 Metric Large nor Metric3D Small is currently suitable for a
conservative neural-driven flight test. No arming or flight was performed in
this investigation.** Qualification checks were not relaxed. The new reports
are explicitly diagnostic reports, not navigation qualification reports.

The saved **96 synchronized rendered RGB/depth pairs and all 96 DA3 predictions
were reused** after resuming. Metric3D had also finished its 96 predictions;
those files were validated and reused rather than regenerated. There are 192
complete real pretrained predictions, with finite positive 360×640 outputs.
No new weights, training, relative-depth substitution, fitted scale, or fitted
shift were used.

Small evidence and tables are in
[evidence/depth_accuracy_2026-12-02](evidence/depth_accuracy_2026-12-02/summary.json).
Large arrays, inference logs and full per-frame JSON remain ignored under
`outputs/simulation/depth_accuracy/`.

Saved plots and tables:
[DA3 scatter/distributions](evidence/depth_accuracy_2026-12-02/da3_diagnostics.png),
[Metric3D scatter/distributions](evidence/depth_accuracy_2026-12-02/metric3d_diagnostics.png),
[model comparison](evidence/depth_accuracy_2026-12-02/comparison.png),
[actual image examples](evidence/depth_accuracy_2026-12-02/examples.png),
[subset table](evidence/depth_accuracy_2026-12-02/comparison.csv),
[distance-bin table](evidence/depth_accuracy_2026-12-02/distance_bins.csv), and
[individual frames](evidence/depth_accuracy_2026-12-02/frames.csv).

## Confirmed causes and remaining uncertainty

1. **The original five-frame stationary sample was not representative.** Its
   almost uniform wall/floor view concealed near-obstacle overestimation. The
   models underestimate distant surfaces but frequently overestimate nearby
   surfaces. A global bias correction would worsen some dangerous errors.
2. **Some scenes are metrically unobservable from one RGB image.** Twelve
   PNGs are byte-identical at nominal wall distances 0.5, 0.8, 1.2, 1.8 and
   2.5 m, with identical K. Their median GT depths span approximately
   0.502–2.508 m. A uniformly colored wall fills the image, without visible
   ground or size cues. No deterministic single-frame RGB method can uniquely
   recover these different distances from those identical inputs. Image hashes
   and frame IDs are recorded in `comparison/summary.json`.
3. **A genuine half-pixel registration error was fixed** in
   `tello_nav/simulation/rgb_camera.py`. Ogre samples at pixel centers
   `(u+0.5,v+0.5)`, while Gazebo CameraInfo reports image-edge principal points
   `(width/2,height/2)`. Ray registration now converts to edge coordinates and
   back to OpenCV integer pixel-center indices. No prediction is rescaled.
4. **The remaining large errors occur in the actual network predictions.**
   Independent reconstruction of official preprocessing and canonical-to-meter
   conversion matches both actual wrapper outputs exactly on a normal frame
   and a severe outlier frame. This rules out those audited transforms as the
   cause of the meter-scale errors in these cases.
5. **Simulation appearance/domain sensitivity is supported, not uniquely
   proven as the explanation for every failure.** Controlled texture additions
   and foreground boxes substantially change errors with unchanged intrinsics.
   Metric3D reproduces extreme predictions along high-contrast tile edges.
   Learned scale priors, ambiguity and synthetic appearance are consistent
   explanations; there is no controlled photorealistic/real-camera experiment
   here proving how much each contributes. These results do not establish
   general real-world model accuracy.

The registration correction fixes a real geometric error, but barely changes
model accuracy on the identical saved predictions:

| Model | Legacy registration AbsRel | Corrected registration AbsRel | Legacy/corrected RMSE (m) |
|---|---:|---:|---:|
| DA3 | 0.593122 | 0.593054 | 2.126151 / 2.126393 |
| Metric3D | 0.521633 | 0.521543 | 2.160004 / 2.160228 |

The largest native-depth-versus-analytic-plane RMSE across the 32 flat-scene
poses decreased from **0.028953 m to 0.0000595 m** when the pixel-center
convention was corrected. This analytic check validates the geometry; it is
not a reduction of neural prediction error to that level. Nearest-neighbor
registration still has discretization error at surface boundaries.

## Camera, synchronization and model contract audit

The corpus was rendered by a separate owned Gazebo server in a unique
`GZ_PARTITION`, with a **static camera-only probe**, not a flying X500. It used
the existing OakD RGB/depth sensor definitions, a generated ignored overlay and
the unchanged baseline wall world. No PX4, MAVSDK or vehicle-command API is
used by the capture command. The isolated server was cleaned up afterward.

- RGB: 640×360, HFOV 1.204 rad, `fx=fy=465.741156` px, `cx=320,cy=180`.
- Depth: 640×480, HFOV 1.274 rad, `fx=fy≈432.496` px, `cx=320,cy=240`.
- Both sensors retain coincident poses `(0.01233,-0.03,0.01878,0,0,0)` in
  camera_link. Desired world optical origin and yaw are recorded per frame.
- The probe moves between stationary poses using Gazebo `set_pose`; it has no
  propulsion, flight controller or physical vehicle connection. Capture waits
  at least 0.12 simulation seconds after each pose acknowledgement.
- The two sensors use 25 Hz simulation-time capture for exact scheduling at the
  world's 4 ms step. This differs from the 30 Hz live demo and is **not** a
  navigation performance qualification. The world retains its 0.25 target RTF;
  no real-time flight claim follows from stationary rendering.
- **All 96 RGB/GT timestamp differences are exactly zero.** Predictions retain
  their original frame identities. Their later offline inference time is not
  presented as fresh live capture time.
- Differing RGB/depth FOVs are handled by calibrated ray projection, never
  naive resizing. Invalid and out-of-FOV pixels remain unknown.
- Independently calculated flat-wall/floor intersections agree with native
  depth after the pixel-center correction. A ray-range hypothesis had RMSE
  approximately 0.077–1.036 m across the same checks, instead of the corrected
  optical-Z agreement. The installed Ogre2 shaders reconstruct the camera
  point and export its forward component. **Depth is optical-axis Z in meters,
  not Euclidean ray range.**
- Canonical K comes from the inspected pinhole SDF. Previous live CameraInfo
  cross-checks are recorded in the original integration report. New corpus
  runtime CameraInfo-received flags were not persisted during that capture;
  analytic geometry provides an additional independent verification here.
- This is simulated pinhole calibration, not DJI Tello or iPhone calibration.

### DA3 Metric Large

The unchanged wrapper loads **`depth-anything/DA3METRIC-LARGE`**, not DA3 Mono
or a relative any-view checkpoint. The cache identity and full checkpoint hash
match the original integration evidence. The upstream API initializes the
underlying network in evaluation mode and uses inference/no-grad execution.

The RGB→PNG→PIL round trip was observed during real inference and preserved RGB
bytes exactly. The upstream processor normalizes RGB with ImageNet mean/std and
resizes to **504×280**. For 640×360 input the wrapper uses processed horizontal
focal **366.771161 px** and converts canonical metric depth with
`depth_m = raw * focal_processed / 300`, then restores source dimensions.
The independently recomputed result differed by **0.0 m**.

The official [DA3 README](https://github.com/ByteDance-Seed/Depth-Anything-3#-faq)
documents the focal/300 conversion for this checkpoint; the nested checkpoint's
already-meter output must not receive the same conversion. In the pinned API,
`Prediction.is_metric` is an empty Addict `Dict` for this monocular checkpoint
because its output key is absent. It is not a reliable units discriminator.
Checkpoint identity and the explicit conversion, not this flag, define the
wrapper contract.

Patch rounding makes processed vertical focal 362.243122 px. Averaging the
processed fx/fy instead of the wrapper's horizontal-focal convention would
multiply depths by **0.993827** (−0.6173%). This small convention difference
cannot explain the large errors; no speculative wrapper change was made.
Using unresized original focal would inflate every prediction by 1.26984 and
would worsen some near-obstacle overestimation. No such correction was applied.

### Metric3D Small

The unchanged wrapper loads **`metric3d_vit_small`** and the genuine
`metric_depth_vit_small_800k.pth`. Its input matches the official
[Metric3D hub example](https://github.com/YvanYin/Metric3D/blob/main/hubconf.py):
RGB mean `[123.675,116.28,103.53]`, std `[58.395,57.12,57.375]`, aspect-preserving
resize with scale 1.6625 to 1064×598, then 9 pixels of padding above/below to
1064×616. The observed input tensor differed by **exactly zero** from an
independent implementation of that official preprocessing.

The observed raw output is 1×1×616×1064. After unpadding and interpolation,
the resized focal **774.294673 px** supplies the canonical-to-real conversion
`depth_m = canonical_depth * resized_focal / 1000`. The independent conversion
differed by **0.0 m**. The scalar-focal wrapper is valid for these square-pixel
simulated intrinsics; it does not expose arbitrary off-center/full-K camera
conditioning. Different real camera geometries require separate validation.
Existing ≥300 m saturation-to-unknown behavior remains unchanged.

The severe `textured_h1.5_d1.2_v1` frame was independently rerun. Its maximum
Metric3D prediction reproduced **92.282043 m**, against about 1.27 m GT at that
edge. Preprocessing and conversion still matched exactly. The maximum is
outside the controller ROI, but a **41.1275 m positive error also occurs inside
the near-obstacle ROI** in the corpus. Finite hallucinated depths are not
automatically safe because they pass numeric validity checks.

## Corpus and statistics

There are 3×8×2×2 = **96 distinct stationary poses**:

- Original flat wall/gray ground; checker wall/ground; checker scene with three
  foreground boxes. The latter scenes are cumulative visual additions.
- Nominal world-X distance to the original wall: 0.5, 0.8, 1.2, 1.8, 2.5, 4,
  6 and 8 m. Boxes/floor can be nearer than this wall distance.
- Optical heights: 0.248 m and 1.5 m.
- View A: yaw −0.08 rad/lateral y=−0.4 m; View B: +0.08 rad/y=+0.4 m.
  These are joint viewpoint changes, not an isolated yaw experiment.

All-pixel aggregate metrics use **22,118,400 valid pixels per model**, with 100%
paired coverage. Counts describe pixels in this designed corpus, not independent
real-world samples or collision probabilities. Signed error is prediction−GT;
positive means potentially dangerous overestimation. Metrics use all valid
pixels at full resolution. Scatter/histogram visualization alone uses fixed
8-pixel spatial subsampling; plot limits and off-scale values are labeled.

| Model | RMSE (m) | AbsRel | Signed bias (m) | P95 absolute error (m) | Offline mean / P95 inference |
|---|---:|---:|---:|---:|---:|
| DA3 | 2.126393 | 0.593054 | −0.817710 | 4.761126 | 107.34 / 112.11 ms |
| Metric3D | 2.160228 | 0.521543 | −0.958853 | 5.160978 | 311.08 / 320.27 ms |

Previous single-scene five-frame AbsRel was 0.548344 / 0.545203. These are
different populations, so the broader scores are not a before/after model
improvement claim. The offline benchmark excludes one warmup, runs cached
models sequentially with 8 CPU threads and no simultaneous Gazebo rendering,
and includes the wrapper predict call. It excludes capture age, camera/GPU
contention, frame dropping and screen recording. The earlier **live** means
192/335 ms remain the relevant historical live measurements; the faster DA3
offline result does not establish qualification timing.

| Subset | DA3 AbsRel | Metric3D AbsRel |
|---|---:|---:|
| Flat | 0.5412 | 0.5305 |
| Textured | 0.6090 | 0.4878 |
| Textured + clutter | 0.6289 | 0.5463 |
| Height 0.248 m | 0.6679 | 0.5217 |
| Height 1.5 m | 0.5182 | 0.5214 |
| View A | 0.5946 | 0.5822 |
| View B | 0.5916 | 0.4609 |

Actual GT-Z bins, including floor and foreground objects (not just the wall):

| GT bin (m) | DA3 AbsRel / bias (m) | Metric3D AbsRel / bias (m) |
|---|---:|---:|
| 0–0.5 | 1.0587 / +0.5065 | 0.7778 / +0.3740 |
| 0.5–1 | 0.6661 / +0.4580 | 0.6287 / +0.4327 |
| 1–1.5 | 0.4303 / +0.3478 | 0.3232 / +0.1513 |
| 1.5–2 | 0.5062 / −0.0994 | 0.3069 / −0.3789 |
| 2–3 | 0.5383 / −0.6601 | 0.4470 / −0.7855 |
| 3–5 | 0.5139 / −2.0176 | 0.5188 / −2.0744 |
| 5–8 | 0.5709 / −3.7292 | 0.6044 / −3.9489 |
| 8–12 | 0.6014 / −4.9571 | 0.6429 / −5.3002 |

Exact per-bin counts, RMSE, P95 positive error and overestimation frequencies
are in `distance_bins.csv`; nominal wall-distance, scene×height, view and
individual-frame results are in `comparison.csv`, `frames.csv` and JSON.

## Near-obstacle safety findings

For actual GT ≤1.8 m (11,944,394 pixels per model):

| Model | Signed bias (m) | P95 / P99 signed error (m) | Overestimate >0.5 m | Maximum positive error (m) |
|---|---:|---:|---:|---:|
| DA3 | +0.3775 | +1.4823 / +1.6693 | 31.94% | +2.2735 |
| Metric3D | +0.2712 | +1.2157 / +2.4421 | 21.40% | +91.0103 |

Restricting further to the actual controller ROI (`y=0.2..0.85`, all x) leaves
7,538,009 near pixels per model. Overestimation >0.5 m remains **32.58% / 23.23%**;
P95 signed error is **+1.5078 / +1.2847 m**, and maximum positive error is
**+2.1052 / +41.1275 m** for DA3/Metric3D. These are not merely off-ROI outliers.

The unchanged sector analyzer (including its minimum-depth rule) was also
applied statically to each complete prediction and its GT counterpart:

| Diagnostic | DA3 | Metric3D |
|---|---:|---:|
| All predicted sectors clear, GT has blocked sector, threshold 1.8 m | 7/96 | 4/96 |
| Same diagnostic at 2.15 m (1.8+0.35 hysteresis) | 4/96 | 0/96 |
| At least one falsely clear sector at 2.15 m | 5/96 | 3/96 |

All whole-frame false-free cases occur at the low camera height. At 1.5 m,
both models have zero whole-frame false-free classifications on this corpus;
this does not compensate for large scale errors or establish safe flight.
These are **static sector diagnostics**, not stateful controller decisions,
actual velocity commands, observed collisions, or collision probabilities.
Hysteresis and an any-close-pixel rule help, but cannot qualify neural depth
from these samples. Unknown sectors are not treated as clear.

## Changes, verification and preservation

- Fixed only the existing Gazebo RGB/depth ray-registration pixel-center math.
- Added `accuracy.py`, `accuracy_capture.py`, `accuracy_evaluate.py`,
  `accuracy_contracts.py`, `accuracy_report.py` and six focused regression tests.
- Model wrappers, shared model adapter, core controller, PX4 safety logic,
  Replay and Tello implementations are unchanged by this investigation.
- All 96 inputs and 192 outputs were checked for matching IDs/order, expected
  dimensions, numeric validity, exact capture synchronization and file hashes.
- Two actual real-inference contract audits passed (ordinary and extreme
  frame), observing both models without replacing their neural backends.
- Regression suite: **153 tests in 6.018 s: 150 passed, 3 live tests skipped**,
  recorded in `outputs/simulation/depth_accuracy/regression-tests-final.log`.
  The skips are the opt-in live SITL/RGB/neural-provider tests; they were not
  replaced with mocks or claimed as rerun. The separate actual 96-frame
  Gazebo capture, 192 pretrained predictions and contract audits above are
  direct execution evidence, not unit-test substitutes.
- The previous GT clear/wall/stale JSON, PNG and PX4 ULog files were checked
  against the previously recorded SHA256 hashes: **all nine unchanged**.
  Those historical flights are not claimed as rerun here.
- The stationary render server was separate and cleaned up. Existing demo
  process management/configuration was not changed by this investigation.
- No flight or arming occurred, and no physical adapter was used. No commit or
  push was made. Previously uncommitted work was preserved.

## Reproduce using saved evidence

Run from the repository. Analysis commands use saved arrays, require no GPU,
and do not start Gazebo or PX4:

```bash
.venv-simulation/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 \
  --output outputs/simulation/depth_accuracy/da3_v1 --analyze-only
.venv-simulation/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 \
  --output outputs/simulation/depth_accuracy/metric3d_v1 --analyze-only
.venv-simulation/bin/python -B -m tello_nav.simulation.accuracy_report \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 \
  --da3 outputs/simulation/depth_accuracy/da3_v1 \
  --metric3d outputs/simulation/depth_accuracy/metric3d_v1 \
  --output outputs/simulation/depth_accuracy/comparison
xdg-open outputs/simulation/depth_accuracy/comparison/comparison.png
xdg-open outputs/simulation/depth_accuracy/comparison/examples.png
xdg-open outputs/simulation/depth_accuracy/da3_v1/diagnostics.png
xdg-open outputs/simulation/depth_accuracy/metric3d_v1/diagnostics.png
.venv-simulation/bin/python -B -m unittest discover -s tests -v
```

Actual inference can be repeated on the **same corpus** with a new output
directory; the CLI refuses to overwrite an existing prediction run:

```bash
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 --source da3 \
  --allow-model-download --output outputs/simulation/depth_accuracy/da3_repeat
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 --source metric3d \
  --allow-model-download --output outputs/simulation/depth_accuracy/metric3d_repeat
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.accuracy_contracts \
  --corpus outputs/simulation/depth_accuracy/corpus_v1 \
  --output outputs/simulation/depth_accuracy/contracts_repeat.json
# Add --frame textured_h1.5_d1.2_v1 to reproduce the extreme edge case.
```

The existing wrapper requires explicit constructor permission even for cached
models. `HF_HUB_OFFLINE=1` uses the existing DA3 cache; Metric3D also reuses its
existing Torch Hub source/checkpoint cache. No downloads were needed for this
investigation. Do not remove caches and assume this command remains offline.
Rebuilding the corpus is unnecessary; the capture CLI is available for future
explicitly labeled scene expansion and requires a new output directory.

## Next steps before any separately authorized neural flight

Keep both sources blocked. First assess more realistic, held-out rendered
scenes and recorded real-camera frames with correctly matched calibration,
especially at approximately 1.5 m height, near thin/contrasting obstacles and
across material/lighting changes. Preserve the flat ambiguous wall as a failure
case rather than removing it to improve the score. Evaluate any compatible
model or preprocessing change against the entire frozen corpus and additional
held-out scenes, with near-ROI overestimation tails and static false-clear
counts alongside average accuracy. Do not fit correction factors from GT.

Only after accuracy is adequate should a new **stationary live X500** run
remeasure capture-to-consumption age, drop rates and GPU contention at the
actual 30 Hz/0.25× demo profile, including any GUI/recording load. Existing
qualification must pass on matching model/calibration/runtime identities.
This investigation supplies no authorization or evidence of successful neural
closed-loop flight; any such test requires separate explicit authorization.

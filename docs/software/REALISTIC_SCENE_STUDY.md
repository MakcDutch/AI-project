# Realistic stationary scene and calibration study

This study adds rendered procedural scenes and an independent 3D-target camera
audit. It does not authorize flight. The original 96-frame corpus, its model
predictions, reported metrics and historical GT flight artifacts are preserved.
All new capture uses isolated Gazebo partitions and owned server processes.
No PX4 process, motor controller, MAVSDK arming or physical Tello connection is
started by these tools. Qualification and controller thresholds are unchanged.

## Scene construction and frozen design

New SDFs are in `simulation/worlds/realistic/`; original worlds are unchanged.
Lightweight original assets are in `simulation/assets/ai_scene_materials/`.
The seed is **20261202**. Procedural albedo textures and primitive UV meshes are
CC0, have no external downloads, and are generated reproducibly by
`tello_nav.simulation.realistic_worlds`. These assets are rendered by Ogre2;
they are not generated RGB substitutes. The installed renderer reports NVIDIA
OpenGL on the RTX 3050 Laptop GPU.

| World | Content / experimental factor |
|---|---|
| `wall_plain` | Uniform wall and ground; controlled minimal reference |
| `wall_textured` | Same geometry, changed wall material only |
| `corridor_empty` | 4.4 m-wide, 3.2 m-high corridor, walls, tiled floor, ceiling |
| `corridor_detailed` | Adds closed door panels/frames, posters, emissive fixtures and point lights |
| `corridor_dim` | Identical detailed geometry/materials; lower ambient/directional illumination only |
| `warehouse` | Held-out: shelves, steel posts, cartons, pallets, concrete floor |
| `courtyard` | Held-out: brick building/windows, path, grass, trees and benches |

Solid objects have collision geometry matching the visual primitive bounds.
Shelves are approximately 3.5×1.3 m, 3.8 m high; cartons 0.8×0.8×0.64 m;
doors approximately 1×2.1 m; benches 1.8 m long. The worlds are stationary
perception fixtures, not newly validated flight courses.

A pilot visual pass found that default primitive UVs stretched a single texture
across whole walls. This was a **scene-asset scale error**, not camera
calibration. It was fixed before any new model accuracy was measured: mesh UVs
now use one repeat per meter, bricks approximately 25×8.3 cm and floor tiles
25 cm. Posters retain a single complete image. Pilot captures/resources are
retained separately as `corpus_v1`, `context_v1`, `pilot_resources`; final
quantitative results use **`corpus_v2` only**.

The final design was frozen before model evaluation in
`outputs/simulation/realism_study/frozen_design.json`, including world/asset
SHA256 hashes. The two held-out categories were not used for model selection
or numeric tuning. They underwent load/visual QA and share the common asset
correction; they are not claimed to be unseen photorealistic benchmarks.

The final corpus is a full factorial design: **7 scenes × 8 distances ×
3 heights × 2 yaw angles = 336 frames**. Nominal wall distances are
0.5, 0.8, 1.2, 1.8, 2.5, 3, 6 and 8 m; optical heights 0.6, 1 and 1.5 m;
yaws −0.1/+0.1 rad with lateral position fixed at y=0. Camera intrinsics and
poses match across scene pairs. Actual visible depth may be less than nominal
wall distance because of door panels, pallets, windows, floor or other objects.
Per-pixel GT-depth bins are distinguished from nominal wall-distance groups.

The material and lighting pairs preserve exact depth geometry in the measured
frames (maximum GT difference **0.0 m** for both). The wall material factor
includes the textured PBR appearance, not an isolated shader-independent
texture variable. The
empty/detailed comparison intentionally changes architectural detail geometry
and lighting together, so it is not a texture-only causal experiment. The
complex held-out categories change multiple factors and are reported separately.

These scenes improve perspective cues and diversity but remain procedural,
approximate scenes, not photorealism. Vegetation uses low-polygon primitives,
surfaces repeat textures, windows have simplified materials, and the corridor
has a visible narrow floor/sidewall seam. Screen-recording and GUI load are not
part of the headless benchmark.

## Independent camera audit

`tello_nav.simulation.calibration_audit` places **nine known 20 cm green targets**
on the world plane x=3 m, spanning the image horizontally and vertically.
It observes them from three known poses/yaws (27 target observations). The rig
contains a static X500 base and the original merged/fixed OakD camera mount;
there are no motor plugins or PX4. World coordinates and known model poses,
not model depth predictions, supply the projection reference.

The coordinate transform is body FLU → optical right/down/forward = −Y/−Z/+X.
The optical center is `(0.13233,0,0.26078)` m in the body. RGB and depth sensor
poses coincide. Green component centroids/corners are detected from actual
renders and compared to projected known 3D points; independent least-squares
K fitting is diagnostic only and **never changes the camera calibration**.

| Check | Result |
|---|---|
| Rendered RGB / depth resolution | 640×360 / 640×480 |
| Declared RGB fx, fy | 465.741156, 465.741156 px |
| Declared RGB cx, cy in image-edge coordinates | 320, 180 px |
| Pixel-index principal point | 319.5, 179.5 px |
| Fitted fx, fy from rendered targets | 465.921741, 465.338159 px |
| Fitted cx, cy in image-edge coordinates | 320.041991, 179.988134 px |
| Maximum center residual | 0.541886 px |
| P95 / maximum target-corner residual | 0.716709 / 0.876778 px |
| Maximum target-interior optical-Z RMSE | 0.000283332 m |
| Live RGB and depth CameraInfo checks | Both received and matched frozen SDF |

The fitted focal differences are +0.039%/−0.087%, consistent with finite raster
resolution, segmentation and subpixel edge placement. There is **no additional
intrinsic, orientation or mounting error demonstrated at this resolution**.
The earlier half-pixel fix remains correct. No K values were adjusted to reduce
model error. Remaining uncertainty includes subpixel raster/nearest-neighbor
registration at discontinuities, not a factor-of-two metric-scale uncertainty.

RGB horizontal FOV is 1.204 rad, vertical approximately 42.2611°; depth HFOV is
1.274 rad and vertical FOV is computed from its own height/focal. The complete
matrices/FOVs and 108 corner residuals are saved in `calibration_final/report.json`.
CameraInfo/image-edge coordinates are converted to OpenCV integer-center
coordinates explicitly before registration.

The actual installed DA3 InputProcessor was invoked without a checkpoint in a
shape-only K-transform check (not a model accuracy sample) to
verify K transformation to 504×280: fx≈366.7712, fy≈362.2431, cx=252, cy=140.
This confirms its small nonuniform patch-rounding transform. Metric3D resizes
to 1064×598 and pads 9 pixels above/below: geometric fx≈774.2947 and
fy≈773.6478, cx=532, cy=308. Its scalar canonical conversion uses horizontal
focal≈774.2947; integer height rounding differs from an ideal isotropic
598.5-pixel height by 0.084%. These known sub-percent conventions do not
explain meter-scale errors. The original wrappers/preprocessing are unchanged.
Cropping/unpadding and channel order were also independently exercised in the
[previous real-output contract audits](RGB_DEPTH_ACCURACY.md).

### Clipping limitation, separate from calibration accuracy

The configured clipping intervals are RGB **0.1–100 m** and depth
**0.2–19.1 m**. Rendered checks at 0.05, 0.15, 0.25, 18, 20 and 105 m agree
with those limits. At 0.25/18 m depth returned approximately 0.250000/18.000004 m;
at 20 m depth was invalid while RGB still saw the target; at 105 m neither did.

At **0.15 m**, RGB sees the target but the depth renderer clips it away and
returns **7.15 m background depth**. At 0.05 m both renderers clip the target,
and depth sees 7.05 m background. Therefore a positive far depth is not proof
that there is no geometry inside the sensor's near plane. This is a clipping
visibility limitation, not a calibration correction or a model scaling fix.
It must not be hidden by treating that background as the close target's GT.
The new evaluation intentionally samples obstacles outside the near clip;
the historical GT flights stopped much farther away and remain unchanged.

An additional oblique check separates **output units** from **far clipping**:
at yaw 0.55 rad, an 18 m target returns optical Z≈15.340 m (center expectation
15.345 m; sampled patch spans a sloping plane). At 20 m ray distance, RGB still
sees the target, but depth clips it even though its optical Z≈17.050 m is below
19.1 m. The installed Ogre2 shader's far rejection uses point/ray length while
the exported depth value remains optical Z. No ray-range conversion should be
applied to the depth output. The final corpus minimum finite GT is 0.432746 m;
known camera-to-box geometry remains at least 0.4625 m away, outside near clip.

The camera/FOV and material formats follow the primary
[SDFormat camera specification](https://sdformat.org/spec/1.8/sensor/) and
[Gazebo rendering material implementation](https://github.com/gazebosim/gz-sim/blob/main/src/rendering/SceneManager.cc).

## Evaluation and evidence

The model checkpoints and shared adapter are the same as in
[RGB_AI_INTEGRATION.md](RGB_AI_INTEGRATION.md). Predictions use real cached
DA3METRIC-LARGE and Metric3D ViT Small inference. No GT-based scale/shift fitting,
checkpoint replacement, threshold tuning or held-out model selection is used.
Reported signed error is prediction−GT, so positive errors are dangerous
overestimation. Reference validity, prediction coverage, ROI and sector-level
statistics are kept separate.

The static 2.15 m classification is the stationary 1.8 m threshold plus 0.35 m
hysteresis. The real controller additionally uses trusted speed/frame age to
increase braking distance and requires temporal recovery. The static counts
are not claims that every such frame would produce a moving FORWARD command.

Full quantitative results, matched-pair deltas, performance measurements and
verification results follow in the generated evidence section below. Offline
inference timing excludes capture contention and does not establish live
qualification. Static false-safe/false-stop sector classifications are not
actual flight commands, stopping distances or collision probabilities.

## Reproduction commands

Run from the repository. The following commands start **camera-only** servers
and use NEW output directories; existing corpora are never overwritten:

```bash
PX4_ASSETS="$PWD/outputs/simulation/vendor/PX4-v1.16"
.venv-simulation/bin/python -B -m tello_nav.simulation.realism_capture \
  --px4-root "$PX4_ASSETS" --world corridor_detailed --preview \
  --output outputs/simulation/realism_preview_corridor
# Replace --world with warehouse or courtyard for the other requested scenes.
# q/Esc closes the RGB window and only its owned server.

# For a full Gazebo GUI scene view (no drone/PX4):
GZ_PARTITION=ai_realistic_view GZ_SIM_RESOURCE_PATH="$PWD/simulation/assets" \
  gz sim -r simulation/worlds/realistic/corridor_detailed.sdf
# Similarly: warehouse.sdf or courtyard.sdf. Close that GUI/server explicitly.

# Independent static mounted-camera audit:
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.calibration_audit \
  --px4-root "$PX4_ASSETS" --output outputs/simulation/calibration_repeat

# Repeat the frozen capture design, if needed (does not modify the old corpus):
.venv-simulation/bin/python -B -m tello_nav.simulation.realism_capture \
  --px4-root "$PX4_ASSETS" --output outputs/simulation/realism_repeat \
  --distances 0.5 0.8 1.2 1.8 2.5 3 6 8 --heights 0.6 1 1.5
```

Cached-frame inference can be repeated without starting any simulator:

```bash
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/realism_study/corpus_v2 --source da3 \
  --allow-model-download --output outputs/simulation/realism_study/da3_repeat
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.accuracy_evaluate \
  --corpus outputs/simulation/realism_study/corpus_v2 --source metric3d \
  --allow-model-download --output outputs/simulation/realism_study/metric3d_repeat
```

Constructor permission is explicit because unchanged wrappers may fetch assets
if caches are absent; these runs reuse the existing caches. The offline flag
applies to Hugging Face; do not remove the Torch Hub cache and assume that its
constructor will remain offline.

Stationary live perception benchmark (one model/process at a time):

```bash
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.realism_capture \
  --px4-root "$PX4_ASSETS" --world corridor_detailed --live-source da3 \
  --allow-model-download --live-seconds 15 --output outputs/simulation/live_da3_repeat
# Repeat with --live-source metric3d and a different output directory.

# Rebuild tables/figures from the saved completed study (no inference/flight):
.venv-simulation/bin/python -B -m tello_nav.simulation.realism_report \
  --study outputs/simulation/realism_study
.venv-simulation/bin/python -B -m unittest discover -s tests -v
```

The GUI examples are supported scene-launch commands; interactive GUI and
screen-recording performance are not claimed verified by headless renders.
Meshes/textures can be regenerated with
`.venv-simulation/bin/python -B -m tello_nav.simulation.realistic_worlds`.
Do not regenerate/change frozen study assets while running its hash validation.

## Capture lifecycle and verification scope

The initial monolithic multiworld processes wrote complete corpora but two
reported exit 143 during/after teardown. Their exact signal origin is not
established; a clean process exit is not claimed for those runs. The final 336
frames and both model outputs were independently loaded/validated, including
shape, timestamps and matched depth invariants. Retaking identical images was
not used to conceal a lifecycle issue.

The capture CLI now isolates each world in a fresh Python child to avoid
repeated native Transport initialization/teardown in one process. A separate
seven-world lifecycle smoke test captured 14 actual frames; all seven children
and the parent exited normally, and all recorded cleanup stages are closed.
Both live model benchmark processes also exited 0. An outside-sandbox,
read-only process inventory found no remaining study server processes.
The full 336-frame rerun with the revised child orchestration was not repeated;
the revised lifecycle was exercised on all seven worlds with the small smoke.

## Quantitative results and decision — 2026-12-02

Both actual pretrained models completed all 336 frames (672 predictions). Metrics use 77,340,015 valid paired pixels per model; reference image coverage is 99.904%, with 100% prediction coverage on valid GT. Coverage is numeric validity, not confidence.

| Model | AbsRel | RMSE m | signed bias m | median / P90 / P95 absolute error m |
|---|---:|---:|---:|---:|
| da3 | 0.423382 | 1.586937 | -0.616290 | 0.5826 / 2.1853 / 3.0076 |
| metric3d | 0.540709 | 1.643113 | -0.409348 | 0.7912 / 2.3857 / 4.0551 |

The old 96-frame scores remain DA3 0.593054 / 2.126393 m and Metric3D 0.521543 / 2.160228 m (AbsRel / RMSE). New aggregate results have a different distribution and are not a pure model improvement. No model or calibration correction was applied.

### Matched comparisons

Each comparison has 48 matched poses. Numbers below are paired mean **frame** AbsRel, distinct from pixel-weighted subset aggregates.

| Change | DA3 before → after (delta) | Metric3D before → after (delta) | max GT change |
|---|---:|---:|---:|
| wall_plain → wall_textured | 0.5632 → 0.2544 (-0.3088) | 0.5233 → 0.7053 (+0.1821) | 0.000000 m |
| corridor_empty → corridor_detailed | 0.4505 → 0.4241 (-0.0264) | 0.3600 → 0.4266 (+0.0666) | 0.261591 m |
| corridor_detailed → corridor_dim | 0.4241 → 0.4225 (-0.0016) | 0.4266 → 0.4212 (-0.0055) | 0.000000 m |

The wall appearance change reduced DA3 mean frame AbsRel by about 54.8%, while worsening Metric3D by about 34.8%. Added detail helped DA3 modestly and worsened Metric3D; the tested dimming had small mean effects. Thus surface appearance matters, but more realism/detail is not universally beneficial. The detail comparison also changes geometry/fixtures; only the material and dimming pairs preserve GT exactly.

### Scene, height and view results

| Model / subset | AbsRel | RMSE m | bias m | near-ROI over +0.5m | false-safe / false-stop at 2.15m |
|---|---:|---:|---:|---:|---:|
| da3 / all | 0.4234 | 1.587 | -0.616 | 16.8% | 11 / 94 |
| da3 / scene:corridor_detailed | 0.4246 | 0.854 | -0.436 | 28.9% | 2 / 16 |
| da3 / scene:corridor_dim | 0.4230 | 0.818 | -0.380 | 33.2% | 2 / 15 |
| da3 / scene:corridor_empty | 0.4508 | 1.446 | -0.095 | 4.5% | 2 / 10 |
| da3 / scene:courtyard | 0.2338 | 0.715 | -0.148 | 0.2% | 2 / 3 |
| da3 / scene:wall_plain | 0.5632 | 2.903 | -1.800 | 0.0% | 0 / 24 |
| da3 / scene:wall_textured | 0.2544 | 0.949 | -0.319 | 0.0% | 0 / 2 |
| da3 / scene:warehouse | 0.6144 | 2.072 | -1.134 | 61.4% | 3 / 24 |
| da3 / height:0.6 | 0.4097 | 1.511 | -0.164 | 21.9% | 8 / 25 |
| da3 / height:1 | 0.4068 | 1.495 | -0.696 | 15.0% | 0 / 25 |
| da3 / height:1.5 | 0.4537 | 1.743 | -0.988 | 13.5% | 3 / 44 |
| da3 / yaw:-0.1 | 0.4227 | 1.583 | -0.615 | 17.1% | 6 / 47 |
| da3 / yaw:0.1 | 0.4241 | 1.591 | -0.617 | 16.6% | 5 / 47 |
| metric3d / all | 0.5407 | 1.643 | -0.409 | 42.3% | 18 / 72 |
| metric3d / scene:corridor_detailed | 0.4271 | 0.885 | -0.169 | 8.4% | 2 / 8 |
| metric3d / scene:corridor_dim | 0.4217 | 0.813 | -0.088 | 18.6% | 2 / 6 |
| metric3d / scene:corridor_empty | 0.3602 | 1.234 | -0.521 | 4.5% | 2 / 10 |
| metric3d / scene:courtyard | 0.6611 | 1.378 | -0.076 | 90.1% | 6 / 7 |
| metric3d / scene:wall_plain | 0.5233 | 2.612 | -1.598 | 12.2% | 0 / 24 |
| metric3d / scene:wall_textured | 0.7053 | 2.088 | -0.531 | 86.6% | 0 / 5 |
| metric3d / scene:warehouse | 0.6858 | 1.687 | +0.119 | 90.5% | 6 / 12 |
| metric3d / height:0.6 | 0.5477 | 1.408 | +0.203 | 50.0% | 16 / 9 |
| metric3d / height:1 | 0.5275 | 1.556 | -0.492 | 40.4% | 1 / 25 |
| metric3d / height:1.5 | 0.5469 | 1.923 | -0.939 | 36.1% | 1 / 38 |
| metric3d / yaw:-0.1 | 0.5623 | 1.646 | -0.353 | 45.6% | 10 / 33 |
| metric3d / yaw:0.1 | 0.5191 | 1.641 | -0.465 | 39.0% | 8 / 39 |

Warehouse and courtyard remain separately labeled held-out categories. DA3 performed much better in the courtyard (AbsRel 0.2338 versus Metric3D 0.6611), but both struggled in the warehouse (0.6144 / 0.6858). The detailed/dim corridor near-ROI error rates favor Metric3D, so pooled rankings should not be presented as universal. Exact per-distance and scene×height fields are included in summary JSON/CSV.

### Near-obstacle errors and qualification

For the controller ROI with GT ≤1.8 m, both models have 21,257,330 valid paired pixels. Positive errors mean overestimation.

| Model | signed bias m | P95 / P99 positive-tail signed error m | overestimate >0.5m | max positive error m |
|---|---:|---:|---:|---:|
| da3 | +0.0874 | +0.9619 / +1.6214 | 16.85% | 3.1837 |
| metric3d | +0.3642 | +1.3287 / +1.9339 | 42.29% | 30.1152 |

At the static 2.15 m threshold, DA3 has **11 false-safe / 94 false-stop frames**; Metric3D has **18 / 72**, out of 336. At 1.8 m the counts are 16 / 69 and 33 / 67. Unknowns are not counted as clear. Static decisions do not include the actual controller’s state/history or speed-dependent braking margin.

**DA3 is more reliable on pooled near-ROI measurements in this corpus, but neither is qualified.** Average errors exceed the existing 0.25 AbsRel criterion, dangerous positive tails and false-safe cases remain, and live receipt-age timing also fails. Blank close-up walls remain ambiguous even inside detailed environments. No single global scale correction is appropriate.

### Measured performance

Offline measurements exclude one warmup. Live means/P95 below exclude the first two results; live effective FPS includes the whole 15-second instrumented window and initial warmup. Live sampling is stationary, headless, 25 Hz SIM at target 0.25×, without simultaneous offline inference or GUI recording. Instrumentation includes periodic resource queries.

| Model / mode | mean / P95 inference ms | effective wall FPS | P95 receipt→completion ms | Torch peak allocated MiB | process peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| da3 / offline | 110.63 / 116.75 | N/A | N/A | 1466.4 | 3368.2 |
| da3 / live_warm_excluding_first_two | 121.98 / 136.70 | 5.923 | 184.85 | 1466.4 | 3420.9 |
| metric3d / offline | 318.96 / 332.13 | N/A | N/A | 708.1 | 1450.2 |
| metric3d / live_warm_excluding_first_two | 322.34 / 331.52 | 2.950 | 438.23 | 708.1 | 1513.2 |

Receipt-to-completion uses the original native host receipt timestamp; it is not an invented wall-clock capture time. Original SIM timestamps are retained separately. DA3’s 184.85 ms and Metric3D’s 438.23 ms warm P95 exceed the additional 150 ms WALL admission ceiling. Metric3D also misses the 5 FPS criterion. This is distinct from the controller’s 0.15 SIM-second reaction parameter. A fresh qualification at the real demo’s 30 Hz, GUI/recording workload would still be required even after accuracy improves.

| Scene | received RGB FPS WALL | observed RTF | peak owned Gazebo RSS MiB | peak whole-device used VRAM MiB |
|---|---:|---:|---:|---:|
| wall_plain | 6.120 | 0.2498 | 635.4 | 535 |
| wall_textured | 6.137 | 0.2505 | 608.9 | 548 |
| corridor_empty | 6.105 | 0.2497 | 675.3 | 549 |
| corridor_detailed | 6.210 | 0.2499 | 810.8 | 549 |
| corridor_dim | 6.197 | 0.2501 | 811.9 | 549 |
| warehouse | 6.180 | 0.2501 | 864.7 | 549 |
| courtyard | 6.215 | 0.2500 | 750.9 | 549 |

The ~6.1–6.2 WALL FPS is consistent with a 25 SIM-FPS sensor at 0.25×, not evidence of real-time camera operation or maximum rendering throughput. At this capped profile, richer scenes maintained RTF; warehouse process RSS rose from about 635 MiB for the plain world to 865 MiB. Whole-device VRAM includes desktop/other allocations. Live peak whole-device usage was 2259 MiB (DA3) and 1411 MiB (Metric3D), within 6 GB. Owned RSS sums include shared pages and are not PSS/exclusive allocation estimates.

DA3 consumed 89 live predictions (5 pending inputs replaced); Metric3D consumed 45 (48 replaced). Native reader overwrites were zero in these two runs. Counts include warmup. Queues remain bounded and original frame ages are not reset on completion.

### Completed checks and limitations

- **158 regression tests in 3.734 s: 155 passed, 3 opt-in live tests skipped.** No skipped test is presented as passed; actual stationary rendering/model execution is separate evidence.
- All seven new worlds passed `gz sdf -k` and actual non-flying renders. The revised isolated-child lifecycle passed all seven worlds / 14 smoke frames with clean exits.
- Both 15-second live model processes exited normally. The mounted-camera audit and oblique clipping follow-up ran on actual rendered targets.
- All **480 original corpus/prediction files** match the prior evidence hashes. All **nine historical GT JSON/PNG/ULog artifacts** match their prior hashes. Historical flights were not rerun because arming was prohibited.
- GUI interaction, screen recording, real-time hardware operation, physical DJI Tello calibration and neural closed-loop flight remain unverified. No packages/weights were installed or downloaded for this study.
- Model wrappers, shared model preprocessing, core controller, safety limits and original flight world were not altered. Only diagnostic analysis/capture tooling and new scene assets were added/extended. No commit or push was made.

### Evidence and next steps

Artifacts: [scene gallery](evidence/realism_study_2026-12-02/scenes.png), [matched views](evidence/realism_study_2026-12-02/matched.png), [accuracy/distance curves](evidence/realism_study_2026-12-02/accuracy.png), [good/failure heatmaps](evidence/realism_study_2026-12-02/examples.png), [sector measurements](evidence/realism_study_2026-12-02/sectors.png), [calibration projections](evidence/realism_study_2026-12-02/calibration.png), [DA3 scatter/distributions](evidence/realism_study_2026-12-02/da3_diagnostics.png), [Metric3D scatter/distributions](evidence/realism_study_2026-12-02/metric3d_diagnostics.png), and [machine-readable results](evidence/realism_study_2026-12-02/summary.json). CSVs include frames, subsets, per-sector min/P10/coverage and offline/live performance.

No additional K/extrinsics error was found; remaining scale/scene ambiguity, appearance/domain sensitivity, model failures and latency—not an adjustable camera calibration—currently prevent qualification. Continue with stationary held-out material/lighting/obstacle cases and real calibrated recordings, prioritizing DA3 without assuming its corridor/warehouse failures are solved. Evaluate validated uncertainty/unknown handling and realistic known-size cues; do not secretly fit GT correction factors or discard failure scenes. Require acceptable near-ROI tails, qualification under actual live load, and separate explicit authorization before any neural flight.

# RGB-based AI navigation integration — 2026-12-02

Follow-up: [RGB_DEPTH_ACCURACY.md](RGB_DEPTH_ACCURACY.md) documents the expanded
96-pose accuracy investigation, pixel-center registration fix, signed error
tails and near-obstacle failures. The measurements below are preserved as the
original integration results; neither source is currently qualified for flight.

## Outcome and Git synchronization

The RGB/provider/controller integration is implemented. **Actual pretrained DA3
and Metric3D inference on actual stationary X500 RGB has been verified. Neither
model is qualified for autonomous navigation in the tested ground-view scene.**
Both strongly underestimate depth without any GT rescaling. Neural flights are
therefore deliberately blocked before arming; inference success is not a claim
of successful AI flight. See the machine-readable
[evidence](evidence/rgb_ai_2026-12-02/summary.json) and
[comparison](evidence/rgb_ai_2026-12-02/comparison.png).

The working tree was clean at the start. `git fetch --all --prune` retrieved two
commits and `git pull --ff-only` fast-forwarded `main` from `7ee5193` to
**`ec06c6df3a7ae1f48e7315afb21648ab5ba3f252`**. Incoming `ab76225` and `ec06c6d`
added calibration/validation notes, photographs, comparison scripts, README and
updated smartphone calibration. They did not change the model wrappers,
controller or simulation. Incoming code/data were inspected and preserved.
There was no divergence, conflict, stash, new shared branch, commit or push.
The iPhone calibration is not used for the simulator or represented as Tello
calibration. Existing replay, prediction-exchange and Tello code is unchanged.

## Architecture and changed files

```text
Gazebo IMX214 RGB + original capture timestamp
 -> native gz-transport13 reader (original protobuf bytes, bounded latest slots)
 -> RGB decoder + exact pinhole camera calibration
 -> existing TeamModelDepthProvider -> unchanged DA3Metric / Metric3D.predict
 -> latest-only asynchronous NeuralProvider -> camera-Z float32 meters
 -> existing ReactiveController -> existing SI mapping / SafetyMonitor
 -> existing MAVSDK PX4Adapter -> PX4 SITL -> actual X500 physics

Independent Gazebo depth + pose + clock + contacts
 -> reference evaluation / independent safety inhibition, never neural scaling
```

Added `rgb_camera.py`, `native_camera.py`, `depth_provider.py`, `camera_config.py`
and `perception.py` in `tello_nav/simulation/`, plus
`simulation/native/rgb_reader.cpp` and focused RGB/provider tests. Extended the
existing runner and demo CLI; no parallel controller or flight implementation
was created. `gazebo_camera.py` explicitly releases the native node on close:
an otherwise successful real smoke test initially aborted at interpreter exit.
Retests check the actual process exit code, not just a success JSON.

The existing demo's ready flag now records successful nonarming verification;
a failed prepare cannot masquerade as a ready session. Preparation waits for
PX4's real startup-complete marker before configuring heartbeat streaming.
This resolves a reproduced race where Gazebo depth arrived before MAVLink port
14580 existed. Existing process ownership/start-tick checks remain in use.

The runner adds a **pre-arm heading gate** matching the existing post-hover
heading check. The first GT retry had a bad estimator heading (about 40° NED
with the physical model facing east), then failed depth coverage after takeoff
and safely landed. A fresh restart after backing up/resetting only generated parameters in this
isolated new SITL restored an initial heading near 96°; subsequent GT runs are
recorded separately. No magnetic-field, controller or safety thresholds were
changed to force a pass. The saved BSON audit contains magnetic device IDs/priorities and declination,
not a demonstrated hard-iron offset. The exact cause of the initial heading
variation is **not established**; saved state versus estimator startup needs
a controlled follow-up. This remains an operational limitation; never bypass a heading rejection.

## Actual camera geometry, transport and clocks

The pinned X500 already includes OakD-Lite. We reuse its **IMX214 RGB camera**
and keep StereoOV7251 depth unchanged. The generated optional model overlay
changes only RGB dimensions/rate and resolves the original camera mesh URI; it
never edits the PX4 checkout's SDF or changes the depth sensor/inertial model.

| Property | RGB | GT depth |
| --- | --- | --- |
| Tested dimensions | 640×360 | 640×480 |
| Original upstream RGB dimensions | 1920×1080 | N/A |
| Horizontal FOV | 1.204 rad | 1.274 rad |
| Nominal rate | 30 Hz **simulation time** | 30 Hz **simulation time** |
| Pinhole focal length at tested dimensions | fx=fy≈465.7412 px | fx=fy≈432.4960 px |
| Principal point | (320,180) | (320,240) |
| Clip | 0.1–100 m | 0.2–19.1 m |
| Sensor pose in `camera_link` | (0.01233,−0.03,0.01878), no rotation | identical |

`camera_link` is mounted at `(0.12,0.03,0.242)` relative to X500: optical center
`(0.13233,0,0.26078)` in the body FLU frame, looking forward (+X in Gazebo).
The body origin rests about 0.013 m below the floor, so the stationary test's
camera is about 0.248 m above it. This ground view and the textureless wall are
not representative of every airborne scene. Failed ground-view qualification
must not be generalized to all model inputs, or silently corrected with GT.

Actual topics in the X500 world:

```text
/world/obstacle_world/model/x500_depth_0/link/camera_link/sensor/IMX214/image
/world/obstacle_world/model/x500_depth_0/link/camera_link/sensor/IMX214/camera_info
/depth_camera
/camera_info                         # depth CameraInfo on this Harmonic model
/world/obstacle_world/clock
/world/obstacle_world/pose/info
/wall_contacts
```

This host now reports **Transport 13.7.0** (the older integration report listed
13.6.0). Python subscriptions intermittently missed RGB or CameraInfo despite
successful native `gz topic` reads. The native reader reliably delivers original
`gz.msgs.Image` / `gz.msgs.CameraInfo` protobufs. It maintains one latest slot
per channel, forwards overwrite counts and **native monotonic receipt time**,
and exits when its owned parent closes the pipe. Python never retimestamps an
old queued frame as newly received. Compilation uses existing g++ and
`pkg-config --cflags --libs gz-transport13 gz-msgs10`; no new system package is
required on the tested machine. The compiled binary/cache stays in ignored
`outputs/simulation/native/`. GT-only replay/flight does not require this reader.

Exact SDF pinhole intrinsics are canonical: `f = width/(2*tan(hfov/2))`, square
pixels and principal point at `(width/2,height/2)`. Runtime CameraInfo is
cross-checked against these values when received; mismatches latch a fault.
The successful native-reader captures received **both** CameraInfo streams.
Special lenses or distortion in SDF are rejected, not approximated. Source and
calibration hashes are preserved. This is virtual-camera calibration derived
from rendering geometry, not calibration using GT depth values.

Different FOV/aspect ratios prohibit direct RGB/depth resizing for evaluation.
With the verified coincident optical centers/orientations, RGB rays are mapped
through both K matrices into depth pixels. Nearest-neighbor sampling avoids
blending depth boundaries; outside-FOV/invalid pixels stay NaN. Depth remains
optical-axis Z, not Euclidean ray range. The decoder supports RGB8, BGR8, RGBA8
and BGRA8 with stride validation and explicit RGB channel order.

Independent 30 Hz sensors can start at different phases. Stationary pairing
allows at most **0.021 simulation seconds**, logs both original timestamps and
the actual delta, and rejects camera motion during the stationary sample set.
Moving-flight evaluation uses a stricter **0.004 s** bound and omits unmatched
metrics instead of scoring mismatched frames. The controller always uses the
RGB capture time, whether or not a GT reference can be paired.

The world retains **0.25× target real time**: nominal 30 Hz sim means at most
7.5 Hz wall-time capture at that factor. Controller/capture ages use simulation
time; receipt/processing/watchdog intervals use host monotonic wall time.
A slower simulation is not proof of real-time performance. GT live preview shows actual RGB and registered GT. A single selected neural
source also supports live RGB/prediction/GT preview with matching capture
stamps and receipt-age labels. Stale or unmatched predictions are omitted.
Preview never calls a flight adapter, closes when its camera/clock stops,
and the native child exits if its parent dies. Saved comparison plots are
explicitly snapshots, not stale predictions labeled as live.

Tello deployment differs: this is a perfect pinhole camera on an X500, with
known intrinsics, no real lens distortion/rolling shutter/video compression,
and a different mounting/FOV. Only the front-facing 16:9/30 Hz configuration
loosely resembles a video-camera workflow. No physical Tello calibration or
flight performance is established.

## Model contracts and stationary measurements

The shared adapter remains responsible for RGB input validation, focal scaling,
output H×W alignment and invalid-value masking. No preprocessing is duplicated.

* DA3 uses **`depth-anything/DA3METRIC-LARGE`**, not a relative-depth substitute.
  The unchanged wrapper writes RGB correctly as BGR PNG for upstream loading,
  applies its processed-width focal / 300 canonical conversion and restores
  input dimensions. Upstream uses automatic mixed precision; “native” does not
  mean forcibly FP32 DA3 inference.
* Metric3D uses **`metric3d_vit_small`** and the official
  `metric_depth_vit_small_800k.pth`. Its unchanged wrapper normalizes RGB,
  letterboxes to **616×1064**, unpads and applies scaled focal / 1000. Saturation
  at 300 m is unknown in the shared adapter. Reducing RGB dimensions alone does
  not reduce that fixed internal inference size.
* An explicit, separately labeled `--precision fp16` benchmark wraps Metric3D
  in CUDA autocast without changing its resizing, scaling or checkpoint.
  DA3 keeps its own precision path. Models run sequentially, not concurrently.

The original wrapper files are unmodified. A separate smartphone positive
control using the incoming real wall photo and its own calibration reproduced
DA3 AbsRel **0.09375** and Metric3D **0.56909** at eight geometry-labeled near-wall
points. This supports the loader/wrapper path and reproduces the known
Metric3D near-distance problem. It does not prove a universal model scale or
calibrate the simulator; `phone_control.json` retains that separate scope.

The original wrapper files are unmodified. The official sources and actual
weight hashes are recorded in evidence. Downloads/builds/caches are ignored;
no checkpoint or raw recording is added to Git.

| Stationary X500 configuration | AbsRel | RMSE (m) | Valid paired coverage | Warm mean / P95 inference (wall s) | Effective pipeline FPS (wall) | Peak Torch allocated VRAM (MiB) | Navigation gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DA3 native precision | 0.54834 | 3.22105 | 100% | 0.19158 / 0.21010 | 3.287 | 1466.4 | REJECT |
| Metric3D native FP32 | 0.54520 | 3.18468 | 100% | 0.33463 / 0.33979 | 2.636 | 708.1 | REJECT |
| Metric3D FP16 benchmark | 0.54499 | 3.18008 | 100% | 0.28865 / 0.30221 | 2.928 | 612.3 | REJECT |

These are five measured frames after one separately recorded warm-up, except
older first-attempt artifacts that explicitly retain their cold first sample.
The first Metric3D native inference was about 2.08 s. Earlier exploratory DA3
samples averaged 0.134 s / 5.31 FPS; the final native-receipt campaign above
averaged about 0.192 s / 3.29 FPS. These runs show load variability, not a stable
real-time claim. Native overwrite counts include initialization/warm-up (and
preview where enabled), so they are not directly comparable flight-drop rates. Effective FPS includes
capture waiting and artifact/evaluation overhead; inference latency measures
only the synchronous wrapper call (CPU output forces GPU completion). Native transport receipt-to-completion latency is separately logged and can
exceed inference latency. Capture age is separately measured in **simulation
seconds**, against the latest observed world clock; no capture wall-time is
invented. Schema v2 uses `receipt_to_completion_wall_s` and
`observed_capture_age_sim_s` explicitly. Peak RSS is a process-lifetime high-water mark, not isolated network
memory. Torch allocation excludes Gazebo/desktop GPU allocations. The target
hardware is Ryzen 7 7735HS, about 15 GB RAM and RTX 3050 Laptop 6 GB VRAM.

Both models returned correctly shaped finite metric-convention arrays, but
median prediction/reference ratios were only **0.28–0.30** in this ground-view
scene. This is a measured failure of uncorrected scale/scene generalization,
not a units guarantee from a model name. Neither outputs nor intrinsics were
fitted to GT. The combined figure uses pixel-identical RGB from separate
stationary runs, with each model evaluated against its own paired reference;
it is not presented as simultaneous dual-model inference.

New navigation qualification requires five valid stationary samples, ≥90%
paired coverage, known controller ROI, AbsRel≤0.25, median ratio in [0.75,1.25],
P95 receipt-to-completion ≤**0.15 wall seconds**, and effective throughput ≥5
wall FPS. This is an additional conservative benchmark policy, distinct from
the controller's 0.15 **simulation-second** reaction parameter. The report must
match source, checkpoint hashes, wrapper/adapter code, GPU/runtime and camera
rig/calibration. The measured quality gate remains false even if performance
improves. A JSON success flag alone cannot bypass revalidation of its rows.

This is a technical admission gate, not a proof of safe control in arbitrary
scenes. The independent monitor and runtime freshness checks remain mandatory.
The native Transport addition also preserves pre-pipe receipt time so queueing
cannot hide latency. No stale prediction is refreshed on inference completion.

## Controller and safety behavior

`--depth-source {gazebo_gt,da3,metric3d}` selects an explicit provider. Estimates
contain original capture time, original receipt, completion time, inference
latency, source, coverage, calibration ID, meter units and camera-Z convention.
The neural worker has one running input and one pending latest input; outdated
pending frames are replaced and counted. It does not receive reference depth.
Exceptions latch a failure and suppress motion. A bounded native-reader slot
also drops obsolete RGB frames rather than accumulating a pipe backlog.

Stationary reports also log `non_executed_controller_command` from the actual
predicted maps using the unchanged controller, clearly labeled depth-only
dry-run with no telemetry and **no adapter calls**. The real maps produced
BRAKE/STOP decisions in this ground view.

The existing Reactive Controller, command mapping and PX4 adapter are reused.
Forward remains 0.45 m/s with the original horizontal 0.6 m/s cap, 1.8 m minimum
obstacle threshold, 0.5 wall-second sensor/telemetry deadlines and 0.3 wall-second
command watchdog. Neural work runs off the asynchronous telemetry/control loop.
Initial predictions must be fresh and cover the ROI before arming. A stopped
or slow predictor produces zero/inhibition through existing safety paths.

Independent wall clearance still uses Gazebo body pose and the conservative
0.5 m envelope; wall contacts remain latched. GT/pose supervisor interventions
are separately logged as `supervisor_intervention`, counted, and force a model
avoidance result to fail. They cannot become neural-navigation success. No
physical adapter, network host or real Tello is accepted by the simulation CLI.

## Verification status and actual flight evidence

| Milestone | Actual result |
| --- | --- |
| Real Gazebo RGB rendering/decoding | PASS, camera-only diagnostic and actual X500 |
| Actual DA3 inference on X500 RGB | PASS, genuine pretrained CUDA execution |
| Actual Metric3D inference on X500 RGB | PASS, genuine pretrained CUDA execution |
| DA3 comparison to paired GT | MEASURED; scale/performance qualification FAIL |
| Metric3D comparison to paired GT | MEASURED; scale/performance qualification FAIL |
| Asynchronous neural provider + actual PX4 communication | PASS for both models, **nonarming smoke only** |
| DA3-driven physical simulation flight | NOT RUN: rejected stationary qualification |
| Metric3D-driven physical simulation flight | NOT RUN: rejected stationary qualification |
| Original three GT flight scenarios | PASS after fresh restart; initial failed trial retained |

The final real GT campaign used the same wall world, 0.25× profile, controller
and velocity limits, with the GUI open. Every successful run landed/disarmed:

| Experiment | Result | Minimum clearance, all recorded phases (m) | Navigation minimum (m) | Stopping travel (m) | Detection to stop (simulation s) | Peak measured speed (m/s) | Wall contacts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clear path | PASS | 4.106214 | 4.488801 | N/A | N/A | 0.462621 | 0 |
| Wall obstacle | PASS | 1.393729 | 1.393719 | 0.275226 | 0.992000 | 0.471610 | 0 |
| Interrupted depth | PASS | 3.633966 | 3.639952 | 0.274587 | 1.024000 | 0.469211 | 0 |

Clear path moved **1.003148 m**. Commanded speed was **0.45 m/s**; raw PX4
`trajectory_setpoint` ULogs independently confirm the commanded magnitude.
For wall and interrupted-depth runs, all audited post-trigger PX4 horizontal
setpoints were **zero**; measured physical speed fell to rest. The independent
ULog ground-truth velocity audit and full-phase pose clearances are in
`outputs/simulation/rgb_verification/flight_audit.json` and the compact summary.
Observed navigation real-time factors were approximately **0.24995–0.24998**.
Repeated BRAKE/STOP labels remained zero-velocity commands; no FORWARD state
resumed after the stopping trigger. The controller was not modified.

These are **GT-driven flights**, not neural avoidance successes. Neural A/B/C
flight rows are explicitly blocked, with unavailable values rather than fake
zero collisions/distances in
[experiment_comparison.csv](evidence/rgb_ai_2026-12-02/experiment_comparison.csv).
GT accuracy columns are N/A because it is the reference source. GT control uses
its preserved depth FOV; neural maps use the RGB FOV. Registration is used for
accuracy evaluation, not to silently replace the original baseline geometry.
The intentional stale run's consumed-depth FPS and maximum age include its
injected freeze; they are not the camera's normal capture performance.

The final complete suite ran **147 tests in 41.871 s: 147 passed, zero skips**,
with actual PX4, rendered RGB and actual asynchronous DA3 inference tests opted
in. A targeted real Metric3D asynchronous-provider/PX4 smoke test also passed
(**1 test in 23.220 s**). Both model tests use `--smoke` and never arm. The normal
simulator-free invocation ran **147 in 8.045 s: 144 passed, 3 live tests skipped**.
Logs are `all-tests-final.log`, `live-metric3d-provider-test.log`, and
`unit-tests-final.log` under `outputs/simulation/rgb_verification/`.

Native-reader parent-death cleanup was tested against an owned dummy parent:
the child exited and no unrelated process was signalled. The final Gazebo GUI
and live RGB/registered-GT preview were visually inspected from owned-window
captures; actual DA3/RGB/prediction/GT preview ran for a bounded 12 seconds and
closed normally. Screenshots and small flight/perception plots are included in
`docs/software/evidence/rgb_ai_2026-12-02/` (no weights or raw recordings).
Screen-recording software load itself remains untested.

**Final state:** fresh simulation prepared, GUI open, X500 unarmed on the ground.
No further flight was initiated on that final spawn. All later tests were
stationary/nonarming. The full neural-flight success criterion remains unmet;
software connectivity and correct-shaped predictions do not cure the measured
depth error.

## Reproduce using the prepared local installation

Run from AI-project. The restored external source/build is now persistent in
ignored outputs, rather than the missing old `/tmp` checkout. The demo scripts
automatically reuse this installation and the existing project model caches;
the exports below make those paths explicit. Changing an active demo's RGB
settings requires stopping and preparing a fresh instance.

```bash
export PX4_ROOT="$PWD/outputs/simulation/vendor/PX4-v1.16"
export TORCH_HOME="$PWD/outputs/simulation/model-cache/torch"
export HF_HOME="$PWD/outputs/simulation/model-cache/huggingface"

# Setup and GUI do NOT arm or start any experiment.
./simulation/scripts/demo_prepare.sh --rgb-width 640 --rgb-height 360 --rgb-fps 30
./simulation/scripts/demo_gui.sh

# A separate terminal: real live RGB + registered GT preview (q/Esc closes it).
.venv-simulation/bin/python -B -m tello_nav.simulation.perception --demo \
  --sources gazebo_gt --samples 5 --preview --output outputs/simulation/rgb_preview

# Stationary actual inference, in separate processes. These do NOT fly.
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.perception --demo \
  --sources da3 --allow-model-download --samples 5 --output outputs/simulation/da3_check
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.perception --demo \
  --sources metric3d --allow-model-download --samples 5 --output outputs/simulation/metric3d_check
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.perception --demo \
  --sources metric3d --precision fp16 --allow-model-download --samples 5 \
  --output outputs/simulation/metric3d_fp16_check
```



To preview a real selected model instead of the GT-only panel (stationary,
no flight commands), select **one** source per process:

```bash
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.perception --demo \
  --sources da3 --allow-model-download --samples 5 --preview --output outputs/simulation/da3_view
# Or use --sources metric3d, optionally --precision fp16.
# Actual flight-state changes are streamed into the existing flight log:
tail -f outputs/simulation/demo/flight.log
```

Do not run a second inference preview alongside a future neural flight without
remeasuring timing; it loads another network and adds GPU/CPU work. Screen
recording load itself has not been benchmarked. Existing runtime deadlines are
kept unchanged.

Check `report.json` and each paired RGB/reference/prediction/comparison artifact.
`--allow-model-download` is still explicit because the unchanged constructors
can fetch code or weights if a cache entry is absent. The tested model cache
already contains both weights. API/package/weight revisions are separate.

After enabling screen recording, **manually** start the GT baseline:

```bash
./simulation/scripts/demo_start.sh --depth-source gazebo_gt --experiment wall
```

Use `--experiment clear` or `--experiment stale` for the other scenarios.
Each flight requires a fresh spawn: stop, prepare, GUI, then start. A used or
failed spawn cannot silently start another flight. The GUI remains open after
landing or a rejected experiment. Only explicit stop closes owned processes.

The following neural commands are implemented, but **will reject the current
failed qualification reports without arming**. They are not successful flight
examples. Do not edit the gate/report or rescale predictions to make them run:

```bash
AI_PROJECT_SIM_PYTHON="$PWD/outputs/simulation/model-env/bin/python" \
./simulation/scripts/demo_start.sh --depth-source da3 --experiment wall \
  --allow-model-download --perception-report outputs/simulation/da3_check/report.json

AI_PROJECT_SIM_PYTHON="$PWD/outputs/simulation/model-env/bin/python" \
./simulation/scripts/demo_start.sh --depth-source metric3d --experiment wall \
  --allow-model-download --perception-report outputs/simulation/metric3d_check/report.json
```

For actual nonarming provider+PX4 communication checks, the existing runner also
supports `--smoke --depth-source ...`; it never arms. It uses the selected real
network, not GT in its place. The general supported CLI is:

```bash
.venv-simulation/bin/python -B -m tello_nav.simulation.runner --help
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.perception --help
python -m json.tool outputs/simulation/da3_check/report.json
xdg-open docs/software/evidence/rgb_ai_2026-12-02/comparison.png
.venv-simulation/bin/python -B -m unittest discover -s tests -v
./simulation/scripts/demo_stop.sh
```

Existing controller/replay/model/Tello tests remain part of the suite. The
opt-in `AI_PROJECT_SITL_SMOKE=1` and `AI_PROJECT_RGB_SMOKE=1` tests exercise actual
Gazebo/PX4 and actual rendered RGB, respectively; normal runs skip those.
Unit-model stubs are explicitly not pretrained-inference evidence.

## Measured environment and remaining limitations

PX4 v1.16.0 is `6ea3539157ca358c70a515878b77077af7d4611d`; model submodule is
`e05f4312d3f28aa621157610584a4870406cb6d3`. After restoring the source, the
1092-step build succeeded. CMake was regenerated once after the world/model
submodule arrived, because its initial empty world glob omitted `gz_x500_depth`.
Optional GStreamer development components remain unnecessary for this pipeline.
The measured Gazebo versions are Sim 8.15.0, Sensors 8.3.0, Transport 13.7.0
and Msgs 10.4.0. DA3 package source revision is
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`; Metric3D cached source is
`eb5b6fac0dc155e4e52f576e304fbf11655ff339`.

The separate `outputs/simulation/model-env` uses `--system-site-packages` to
reuse the installed CUDA Torch; `.venv-simulation` and system packages were not
replaced. Measured versions include Torch 2.14.1+cu130, torchvision 0.29.2+cu132,
numpy 1.26.4, OpenCV 4.11.0.86, mmcv 1.7.2 with custom ops disabled, timm 0.9.16,
xformers 0.0.36 and official DA3 source. Optional xformers memory-efficient
operators warn that `mslk` cannot be imported; the successfully tested DA3
path uses its available PyTorch attention path. No Gaussian-splatting or
training extras are required by the tested depth inference. The actual saved `pip-check.log` reports inherited typing/ML dependencies
missing or conflicting, including ml-dtypes requiring NumPy≥2, while DA3
requires NumPy<2. The tested inference paths work; this is not a clean universal
Python environment or assurance about unrelated torchvision native operators.
Use separate environments/processes for future dependency experiments.

Initial Git/archive/PyPI/weight transfers suffered timeouts and connection
resets. The Metric3D checkpoint was resumed with an exact HTTP range and its
full SHA-256 checked before loading. The original automatic Hub discovery also
failed transiently; the cache now contains genuine official Git source. These
failures and retries are retained in ignored logs, not replaced with mock
outputs. Automatic approval review timed out on some tool requests; bounded
retries succeeded or independent diagnostics were used. No outstanding approval
is needed for the implemented workflow.

Official references:
[OakD-Lite SDF](https://github.com/PX4/PX4-gazebo-models/blob/e05f4312d3f28aa621157610584a4870406cb6d3/models/OakD-Lite/model.sdf),
[X500 mount](https://github.com/PX4/PX4-gazebo-models/blob/e05f4312d3f28aa621157610584a4870406cb6d3/models/x500_depth/model.sdf),
[DA3 metric checkpoint](https://huggingface.co/depth-anything/DA3METRIC-LARGE),
[DA3 input processing](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/utils/io/input_processor.py),
[Metric3D Hub](https://github.com/YvanYin/Metric3D/blob/main/hubconf.py),
[Harmonic camera publication](https://github.com/gazebosim/gz-sensors/blob/gz-sensors8/src/CameraSensor.cc).

Remaining research work: characterize the strong ground-view/textureless-scene
scale failure, benchmark safely held hovering-height scenes with independent
reference data, and validate temporal/performance behavior before any neural
flight. No arbitrary GT rescaling, threshold relaxation, retraining, physical
Tello operation or claimed neural-navigation pass is justified by these tests.

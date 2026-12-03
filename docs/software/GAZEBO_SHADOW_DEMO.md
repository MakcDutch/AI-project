# Operator-controlled GT flight with read-only DA3 shadow

2026-12-02. The stationary simulator, X500, sensor streams, real DA3 monitor and
PX4 communication were verified. **No flight was initiated in this task.**
Original controller thresholds, neural-flight qualification and the 0.25×
physics profile are unchanged. No Tello connection, install, download, commit
or push was performed.

## What was actually wrong

1. The session was prepared and **DISARMED/Hold**, with `flown=false`. Only the
   monitor had been opened. Preparing/monitoring intentionally does not take
   off; the separate manual `demo_start.sh` command is required. A four-panel
   monitor is not the Gazebo 3D GUI. Both are now separate, explicit stages.
2. The previous world was the original plain wall. A ground-mounted X500 camera
   naturally saw mainly wall/floor. It was genuine RGB, not frozen placeholder
   imagery. The new `corridor` option uses the existing `corridor_detailed.sdf`,
   restores the wall contact sensor and retains the x=6 m front-wall plane and
   0.004-second/.25× physics. Its indoor GUI viewpoint visibly includes X500.
3. DA3 **was loaded and inferring**, not missing. In the old 545-result recording,
   97 results passed freshness. Their inference P50/P95 was 96.6/103.9 ms, but
   observed receipt age over all results was 184.4 ms median /257.4 ms P95.
   The monitor repeatedly reprojected GT and rendered/pumped Qt while submitting
   and consuming results on the same loop. CPU/UI scheduling and inference/load
   latency caused outputs to miss the unchanged 150 ms limit. Black tiles were
   the old unavailable rendering, not evidence that GT had replaced the model.
4. Monotonic receipt/processing timestamps were compatible. SIM capture stamps
   were separately used by controllers/pairing. There was no demonstrated
   seconds/milliseconds or SIM/WALL clock conversion bug. New logs separate
   model duration, completion age, queue/submission delay and observer delay.
5. Active GT telemetry snapshots were written **only after manual flight start**.
   The idle monitor therefore said “idle / telemetry unavailable” even though
   SITL was connected. It now has an independent read-only local PX4 listener
   showing position, velocity, mode and armed/disarmed status while idle, without
   taking MAVSDK's UDP port. The existing actual MAVSDK nonarming readiness test
   separately verifies connection, position, attitude and a known mode.
6. Paired GT was evaluated only when a neural output passed freshness. It was
   unavailable during stale intervals by design. New fresh examples have exact
   RGB/GT capture-stamp matches; historical reference values are labeled history.

The earlier interrupted implementation had not completed its verification or
report. The new stationary checks and screenshots below supersede any impression
that a live flight or continuously fresh neural demonstration was already proven.

## Architecture and safety

```mermaid
flowchart LR
 GT[Native Gazebo GT] --> C[Existing active controller]
 C --> P[PX4 adapter / actual commands]
 P --> G[Gazebo physics / X500]
 C --> F[Bounded one-way active telemetry feed]
 RGB[Gazebo RGB] --> D[Real DA3 fast504]
 D --> S[Independent shadow controller]
 S --> L[Hypothetical commands / logs / monitor]
 F --> L
 T[Read-only PX4 listener telemetry] --> L
```

The observer constructs no PX4/MAVSDK/Tello command adapter and has no transmit
option. Only actual RGB enters DA3. Registered GT is evaluated independently;
no GT scaling or substitution enters the neural panel. The active GT process
never consumes shadow decisions or waits for GPU work. Its optional telemetry
publisher has a one-item queue and a separate best-effort IO thread. The active
loop also checks its existing 0.3-second command budget in shadow demonstrations;
a violation latches the existing safe-stop/landing path. PX4Adapter's existing
independent command watchdog and Offboard-loss failsafe remain unchanged.

The native telemetry tap runs only fixed `px4-listener vehicle_local_position`
and `px4-commander status` reads for the recorded local SITL PID. It checks PID
executable identity and advancing sample timestamps. It owns no MAVSDK socket
and has no arm, takeoff, velocity or land method. Active flight telemetry still
comes from the actual GT runner when that runner is active.

The shadow and registered-GT reference controllers have independent state. Their
comparison uses matching RGB/GT stamps (tolerance .004 SIM seconds), the RGB FOV
and fixed original thresholds without flight telemetry. Actual GT control uses
its original native-depth FOV, dynamic margin and own history. Logs therefore
retain **actual active observations separately**, with their original stamps;
they are not silently treated as matched controller decisions. A forward/GT-stop
flag can include history/unknown differences; a separate confirmed-center flag
requires a known GT center obstacle.

## Exact manual workflow

Run these commands from the repository root, in order. The existing built PX4
checkout and cached model environment are selected automatically. No activation
or package installation is needed.

```bash
# Prepare only: spawn X500, verify real sensors/MAVSDK, confirm DISARMED.
./simulation/scripts/demo_prepare.sh --world corridor \
  --rgb-width 640 --rgb-height 360 --rgb-fps 30

# Actual 3D Gazebo window, with X500 visible inside the corridor.
./simulation/scripts/demo_gui.sh

# Separate live RGB/GT/DA3 monitor; waits for real fresh outputs and telemetry.
./simulation/scripts/demo_monitor.sh
```

The monitor reports READY only after at least three genuinely fresh DA3 results,
recent fresh evidence, an updating monitor and connected native telemetry.
Missing models/dependencies cause an explicit error/status, not a silent black
success tile. Readiness is **not neural navigation qualification**. None of the
commands above arms or schedules flight. The prepared server and monitor persist
until explicitly stopped or their window is closed. Start screen recording now.

**Only when you choose to start the GT flight:**

```bash
./simulation/scripts/demo_start.sh --depth-source gazebo_gt \
  --experiment wall --shadow da3
```

This command keeps the active source GT, waits for monitor readiness, then uses
the existing GT takeoff/hover/approach/stop/land/disarm runner. DA3 stays read-only.
`--shadow da3` together with an active neural source is rejected before arming.
An expired bounded test monitor is replaced with a persistent monitor before a
manual start. The GUI/monitor remain open after the run. A used spawn cannot be
reused: stop/prepare again for another experiment.

Other operator-selected scenarios use `--experiment clear` or `--experiment
stale`. The latter interrupts only active depth consumption; independent RGB
shadow inference can continue. `--world wall` retains the original verified wall
world; `--world textured` uses the existing textured wall fixture with contacts.
The corridor was verified stationary only; **GT flight in this new corridor
with shadow load was not executed**. Prior successful wall/clear/stale flights
remain historical GT evidence, not new shadow-flight results.

```bash
# Safe shutdown: land an active owned flight first; then stop only owned workers.
./simulation/scripts/demo_stop.sh

# To close only the read-only monitor while retaining the prepared simulator:
.venv-simulation/bin/python -B -m tello_nav.simulation.demo monitor-stop
```

No `pkill` or broad Gazebo/PX4 kill is used. Process records include Linux start
ticks. Shutdown leaves physics alive if the owned flight has not completed its
landing cleanup. Do not delete process records while the demo is running.

## Reading and recording the display

- The **Gazebo window** is the actual moving-vehicle view once you manually start.
  The monitor is an additional camera/telemetry view, not a replacement for it.
- `PX4 connected / DISARMED / Hold` with `GT active: IDLE` means preparation is
  complete and flight has not started. This is not a telemetry disconnect.
- After manual start, actual GT state, commanded SI velocity, PX4 speed,
  front-wall clearance, sectors and safety events come from the active feed.
  Missing values are N/A, not zero. Disconnected and stale telemetry are labeled.
- DA3's controller/RC request is **hypothetical / NEVER SENT**. Ground-level
  BRAKE/STOP is unsurprising before takeoff; it is not a flight failure.
- Fresh output is shown with matched RGB/GT. The same 150 ms age check remains.
  If expired, the shadow decision is unavailable. A previous neural map may
  remain visible as **red-labeled STALE HISTORY — NOT USED** so the model's real
  output remains inspectable. This is not accepted fresh depth or a current
  comparison; never interpret it as a live decision. No output at all gets an
  explicit model/warming/error message. Last paired GT is labeled history.
- Controls/input sampling are independent of a throttled UI redraw. OpenCV and
  BLAS thread pools are bounded, source GT registration is reused, and status
  file updates are capped rather than written at every polling iteration.
- On X11 the helper sizes **only the registered demo windows** side by side
  (requested Gazebo 1000×720, monitor 1280×720). Layout is optional/headless-safe;
  the window manager may adjust sizes. This reduces oversized render targets.
  [Gazebo's MinimalScene source](https://github.com/gazebosim/gz-gui/blob/gz-gui8/src/plugins/minimal_scene/MinimalScene.cc)
  describes its size-dependent render texture and vsync-driven rendering.

For recording, keep both windows visible and use a modest capture rate such as
15–30 FPS. Avoid maximizing the 3D renderer to a very large display. Start with
stationary checks; if stale warnings increase, they are real timing failures,
not a reason to raise deadlines. Stale outputs remain unavailable. Closing
unneeded applications is an operator choice; this task did not stop unrelated
applications or modify GPU drivers, clock/power settings or controller limits.

## Actual stationary verification

- The owned disarmed demo was safely restarted into the existing detailed
  corridor. Real X500 pose, clock, native GT and RGB streams were received.
- The actual Gazebo 3D window was visually inspected: X500 is on the tiled floor
  with corridor doors/posters visible. It was not flown or moved artificially.
- Real `DA3METRIC-LARGE`, checkpoint SHA256
  `bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776`,
  loaded from cache via fast504. Valid 360×640 camera-Z meter outputs reached
  the observer and monitor. Identity, finite coverage and timing are recorded.
- A 120-second bounded corridor check logged **684 completed outputs, 336 fresh**;
  **all 336 fresh outputs had timestamp-paired GT**, with exact matches in the
  recorded examples. This is evidence of genuine fresh output, **not continuous
  freshness**. All-output median/P95 age was 150.6/239.4 ms in that run.
- Later display-load trials also produced frequent stale outputs; some sustained
  inference durations exceeded 150 ms. Changing CPU thread counts/window size did
  not establish a universally passing profile. No clock offset or stale-age check
  was hidden. Under load, continuous fresh DA3 remains a performance limitation.
- The strengthened real MAVSDK smoke check passed with `armed=false`, connected
  position/velocity, attitude and known **HOLD** mode. Native listener snapshots
  independently show DISARMED, Hold, finite changing position/velocity and
  advancing PX4 timestamps. Monitoring does not depend on a never-started flight
  runner for idle telemetry anymore.
- With the real monitor and Gazebo GUI active, the stationary native-GT probe
  recorded **37.09 ms P95 receipt→controller age**, **49.01 ms maximum steady poll
  gap**, and **22.92 ms P95 controller CPU duration**. These met the existing
  .5-second sensor and .3-second command budgets in that bounded run. Startup
  discovery took 2.10 seconds and was reported separately; an earlier probe's
  all-span 2-second gap was startup, not steady flight-loop behavior.
- That probe constructs no command adapter and dispatches nothing. It is not an
  Offboard timing/landing test or proof of safety under every recording workload.
- **No actual GT+shadow flight, motion, stopping distance or collision-free
  shadow-flight result is claimed.** The prepared X500 remains disarmed for the
  operator's manual start. Neural-driven flight remains unqualified.

Screenshots and compact verification evidence:
[evidence/shadow_demo_fix_2026-12-02](evidence/shadow_demo_fix_2026-12-02/).
Large/runtime logs remain under ignored `outputs/simulation/`.

## Logs and plots

The current shadow directory is recorded in
`outputs/simulation/demo/shadow_config.json`; each run gets a new UUID directory
under `outputs/simulation/demo/shadow_runs/`. It contains `identity.json`,
`camera.json`, `shadow.jsonl`, `status.json`, `fresh_monitor.png` and matching
snapshot metadata. `closed.json` is written only when that monitor exits.
Original sessions are preserved in `demo_history/` and prior shadow run folders.

Active actual flight logs are `outputs/simulation/demo/{clear,wall,stale}.json`,
with `flight.log`, the existing flight plot and one-way `active.json` during a
run. These are absent/idle before manual start; do not substitute hypothetical
commands for executed ones. Existing historical datasets and GT flight artifacts
were not overwritten.

```bash
SHADOW_DIR=$(python3 -c 'import json; print(json.load(open("outputs/simulation/demo/shadow_config.json"))["output"])')
outputs/simulation/model-env/bin/python -B -m tello_nav.simulation.shadow_plots \
  "$SHADOW_DIR/shadow.jsonl" --output "$SHADOW_DIR/comparison.png"
cat "$SHADOW_DIR/status.json"
outputs/simulation/model-env/bin/python -B -m unittest discover -s tests -v
```

Plots distinguish actual active and hypothetical controllers, retain their own
capture/observation times, show paired GT/DA3 distances, model latency and age,
speed/clearance when available, and disagreement markers. A stationary plot
explicitly says there are no active executed-flight commands.

## Implementation and remaining limits

Changes reuse `demo.py`, existing scripts and the GT runner. New small modules
are `shadow.py` (observer/UI), `shadow_telemetry.py` (read-only native telemetry),
`shadow_feed.py` (bounded one-way active feed), `shadow_world.py` (compatible
existing world instrumentation), `shadow_layout.py` (owned window layout),
`shadow_probe.py` and `shadow_plots.py`. `demo_monitor.sh` is the new stage command.
The original depth models, Reactive Controller and Tello adapter were not changed.

Regression verification: **199 tests: 196 passed, 3 optional live tests skipped**.
The shadow tests cover independent state/no transmission capability, freshness,
missing/invalid output, pairing, one-way feed bounds, readiness, native missing
values, compatible world geometry and optional headless layout. Real sensor,
pretrained inference, native telemetry and MAVSDK stationary checks are separate
integration evidence, not mocked flight success.

DA3's known obstacle misses and scale errors remain. The corridor changes visual
context, not model qualification. Intermittent fresh results are not a guarantee
of 150 ms performance during flight/recording. If load trips GT deadlines the
existing watchdog/supervisor must stop/land; this was not exercised in flight in
this task. Keep the original wall experiment available as the historical baseline.

## Camera-motion verification and cached-view fix

The inspected prepared corridor session had not started a flight (`flown=false`),
and the referenced old shadow run had already exited (`closed.json`; its last
status was about 24 minutes old). Stationary preflight views were therefore not
proof of frozen Gazebo sensors. The OakD RGB/depth sensors are on the non-static
X500 camera model through its fixed `CameraJoint`; they are not world cameras.

The monitor also selected the cached, timestamp-matched DA3 RGB/GT pair when a
prediction was fresh. `shadow.py` now always renders the newest RGB and current
GT pair in the LIVE panels, independently of inference completion. DA3 retains
its own capture timestamp and existing freshness rejection. Closed monitors now
publish `status=closed`, and prediction logs include RGB/prediction SHA-256 for
checking actual updates. No controller, model, attachment or safety threshold
was changed.

Real Gazebo/PX4 verification (not mocks):

- Independent native camera/pose recorder: 277 synchronized pairs, SIM timestamps
  15.200–38.800 s, RGB/depth timestamp difference 0.000 s.
- Actual simulator X500 x: -0.0244 to 1.3885 m; z: -0.0131 to 1.4262 m,
  including takeoff, forward flight and landing.
- 210 distinct RGB hashes, 196 distinct depth hashes. Maximum consecutive RGB
  mean absolute pixel difference 6.0956/255; GT depth difference 0.1690 m.
- 111 timestamp-matched fresh DA3 results during recording, 51 distinct input
  RGB hashes and 51 distinct depth prediction hashes; all read-only.
- Actual X11 monitor recorded for 110 s. Image-content crops (excluding captions)
  at 0 and 55 s changed: mean absolute 8-bit difference RGB 14.93, GT 58.05,
  DA3 73.80. Visual inspection confirmed the corridor door/walls move and enlarge.
- GT `clear` flight passed: controlled travel 1.0051 m, peak measured speed
  0.4656 m/s, minimum clearance 4.5066 m, no collisions or safety events,
  landing/disarm confirmed. The earlier diagnostic wall flight moved 3.4 m but
  ended on the existing timeout guard; it is not claimed as a passing wall run.
- Focused regression: 15 `test_shadow.py` tests passed.

Evidence is local/ignored under `outputs/simulation/camera_motion_verified/`:
`evidence.json`, `frames.json`, `clear.json`, `shadow.jsonl`, `live_monitor.mp4`,
`display_0s.png`, `display_55s.png`, `focused-tests.log`. The independent recorder
polled native simulator pose and paired RGB/depth, hashed raw arrays and computed
pixel differences; the recording captured the actual displayed X11 window.

Launch from the repository root. Stop/reset a previously flown session first:

```bash
./simulation/scripts/demo_stop.sh
./simulation/scripts/demo_prepare.sh --world corridor --rgb-width 640 --rgb-height 360 --rgb-fps 30
./simulation/scripts/demo_gui.sh
./simulation/scripts/demo_monitor.sh
# Enable screen recording. Only the next command starts a GT-driven flight:
./simulation/scripts/demo_start.sh --depth-source gazebo_gt --experiment wall --shadow da3
# Later, shut down this owned demo:
./simulation/scripts/demo_stop.sh
```

Allow takeoff/hover startup to complete (the existing 0.25x profile takes tens of
wall seconds); opening the GUI or monitor alone deliberately leaves the drone
on the ground. DA3 can still show the existing red stale-history banner when
inference misses its deadline; live RGB/GT panels continue updating. Neural
flight remains unqualified and is not armed by these commands.

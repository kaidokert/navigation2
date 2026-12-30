# Shared controller scenarios

`approach_atlas.json` is the canonical geometry input for native tests and the
robot repository's existing `drive_nav2.py` FollowPath runner. It is installed to
`share/nav2_mppi_controller/controller_test_fixtures/`. Consumers must record the
file's SHA-256 and the native revision; do not maintain another hand-copied atlas.

The geometry reduces the 2026-11-09 approach-robustness design atlas into analytic
straight and constant-curvature references, M8's complete F-R-F maneuver, box
obstacles, and independent robot starts. All coordinates needed to reproduce these
fixtures are in `approach_atlas.json`; no external artifact download is required.
It is not a replay of the office bags and does not establish a controller fix.

## Contract

- All positions are rear-axle positions, in metres in a fixed `map` frame; yaw is
  **body** heading in radians, including reverse segments.
- `path` is the immutable ordered reference. `starts` contains independent robot
  poses. Selecting an offset start never translates or replans the reference.
- `gears` has one `+1`/`-1` entry per path edge. A cusp is one shared pose, not a
  duplicated zero-length edge. `m8_full` is one 32-pose F–R–F path (cusps at
  indices 8 and 25), supplied to one FollowPath action.
- Mirror transforms `(x,y,yaw)` to `(x,-y,-yaw)` for reference, robot and boxes.
  Reverse adds pi to body yaw and negates gear, retaining spatial order. The
  asymmetric body footprint rotates: clearance must be checked again.
- Boxes are `[xmin,ymin,xmax,ymax,height]`. The native grid marks every cell whose
  interior intersects a box. Native tests use lethal cells without inflation;
  this is not a substitute for live costmap/sensor testing.
- The footprint is already padded. `limits` describes the design geometry and
  eventual acceptance limits; it must not silently override robot settings.
- References retain endpoints and curvature transitions at approximately 5 cm
  spacing. Pruning probes explicitly vary spacing and phase. Dense plotting
  polylines must never replace the reference supplied to the critics.

## Cases

| ID | Purpose |
| --- | --- |
| `curved_capture` | Nominal, inside and outside starts on a terminal right arc |
| `short_cusp_exit` | M8 final forward arc with nominal and heading-error starts |
| `early_lateral_capture` | Lateral error with enough longitudinal setup distance |
| `late_lateral_capture` | Diagnostic short-runway stress, without a feasibility claim |
| `wall_capture` | Capture beside a box, with clear/colliding footprint controls |
| `m8_full` | Full forward/reverse/forward reference, retaining state at cusps |
| `m6_cusp_recorded` | Recorded M6 F–R cusp reference (`gears = [+1..-1]`, cusp at index `7`) and post-cusp braking-coast starts (`k=306..327`, `elapsed_s=16.420..17.470 s`, `wall_s=1794709652.342..1794709653.393`) extracted from `20261114_fa_critic_v3/raw/arm2_candidate_a11_fa_critic/suite2_matrix/nav2_matrix_6_reverse_right_90_course/nav2_course_summary.json` (`episodes[0]`, Repeat 1) |
| `wp1_overlap_recorded` | Recorded WP1 corridor terminal reference (`3.0 m` corridor wall obstacle) and overlap-to-goal starts (`k=295..354`, `elapsed_s=15.885..18.835 s`, `wall_s=1794708831.319..1794708835.526`) extracted from `20261114_fa_critic_v3/raw/arm2_candidate_a11_fa_critic/suite1_office_wp1/office_wp1_course/nav2_course_summary.json` (`episodes[2]`, Repeat 3) |
| `m8_cusp_recorded` | Recorded M8 R–F cusp reference (`gears = [-1..+1]`, cusp at index `6`, where `nav2_course_summary.json` records the pre-cusp segment, cusp vertex, and terminal goal, and the post-cusp forward segment is sampled at `3.8 cm` spacing to the terminal goal) and post-cusp braking-coast starts (`k=130..153`, `elapsed_s=7.735..8.885 s`, `wall_s=1794709904.210..1794709905.360`) extracted from `20261114_fa_critic_v3/raw/arm2_candidate_a11_fa_critic/suite2_matrix/nav2_matrix_8_lateral_shift_right_course/nav2_course_summary.json` (`episodes[0]`, Repeat 1) |
| `pruning_<spacing>_<phase>` | Nine representations of a curved terminal reference |

## Native tests

Run the existing package tests:

```sh
colcon build --packages-select nav2_mppi_controller --cmake-args -DBUILD_TESTING=ON
colcon test --packages-select nav2_mppi_controller --ctest-args -R controller_scenario_tests
```

The existing `test/collision_regression` CMake build and Collision regression CI
also run this target. They compile the real critics, optimizer and PathHandler.
The standalone build needs an installed MPPI package's pluginlib metadata, but
binds the critics compiled from the source checkout explicitly; it does not score
through the installed critic library.

Tests cover geometry/sign contracts, actual PathAlign position/heading response,
hard obstacle rejection, sequential optimizer memory and production M8 path
handoffs. The optimizer uses a fixed balanced 64-row noise bank, three iterations,
41 x 50 ms horizon, and R_min=0.558 m. These are a small deterministic test profile,
not a claim to reproduce the robot's complete production configuration.

The broad PathAlign check requires positive scores and passes pruning probes
through the production PathHandler before scoring. The wall witness keeps every
rear-axle reference cell free while its footprint intersects the wall, so disabling
footprint checks cannot pass the test.

The sequential memory test compares carried state with deliberately erased tape/history.
The complete M8 test independently checks history rotation and tape sensitivity at
both handoffs (the comparison has identical history and only its tape erased).
With the test profile's default 1.5 cm handoff tolerance, transitions occur one
pose before the geometric cusps, at indices 7 and 24. Every active gear/endpoint,
the returned post-handoff reference and final pruning state are asserted.
Prescribed poses keep this a decision test: it does not predict a physical endpoint.
Characterization exercises can remain green while tracking remains poor. Closed-loop
qualification and any controller-default change require separate evidence.

# Recorded robot local costmaps

`mppi_se_corner_costmap.txt` and `mppi_gate_costmap.txt` are two robot local costmaps (150 x 150
at 0.02 m, track_unknown_space false) taken from `/controller_server/mppi_rejections` dumps of the
2026-12-29 office night, the dumps closest to the SE corner stall spot (2.47, -2.05) and the gate
(2.83, -1.63). Each `#` header names the source bag, log time and trigger. Used by
`clearance_field_tests` (lookup against brute force) and `control_timing_benchmark`.

Format, whitespace separated after the `#` lines: `size_x size_y`, `resolution origin_x origin_y`,
`pose_x pose_y pose_yaw`, `goal_x goal_y goal_yaw`, `n` and the `n` padded footprint vertices
(robot frame), `n` and `n` plan poses `x y yaw` (the transformed plan given to the optimizer),
then `size_y` rows (y = 0 first), each `size_x` costs as two-digit hex. Loader:
`test/utils/costmap_fixture.hpp`.

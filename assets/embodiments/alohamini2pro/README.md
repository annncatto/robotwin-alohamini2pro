# AlohaMini2Pro embodiment

The geometry and original URDF in this directory come from
`/home/anncatto/Downloads/alohamini2pro.zip`.

## Integration notes

- The archive's URDF used ROS package URLs that did not match the archive
  layout. All visual and collision meshes now use paths relative to
  `urdf/alohamini2pro.urdf`.
- The archive set the lift, arm, and gripper effort/velocity limits to zero,
  which makes simulation control and CuRobo motion generation degenerate.
  Conservative nonzero simulator limits were substituted; they are not
  hardware safety limits.
- RoboTwin controls six arm joints and one active gripper joint per side.
- CuRobo uses `root` as its base frame. The planar base joints are locked at
  zero and `vertical_move` is initialized and locked at 0.20 m so the home
  pose starts above RoboTwin's 0.74 m tabletop. Each per-arm configuration
  also locks the opposite arm at `homestate`.
- `collision_alohamini2pro.yml` is a conservative, hand-authored first-pass
  sphere model based on the supplied STL bounds. It is **not** a calibrated
  collision annotation. Validate and refine it with a robot-description
  editor before relying on collision-free planning near the chassis, table,
  the other arm, or people.
- The first-pass spheres currently report false self-collisions even at the
  home pose. `planner.self_collision_check` is therefore disabled only in the
  AlohaMini2Pro CuRobo configs. World/table collision checks remain enabled.
  Re-enable self-collision only after the sphere model and ignore pairs have
  been calibrated across the full workspace.
- The wrist cameras use convex box collision envelopes measured from the STL
  bounds. They must remain physical obstacles: removing their collision shape
  lets a trajectory visually pass through an object and hides a trajectory
  that would be unsafe on the real robot. CuRobo also includes a conservative
  30 mm sphere for each camera.
- The articulation qpos is initialized directly at the configured open
  gripper value before the first physics or render step. This avoids starting
  the rotating jaws at the URDF default of 0 rad, where their meshes overlap.
- `beat_block_hammer` applies the configured short-arm workspace offset and
  wider center exclusion. Motion planning completes for seed 0, but the
  rotating-jaw grasp still needs final physical calibration: the current
  setup does not reliably retain the 1 g hammer through the lift. Do not use
  this task for dataset generation until `check_success()` passes across a
  seed set.

## Required calibration before dataset collection

1. Run `python script/update_embodiment_config_path.py` from the repository
   root to generate `curobo_left.yml` and `curobo_right.yml` from the
   `_tmp.yml` templates.
2. Load the independent `demo_alohamini2pro` task configuration and first
   verify URDF loading, home pose, gripper direction/range, and camera views.
3. Re-check the calibrated `delta_matrix`, `global_trans_matrix`, and
   `gripper_center_offset` when replacing the supplied URDF or jaw meshes.
4. Calibrate `robot_pose`, `gripper_bias`, `gripper_scale`, and `homestate`
   against each task geometry and require physical grasp success, not only a
   successful motion plan.
5. Visualize every CuRobo collision sphere and test self/world collision
   behavior throughout the reachable workspace.
6. Inspect task-specific grasp approaches with the wrist-camera envelope
   visible. The grasp target object is intentionally not a normal CuRobo world
   obstacle, so a successful path plan alone does not prove camera clearance.

The mobile base and lift axis are intentionally fixed for RoboTwin's current
tabletop manipulation controller. Enabling either requires extending the
planner/action interface rather than merely removing the CuRobo locks.

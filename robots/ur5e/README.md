# robots/ur5e: the Universal Robots UR5e

The robot behind its RAK runs (Fig. 6; `experiments/robots/README.md` runs them): its arm (`robot.yaml`, from its URDF), its simulator image (`docker/`: `docker/run.bash build | up NAME | exec NAME -- CMD | down NAME | run -- CMD`) and its set-up picture (`setup.png`).

This is the same RAK experiment as the paper's TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`), on the Universal Robots UR5e. The arm has six joints,
so, as on TIAGo, the task is the full pose: a reach succeeds within 5° and 5% of the arm's reach of the goal. The settings
are the same:
- the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, 8 NEST threads;
- the arm's 30 test pairs (checked in Gazebo, below), the same placement, warm-up, tick, settle rule and 25 s limit.

The simulator is Gazebo 11 on ROS Noetic, in lock step with the 50 ms tick, as for TIAGo. The rest of the repository is
used unchanged.

## Where the robot comes from

- **Arm:** from the URDF that `ur_description` generates (`urdf/ur5e.xacro`), `base_link` to `tool0`. The chain was checked against that URDF, regenerated in the image: equal to 1e-7 at 25 random poses (the URDF writes π/2 as 1.570796327).
- **Joint limits narrowed:** the URDF allows two full turns (±2π) on every joint but the elbow. Here each is limited to one turn (±π), as the elbow is, so every angle has one place on its joint ring. The test pairs keep to that range.
- **Simulation:** a copy of `ur_gazebo`'s `ur5e_bringup.launch` (`docker/ur5e_gazebo.launch`), headless, with three changes:
  - **On a pedestal:** the base is raised to 0.9 m (`ur5e_pedestal.xacro`, with a visual-only pedestal, `pedestal.sdf`), because 14 of the 30 start poses go below the base.
  - **Position controller:** the package's `pos_joint_traj_controller` (position interface). Its default effort controller tracked 0.06 rad off, with the wrists swinging, so the arm never settled at a start pose.
  - **Self-collision off,** as on the other arms. With it on, the arm caught on itself between poses and Gazebo's physics then wound its joints several turns past their limits.
- **Test pairs (`pairs.py`, `pairs.json`):** drawn as for every arm (`benchmark.targets.pose_pairs`, the test seed), then checked once in Gazebo. In order, the arm is placed at each candidate's start and then its goal pose. A candidate is kept when both placements end within 0.05 rad of every joint, and the first 30 kept are the test pairs. All of the first 30 candidates were kept, so they are the arm's usual 30 test pairs. Every reach row records its `candidate` number.
- **Image:** this repo's model image (ROS Noetic, Gazebo 11, NEST) plus `ros-noetic-ur-gazebo` and `ros-noetic-ur-description`. The model image's ROS apt key had expired, so the Dockerfile installs the current one first.

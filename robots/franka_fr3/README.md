# robots/franka_fr3: the Franka Research 3

The robot behind its RAK runs (Fig. 6; `experiments/robots/README.md` runs them): its arm (`robot.yaml`, from its URDF), its simulator image (`docker/`: `docker/run.bash build | up NAME | exec NAME -- CMD | down NAME | run -- CMD`) and its set-up picture (`setup.png`).

This is the same RAK experiment as the paper's TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`), on the Franka Research 3. The arm has seven joints,
so, as on TIAGo, the task is the full pose: a reach succeeds within 5° and 5% of the arm's reach of the goal. The settings
are the same:
- the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, 8 NEST threads;
- the arm's 30 test pairs, the same placement, warm-up, tick, settle rule and 25 s limit.

The simulator is Gazebo 11 on ROS Noetic, in lock step with the 50 ms tick, as for TIAGo. The rest of the repository is
used unchanged.

## Where the robot comes from

- **Arm:** from the URDF that `franka_description` 0.10.1 generates (`robots/fr3/fr3.urdf.xacro hand:=false`). It ends at the flange, `fr3_link8`. The chain was checked against that URDF, regenerated in the image: equal to 1e-9 at 25 random poses, with the same limits.
- **Simulation:** `franka_gazebo` 0.10.1. Its released `panda.launch` does not launch the FR3, so `docker/fr3_gazebo.launch` is that file with the FR3 description, no gripper and headless. It starts the package's own `effort_joint_trajectory_controller`, with Franka's gains untouched.
- **Image:** this repo's model image (ROS Noetic, Gazebo 11, NEST) plus `ros-noetic-franka-gazebo` and `ros-noetic-franka-description`. The model image's ROS apt key had expired, so the Dockerfile installs the current one first.

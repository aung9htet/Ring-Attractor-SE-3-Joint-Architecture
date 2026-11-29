# robots: every robot the controllers are measured on

One folder per robot. Every controller (the RAK model and the baselines) finds its arms through this folder.

| Folder | Robot | Arms (chain names) | Simulator | Image |
| --- | --- | --- | --- | --- |
| `tiago/` | PAL Robotics TIAGo | `tiago_1_dof` … `tiago_7_dof` (its first n joints) | Gazebo 11, ROS Noetic (`gazebo/ring_ik.world`) | the model image (`docker/run.bash gazebo`) |
| `generic/` | a synthetic arm (joints about x, y, z, …, 0.2 m apart) | `generic_1_dof` … `generic_7_dof` | the kinematic arm only | — |
| `franka_fr3/` | Franka Research 3 | `franka_fr3_7_dof` | Gazebo 11, ROS Noetic | `docker/` |
| `ur5e/` | Universal Robots UR5e | `ur5e_6_dof` | Gazebo 11, ROS Noetic | `docker/` |
| `kangaroo/` | PAL Kangaroo | `kangaroo_left_4_dof`, `kangaroo_right_4_dof` | MuJoCo, ROS 2 Humble | `docker/` |

## `robot.yaml`

The robot's arms, from its URDF. For each arm:
- a fixed `base` frame;
- per joint: its origin (`xyz`, `rpy`), `axis` and axis `sign`, its limits, velocity limit and whether it is `circular`;
- the fixed `tool` frames after the last joint;
- `snap`: the URDF writes π/2 and π rounded, so entries this close to 0 or ±1 are set to them;
- `dofs`: the chains it gives, `<arm>_<n>_dof` (its first n joints, ending at the next joint's origin);
- `legacy`: the names the paper's stored results use (`tiago7`), registered too.

It also names the simulator (and, for a Gazebo arm, its trajectory controller's `command_topic`).
`robots/__init__.py` builds every chain from these files, with the same operations in the same order as the paper's
runs, so the chains are the same to the last bit. `register()` adds them to the shared table
(`benchmark.geometry.chains.get_chain`).

## Adding a robot

1. `robots/<robot>/robot.yaml`: copy one and fill in the arm from the robot's URDF.
2. If it needs its own simulator image: `robots/<robot>/docker/` (copy `franka_fr3/docker/` for a Gazebo arm).
3. `rak_robot_config/<robot>_<n>_dof/config.yaml`, then train and verify it (`rak_robot_config/README.md`).
4. For Fig. 6-style runs: add it to `experiments/robots/experiment.yaml`.

A Gazebo (ROS Noetic) arm needs no code: `benchmark/plants/gazebo_arm.py` drives it with the joint names and
`command_topic` of its `robot.yaml`. A robot on another kind of simulator needs one plant in `benchmark/plants/`.

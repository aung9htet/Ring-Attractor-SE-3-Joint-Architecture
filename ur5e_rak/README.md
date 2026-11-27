# ur5e_rak: the RAK model on the Universal Robots UR5e (Fig. 6)

This is the same RAK experiment as the paper's TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`), on the Universal Robots UR5e. The arm has six joints,
so, as on TIAGo, the task is the full pose: a reach succeeds within 5° and 5% of the arm's reach of the goal. The settings
are the same:
- the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, 8 NEST threads;
- the arm's 30 test pairs, the same placement, warm-up, tick, settle rule and 25 s limit.

The simulator is Gazebo 11 on ROS Noetic, in lock step with the 50 ms tick, as for TIAGo. The rest of the repository is
used unchanged.

## Where the robot comes from

- **Arm:** from the URDF that `ur_description` generates (`urdf/ur5e.xacro`), `base_link` to `tool0`. `tests/test_chains.py` regenerates the URDF in the image and checks that the chain equals it (1e-7 at 25 random poses; the URDF writes π/2 as 1.570796327).
- **Joint limits narrowed:** the URDF allows two full turns (±2π) on every joint but the elbow. Here each is limited to one turn (±π), as the elbow is, so every angle has one place on its joint ring. The test pairs keep to that range.
- **Simulation:** `ur_gazebo`'s own `ur5e_bringup.launch`, headless. It starts the package's `eff_joint_traj_controller`, with Universal Robots' gains untouched.
- **Image:** this repo's model image (ROS Noetic, Gazebo 11, NEST) plus `ros-noetic-ur-gazebo` and `ros-noetic-ur-description`. The model image's ROS apt key had expired, so the Dockerfile installs the current one first.

## Layout

```
ur5e_rak/
  chains.py, __init__.py   the arm (chain "ur5e"); importing ur5e_rak registers it
  link.py, robot.py        this repo's Gazebo link and robot (lock step, follow, reset) with the robot's joints and controller
  run.py, __main__.py      python -m ur5e_rak reach | status
  run_all.bash             the run, then Fig. 6, in one command
  docker/                  Dockerfile, image.env, run.bash (build | up | exec | down | run)
  tests/                   unittest
  results/<plant>.json     the run, written after every reach (created by the run)
  logs/                    run_all.bash's logs (not committed)
```

## Build, test, run

```bash
ur5e_rak/docker/run.bash build                                         # once (a few minutes)
ur5e_rak/docker/run.bash run -- 'python3 -B -m unittest discover -s ur5e_rak/tests -t .'
nohup ur5e_rak/run_all.bash > /dev/null 2>&1 &                         # the 30 reaches, then Fig. 6
python3 -m ur5e_rak status --watch 60                                  # done / running / stopped / waiting, time left
tail -f ur5e_rak/logs/*.log                                            # one line per reach
```

`SHARDS=2 ur5e_rak/run_all.bash` splits the 30 targets over two Gazebos. By hand:

```bash
ur5e_rak/docker/run.bash up ur5e
ur5e_rak/docker/run.bash exec ur5e -- 'python3 -B -m ur5e_rak reach'   # --pairs, --shard i/n, --threads, --max-minutes
ur5e_rak/docker/run.bash down ur5e
```

The set-up picture of Fig. 6a, from a camera added to Gazebo (rendered through the desktop's GPU):

```bash
ur5e_rak/docker/run.bash up ur5e --gpu
ur5e_rak/docker/run.bash exec ur5e -- 'python3 -B -m ur5e_rak capture'     # -> robot_comparison/setups/ur5e.png
ur5e_rak/docker/run.bash down ur5e
```

`--plant light` runs the kinematic plant with no simulator. Fig. 6 is drawn by `python -m robot_comparison figure`.

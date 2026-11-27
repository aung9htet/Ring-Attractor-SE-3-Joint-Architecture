# franka_rak: the RAK model on the Franka Research 3 (Fig. 6)

This is the same RAK experiment as the paper's TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`), on the Franka Research 3. The arm has seven joints,
so, as on TIAGo, the task is the full pose: a reach succeeds within 5° and 5% of the arm's reach of the goal. The settings
are the same:
- the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, 8 NEST threads;
- the arm's 30 test pairs, the same placement, warm-up, tick, settle rule and 25 s limit.

The simulator is Gazebo 11 on ROS Noetic, in lock step with the 50 ms tick, as for TIAGo. The rest of the repository is
used unchanged.

## Where the robot comes from

- **Arm:** from the URDF that `franka_description` 0.10.1 generates (`robots/fr3/fr3.urdf.xacro hand:=false`). It ends at the flange, `fr3_link8`. `tests/test_chains.py` regenerates the URDF in the image and checks that the chain equals it (1e-9 at 25 random poses) and that the limits match.
- **Simulation:** `franka_gazebo` 0.10.1. Its released `panda.launch` does not launch the FR3, so `docker/fr3_gazebo.launch` is that file with the FR3 description, no gripper and headless. It starts the package's own `effort_joint_trajectory_controller`, with Franka's gains untouched.
- **Image:** this repo's model image (ROS Noetic, Gazebo 11, NEST) plus `ros-noetic-franka-gazebo` and `ros-noetic-franka-description`. The model image's ROS apt key had expired, so the Dockerfile installs the current one first.

## Layout

```
franka_rak/
  chains.py, __init__.py   the arm (chain "fr3"); importing franka_rak registers it
  link.py, robot.py        this repo's Gazebo link and robot (lock step, follow, reset) with the robot's joints and controller
  run.py, __main__.py      python -m franka_rak reach | status
  run_all.bash             the run, then Fig. 6, in one command
  docker/                  Dockerfile, fr3_gazebo.launch, image.env, run.bash (build | up | exec | down | run)
  tests/                   unittest
  results/<plant>.json     the run, written after every reach (created by the run)
  logs/                    run_all.bash's logs (not committed)
```

## Build, test, run

```bash
franka_rak/docker/run.bash build                                         # once (a few minutes)
franka_rak/docker/run.bash run -- 'python3 -B -m unittest discover -s franka_rak/tests -t .'
nohup franka_rak/run_all.bash > /dev/null 2>&1 &                         # the 30 reaches, then Fig. 6
python3 -m franka_rak status --watch 60                                  # done / running / stopped / waiting, time left
tail -f franka_rak/logs/*.log                                            # one line per reach
```

`SHARDS=2 franka_rak/run_all.bash` splits the 30 targets over two Gazebos. By hand:

```bash
franka_rak/docker/run.bash up fr3
franka_rak/docker/run.bash exec fr3 -- 'python3 -B -m franka_rak reach'   # --pairs, --shard i/n, --threads, --max-minutes
franka_rak/docker/run.bash down fr3
```

The set-up picture of Fig. 6a, from a camera added to Gazebo (rendered through the desktop's GPU):

```bash
franka_rak/docker/run.bash up fr3 --gpu
franka_rak/docker/run.bash exec fr3 -- 'python3 -B -m franka_rak capture'     # -> robot_comparison/setups/franka.png
franka_rak/docker/run.bash down fr3
```

`--plant light` runs the kinematic plant with no simulator. Fig. 6 is drawn by `python -m robot_comparison figure`.

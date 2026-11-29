# experiments/robots: the same RAK experiment on more robots (Fig. 6a, b)

Each robot runs the same RAK experiment as the TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`): the plain RAK model, kernel seed 1, κ = 1, 8 NEST
threads; the arm's 30 test pairs, the same placement, tick, settle rule and 25 s limit. Only the robot changes: its arm
(`robots/<robot>/robot.yaml`), its simulator (`benchmark/plants/`) and its network (`rak_robot_config/`).

| Robot | Network | Joints, task | Simulator (image) | Results |
| --- | --- | --- | --- | --- |
| Franka Research 3 | `franka_fr3_7_dof` | 7, pose | Gazebo 11, ROS Noetic (`robots/franka_fr3/docker/`) | `results/robots/franka_fr3/gazebo.json` |
| Universal Robots UR5e | `ur5e_6_dof` | 6, pose | Gazebo 11, ROS Noetic (`robots/ur5e/docker/`) | `results/robots/ur5e/gazebo.json` |
| PAL Kangaroo, left arm | `kangaroo_left_4_dof` | 4, pose | MuJoCo, ROS 2 Humble (`robots/kangaroo/docker/`) | `results/robots/kangaroo/mujoco_left_shard*of3.json` |

`experiment.yaml` lists them; `run.py` is the one runner; each robot's facts (where its arm and simulator come from)
are in `robots/<robot>/README.md`.

## Run

```bash
nohup experiments/robots/run.bash franka_fr3 > /dev/null 2>&1 &     # ~2-3 h (SHARDS=2: over two Gazebos)
nohup experiments/robots/run.bash ur5e > /dev/null 2>&1 &           # ~1-3 h
nohup experiments/robots/run.bash kangaroo > /dev/null 2>&1 &       # ~1-2 h (3 MuJoCos per arm; ARMS=left: one arm)
python3 -m experiments.robots status --watch 60                       # one line per run: done / running / stopped / waiting
tail -f experiments/robots/logs/*.log                                 # one line per reach
```

Each script builds the robot's image the first time, trains the robot's network if `trained/` is missing, starts its
simulators, runs, stops them and redraws Fig. 6. Every run resumes where it stopped. Each simulator uses several cores:
run the robots one after another unless the machine is idle. One robot by hand:

```bash
robots/franka_fr3/docker/run.bash up fr3
robots/franka_fr3/docker/run.bash exec fr3 -- 'python3 -B -m experiments.robots reach --robot franka_fr3'
robots/franka_fr3/docker/run.bash down fr3
```

`--plant light` runs the same reaches on the kinematic arm (no simulator). The UR5e's 30 test pairs were checked in
Gazebo once (`python3 -B -m experiments.robots pairs --robot ur5e`, beside its Gazebo: `robots/ur5e/pairs.json`).

## The set-up pictures (Fig. 6a)

Each is one frame of the robot at the start of its test pair 0, seen from its front side: `robots/<robot>/setup.png`.
They are pictures, not results. For TIAGo, Franka and UR5e a camera is added to the running Gazebo, aimed at the middle
of the robot and placed so the whole robot fits (`capture.py`); Kangaroo's MuJoCo model is rendered off-screen.

| Picture | View | Command |
| --- | --- | --- |
| `robots/tiago/setup.png` | front, 30° toward the arm | `docker/run.bash gazebo up tiago --gpu`; `docker/run.bash gazebo exec tiago -- 'python3 -B -m experiments.robots capture --robot tiago'`; `down tiago` |
| `robots/kangaroo/setup.png` | front, 30° to its left, 12° above | `robots/kangaroo/docker/run.bash run -- 'python3 -B -m experiments.robots capture --robot kangaroo'` |
| `robots/franka_fr3/setup.png` | as Kangaroo | `robots/franka_fr3/docker/run.bash up fr3 --gpu`; `… exec fr3 -- 'python3 -B -m experiments.robots capture --robot franka_fr3'`; `down fr3` |
| `robots/ur5e/setup.png` | as Kangaroo | the same with `robots/ur5e/docker/run.bash` and `--robot ur5e` |

## The figure

`python3 -B -m analysis figure fig6` (analysis/README.md): a, the pictures; b, every robot's 30 reaches (final position
and orientation error, the success limits, targets reached); c and d, energy and latency (experiments/energy/). The
panel data is `analysis/source_data/plotexports/fig6b_reaches.csv`.

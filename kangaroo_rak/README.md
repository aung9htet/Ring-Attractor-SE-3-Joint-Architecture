# kangaroo_rak: the RAK model on PAL's Kangaroo (Fig. 6)

The RAK model of this repository reaching with the two arms of PAL's Kangaroo in MuJoCo, to compare robots: the same
experiment as the paper's TIAGo reaches in Gazebo, on a second robot.
MuJoCo is run through ROS 2 Humble, in lock step with the 50 ms control tick. The rest of the repository is used
unchanged; this folder only adds the robot and its runs.

- **Same task as the paper's TIAGo reaches:** each arm's 30 reported test pairs, placement at each pair's start, the travelling written goal, the 50 ms tick, the settle rule and the 25 s limit.
- **Position only:** Kangaroo's official arms have four joints, so the task is the position alone (as for TIAGo 4-DoF). A reach succeeds within 5% of the arm's reach of the goal.
- **No new calibration:** the RAK model's calibrations do not depend on the arm, so it runs as it is.
- **The same RAK experiment as on TIAGo in Gazebo** (`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`): the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, the default task settings, 8 NEST threads, and the same warm-up and placement. Only the arm and the simulator change.

## Where it comes from

The robot side is ported from the SO-3 repo's Kangaroo migration by Samiulhaq Chardiwall (`origin/kangaroo-migration`,
commit 39a3ad9). That work tested the arm numbers against PAL's URDF and measured the plant in lock step.

| Here | SO-3 source (sha256 of the source file) |
| --- | --- |
| `chains.py` (arm numbers verbatim, as this repo's `Joint`/`Chain`) | `ring_so3/chains.py` (`4bbb8d33…11b4`) |
| `link.py` (unchanged in behaviour; adds `physics_step_s`, drops the Gazebo-only base and camera calls) | `ring_so3/kangaroo/link.py` (`5f5a739f…552f`) |
| `robot.py` (this repo's `GazeboRobot` loop over that link) | `KangarooRobot` in `ring_so3/robots.py` |
| `docker/Dockerfile` | `docker/kangaroo/Dockerfile` (`6f5f20dc…b928`) |
| `docker/kangaroo_sim.launch.py` (unchanged) | `docker/kangaroo/kangaroo_sim.launch.py` (`f0d020a1…3436`) |
| `docker/run.bash` | the `kangaroo` mode of `docker/run.bash` |

The ported arms give the same frames as SO-3's code, with a largest difference of 0 over 400 random poses.
`tests/test_chains.py` checks them against the URDF in the image.

## Layout

```
kangaroo_rak/
  chains.py, __init__.py   the two arms; importing kangaroo_rak registers them (kangaroo_left4, kangaroo_right4)
  link.py, robot.py        ROS 2 lock-step link to MuJoCo; the arm as the closed loop's robot
  run.py, __main__.py      python -m kangaroo_rak reach | status | figure
  figure.py                Fig. 6
  run_all.bash             every run, then the figure, in one command
  docker/                  the Kangaroo image (ROS 2 Humble, MuJoCo, PAL kangaroo-simulation, NEST 41892a5, Python 3.10)
  tests/                   unittest
  results/<plant>_<arm>.json    one file per run, written after every reach (created by the runs)
  figures/                 fig6_kangaroo.{pdf,svg,png}, fig6a_reaches.csv (created by "figure")
  logs/                    run_all.bash's logs (not committed)
```

## Build and test

```bash
kangaroo_rak/docker/run.bash build                                            # once, ~15 min (NEST is compiled)
kangaroo_rak/docker/run.bash run -- 'python3 -B -m unittest discover -s kangaroo_rak/tests -t .'
```

## Run everything (about 1–2 h on this machine)

```bash
nohup kangaroo_rak/run_all.bash > /dev/null 2>&1 &
python3 -m kangaroo_rak status --watch 60     # one line per run: done / running / stopped / waiting, reached, time left
tail -f kangaroo_rak/logs/*.log               # one line per reach, with a progress bar
```

It needs a desktop session, because MuJoCo opens a window per simulation. It runs the RAK model on the left and the
right arm side by side, each with its own MuJoCo, then draws Fig. 6. Run it again after a
stop and every run goes on where it stopped. Only one copy runs at a time.

## One run at a time

```bash
kangaroo_rak/docker/run.bash up k1
kangaroo_rak/docker/run.bash exec k1 -- 'python3 -B -m kangaroo_rak reach --arm left'
kangaroo_rak/docker/run.bash down k1
```

Options:
- `--arm left|right`, `--pairs 30`, `--shard i/n`, `--threads 8`, `--max-minutes M`.
- `--plant light` uses the kinematic plant, with no simulator, e.g. `kangaroo_rak/docker/run.bash run -- 'python3 -B -m kangaroo_rak reach --arm left --plant light'`.

## Fig. 6

```bash
kangaroo_rak/docker/run.bash run -- 'python3 -B -m kangaroo_rak figure'
```

- **a:** the RAK model on two robots: TIAGo 7-DoF in Gazebo (the paper's run, read from `results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`) and Kangaroo's left and right arms in MuJoCo. Final hand-to-goal distance per reach (dots), median with interquartile whiskers, each robot's success limit (5% of its reach, dotted), and targets reached (numbers on top). TIAGo is asked for the full pose (7 joints), Kangaroo for the position (4 joints). Runs not finished are drawn as "not run yet".
- **b–d:** energy efficiency, placeholders to be filled later.

## Notes

- **Not bit-reproducible:** lock-step runs depend slightly on wall time, because command delivery is not simulated time (SO-3's finding). Each run file records the robot's stale and missed joint-state counts.
- **PAL's apt packages are not pinned** in the Dockerfile; the base image and NEST are.
- **MuJoCo is left running:** a run that stops leaves it unpaused (`Ros2Link.close` runs in `finally`).

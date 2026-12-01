# benchmark: what every controller is measured on

The task, the arms' closed loop, the plants (`plants/`: the kinematic arm; TIAGo, Franka Research 3 and UR5e in Gazebo;
Kangaroo in MuJoCo), the shared runner (`runner.py`), the results files, statistics, progress bars, status and the
comparison. It imports no model. `python3 -m benchmark status | compare | rescore`.

## The reaching task

Every controller is measured on the same task (`benchmark/task.py`, `benchmark/closed_loop.py`):

* **Arms.** *TIAGo arm, 7 DoF* (`tiago7`): the arm of PAL Robotics' TIAGo, from the shoulder (`arm_1`) to the tool flange
  (`arm_tool_link`), with the joint limits of its robot description. *TIAGo arm, 4 DoF* (`tiago4`): its first four joints
  (shoulder and elbow), asked for position only. *Synthetic arm, 2–7 DoF* (`generic2`…`generic7`): 0.2 m links, joint axes
  alternating x, y, z, no joint limits. Every joint is revolute (one degree of freedom).
* **Plants.** The *kinematic plant* (`light`): every joint moves toward its target as if to arrive after 1/κ (κ = 1 s⁻¹),
  no dynamics. *Gazebo*: the TIAGo arm with its trajectory controller and physics, advanced in lock step with the
  controller, 50 ms per tick.
* **Pairs.** 30 start–goal pairs per arm from `TEST_SEED` (`benchmark/targets.py`): each goal is the pose of
  another joint configuration within 0.8 rad of the start joint by joint, so every goal can be reached.
* **The written goal.** The goal a controller is given travels toward the final goal at 1 rad/s (lift, pitch, yaw) and
  0.3 reach/s (position), the same for every controller.
* **Step limits.** A joint may be told to move at most 8 *steps* per tick; a step is 1/200 of its range on a circular
  joint, 1/140 on a bounded one (`benchmark/limits.py`); a step toward a limit fades over the last 5 steps.
* **Errors.** Position error is the Euclidean distance from the hand to the goal; orientation error is the angle of the
  one rotation that turns the hand onto the goal (combining lift, pitch and yaw).
* **End and success.** A trial ends when the written goal has arrived and the hand moved less than 0.5° and 0.4% of
  reach in 2 s, or at 25 s. It counts as **reached** when, at its last sample, orientation is within 5° and position
  within 5% of reach (40.3 mm on the 7-DoF TIAGo arm), only what the task asks. The tolerances only judge a trial;
  no controller and no trial ending reads them.
* **Re-scoring.** Most stored runs were made when the position tolerance was 4% of reach, and were scored again at 5%
  without running them again (`python3 -B -m benchmark rescore`, then
  `python3 -B -m experiments.rak benchmark twins` for the exact-loop twins and the joint-loss reachability
  check, `benchmark screening` and `benchmark joint_map` run again, and every summary recomputed). Reached is decided from the stored final errors, exactly; the time from which the hand
  stays in tolerance is read from the stored time course (one sample every 0.2 s), so it can be up to 0.2 s late.
  Each re-scored run file says so under `scoring`.
* **Comparing a new run with a stored one.** A new run takes its time to reach from every 50 ms tick, a re-scored run from
  the samples saved every 0.2 s. Score a new reaching run in the same way before comparing times, then recompute the summary:
  `python3 -B -m benchmark rescore MODEL/BENCHMARK` (it leaves files that already have `scoring`), then
  `python3 -B -m experiments.rak summarise BENCHMARK`. All the reaching runs compared in Figs. 3 and 4 are scored this way.

## Result files

```
results/<model>/<benchmark>/<run>.json     every trial of one run, written after every trial
results/<model>/<benchmark>/summary.json   computed from the run files of that folder only
results/<model>/training/                  the learned baselines' data, model and training record
results/comparison/<benchmark>.json        every model side by side (python -m benchmark compare)
```

A run file is named `<arm>[_<task>][_kappa<κ>][_seed<s>][_<variant>][_<condition>][_shard<i>of<n>]`, each part only when it
is not the default: the task only when not pose, κ only when not 1, the seed only for controllers with something random
in them (the RAK model's NEST kernel seed; the learned baselines' seed), the variant (`predictive_encoding`, `observer`),
the condition (`push`, `noise`, `lock`, `motor`, `allocation`, `intact`, `loss0.1_all_l1`, …) and the shard
only when a run was split. Examples: `reach_kinematic/tiago7_seed2_predictive_encoding.json`,
`reach_gain/tiago7_kappa1.5_seed1.json`, `joint_loss/tiago7_seed3_motor.json`, `dls_ik/reach_gazebo/tiago7.json`.

A reaching run file holds `run` (what was run), `design` (the whole task record), `controller` (what it reads, is given
and learns; baselines), `rows` (one per trial: start and final errors, reached, time to reach, path ratio, final joint
angles, and time courses every 4th tick) and wall and simulated times. Floats are rounded to 5 decimals in run files and
6 in summaries; NaN is written as null.

## Watching runs

Every run shows a progress bar on stderr (count, targets reached, the running trial's time and errors, an ETA); it
redraws in place in a terminal and prints one line per trial when redirected. `REACHING_PROGRESS=bar|lines|off` overrides.
To see every run of every model at once, on the host (standard library only):

```bash
python3 -m benchmark status --watch 60
python3 -m benchmark status joint_loss dls_ik/reach_gazebo
```

A run file not written for much longer than a trial (about 8 min for the RAK model on the 7-DoF TIAGo arm) means its
run has stopped; the same command resumes it. In the background with a log:

```bash
nohup docker/run.bash nest -- 'python3 -B -m experiments.rak benchmark joint_loss --condition lock' > lock.log 2>&1 &
```

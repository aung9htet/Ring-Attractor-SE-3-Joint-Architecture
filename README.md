# Ring-attractor kinematics: pose reaching in spiking neurons, and the baselines it is compared with

This repository holds a spiking neural network that takes a robot arm's hand to a goal **pose** (position and
orientation together), the controllers it is compared with, the shared benchmark they are all measured on, and every
result. Everything runs in Docker; every result (in `results/` and in each experiment folder's `results/`) can be
produced again with the commands below, and every figure redrawn from them.

**The models**, one package each:

| Package | Model | What it is |
|---|---|---|
| `ring_attractor_kinematics/` | **RAK model** (ring-attractor kinematics) | The spiking network (NEST, leaky integrate-and-fire neurons). Joint angles live as bumps on ring attractors; hand position as packets on three 2-D attractor sheets; populations compose the hand's pose from the joints and compare it with the goal; a *cascade*, inspired by cyclic coordinate descent, hands the remaining error down the arm joint by joint (below). Variants: the default (the turn is read from the hand's late decoded matrix), *predictive encoding* (joint angles written ahead by the commanded velocity) and *observer* (a two-chart orientation observer). |
| `dls_ik/` | **DLS IK** | Standard inverse kinematics by damped least squares: every tick, the smallest joint step that makes the remaining turn and move, from the measured joint angles and the true geometry. Reactive, exact, no neurons, no internal model. |
| `ccd_ik/` | **CCD IK** (Wang & Chen 1991; Kenwright 2012) | Standard inverse kinematics by cyclic coordinate descent: every tick, from the measured joint angles, each joint in turn from the wrist to the base is turned by the closed-form angle that brings the hand closest to the goal, with the hand's pose recomputed after every joint, until the hand is at the goal; the arm then steps toward that solution. Reactive, exact, no neurons, no internal model. |
| `mpc_nn_dynamics/` | **NN dynamics + MPC** (Nagabandi et al., ICRA 2018) | A neural-network model of how the arm responds to joint steps, learned from data, with model-predictive control by random shooting. |
| `pets/` | **PETS** (Chua et al., NeurIPS 2018) | An ensemble of probabilistic neural-network models of the arm's response, learned from data, with model-predictive control by the cross-entropy method over trajectories sampled from the ensemble. |
| `jacobian_transpose_ik/` | Jacobian transpose | The gradient of the task error; used only as an exact-loop reference beside the RAK model's trials and in the simulator (no benchmark of its own). |

Shared by all: `reaching_benchmark/` (the task, the arms, the plants, the closed loop, the runner, the results files,
statistics, progress bars, status and comparison) and, for the two learned models, `learned_dynamics/`.

**What "cascade" means, and how it relates to CCD.** The RAK model decides how far each joint moves with a *cascade*:
every 50 ms it goes through the joints from base to wrist; joint 1 takes the part of the remaining hand error (turn and
offset) that its own axis can make, capped at its step limit; that part is subtracted from the error; joint 2 takes its
share of what joint 1 left; and so on to the wrist. Spiking populations compute this. The idea comes from cyclic
coordinate descent (CCD), the classical inverse-kinematics method that also moves one joint at a time, each correcting
what the others left. The cascade is a linearised, single-sweep form of it run continuously in closed loop: each joint's
share comes from its first-order effect (axis and lever) rather than an exact rotation with the pose recomputed, one sweep
is made per tick rather than sweeps to convergence, every joint moves at once while the loop keeps running, and the sweep
goes from base to wrist. Standard CCD IK (`ccd_ik/`) is therefore one of the baselines. The exact cascade without neurons
(`ring_attractor_kinematics/rules/cascade_rule.py`) is kept as the RAK model's exact-loop twin of every trial, not as a
benchmark of its own.

## Contents

1. [Reproducing every experiment](#reproducing-every-experiment) (every figure's runs, where they live, and the order)
2. [Layout](#layout)
3. [Install](#install)
4. [The reaching task](#the-reaching-task) (what every controller is measured on)
5. [Results: how each one was produced](#results-how-each-one-was-produced) (the RAK model on TIAGo, Figs. 2–5)
6. [Figures and analysis](#figures-and-analysis) (Figs. 1–5 from `results/`; details in `analysis/README.md`)
7. [Running the baselines](#running-the-baselines) (Figs. 1a, 3, 4, 5d)
8. [The learned baselines: protocol and settings](#the-learned-baselines-protocol-and-settings)
9. [What each controller reads, is given and learns](#what-each-controller-reads-is-given-and-learns)
10. [Gazebo](#gazebo)
11. [Result files](#result-files)
12. [Watching runs](#watching-runs)
13. [The simulator](#the-simulator) (an interactive demo; no figure uses it)
14. [Other robots (Fig. 6)](#other-robots-fig-6) (the same RAK experiment on PAL Kangaroo, Franka Research 3 and UR5e)
15. [The RAK model as a fixed spiking network (towards SpiNNaker2)](#the-rak-model-as-a-fixed-spiking-network-towards-spinnaker2)
16. [Energy and latency on the CPU (Fig. 6c, d)](#energy-and-latency-on-the-cpu-fig-6c-d)
17. [Code conventions](#code-conventions)
18. [Licences and references](#licences-and-references)

## Reproducing every experiment

Every experiment has its own folder with a README that gives the commands, the run times and what is written. Run
everything from the repository root after [Install](#install). Each runner resumes where it stopped and shows a
progress bar. The repository already holds every result, so the figures can be redrawn without running anything.

| Step | Experiment | Figures | README | Start it |
|---|---|---|---|---|
| 1 | RAK model on TIAGo: calibration, forward network, reaching (kinematic arm and Gazebo), joint and neuron loss, cost | Figs. 2–5 | [Results: how each one was produced](#results-how-each-one-was-produced), [Gazebo](#gazebo) | `docker/run.bash nest -- 'python3 -B -m ring_attractor_kinematics benchmark NAME'`, one per row of its table |
| 1 | Baselines on TIAGo in Gazebo: DLS IK, CCD IK, NN dynamics + MPC, PETS | Figs. 1a, 3, 4 | [Running the baselines](#running-the-baselines) | `nohup docker/run_tiago_baselines.bash > /dev/null 2>&1 &` |
| 1 | One joint stuck from the start, every controller, TIAGo in Gazebo | Fig. 5d | [Gazebo](#gazebo) | `nohup docker/run_tiago_stuck.bash > /dev/null 2>&1 &` (after the two above) |
| 2 | PAL Kangaroo, left and right arm (MuJoCo) | Fig. 6a, b | [kangaroo_rak/](kangaroo_rak/README.md) | `nohup kangaroo_rak/run_all.bash > /dev/null 2>&1 &` |
| 2 | Franka Research 3 (Gazebo) | Fig. 6a, b | [franka_rak/](franka_rak/README.md) | `nohup franka_rak/run_all.bash > /dev/null 2>&1 &` |
| 2 | Universal Robots UR5e (Gazebo) | Fig. 6a, b | [ur5e_rak/](ur5e_rak/README.md) | `nohup ur5e_rak/run_all.bash > /dev/null 2>&1 &` |
| 3 | The RAK model exported as a fixed spiking network, TIAGo 1–7 DoF | input of Fig. 6c | [rak_tiago_inference/](rak_tiago_inference/README.md) | `docker/run.bash nest -- 'python3 -B -m rak_tiago_inference export --dof 1-7'` |
| 3 | Energy and latency per tick on the CPU: the RAK model on TIAGo 1–7 DoF, every controller on 7 DoF | Fig. 6c, d | [rak_energy_efficiency_benchmark/](rak_energy_efficiency_benchmark/README.md) | `sudo rak_energy_efficiency_benchmark/host.bash prepare`, then `nohup rak_energy_efficiency_benchmark/run_all.bash > /dev/null 2>&1 &`, then `sudo rak_energy_efficiency_benchmark/host.bash restore` |
| 3 | Speed test: the RAK model on TIAGo 7-DoF with the overhead around NEST removed (`rak_improved`, the same spikes) and with a 1 ms step, more threads and a newer NEST (`rak_fast`) | Fig. 6 preview | [rak_energy_efficiency_benchmark/](rak_energy_efficiency_benchmark/README.md#the-speed-test-rak_improved-and-rak_fast) | `nohup rak_energy_efficiency_benchmark/run_improved.bash > /dev/null 2>&1 &` (machine prepared, after the energy runs) |
| 4 | Figs. 1–5 and the supplementary tables, from the results | Figs. 1–5 | [analysis/](analysis/README.md) | `docker/run.bash nest -- 'python3 -B -m analysis all'`, then on the host `python3 -B -m analysis.architecture.render_figure1_b_final` (Fig. 1 PDF, needs Chrome) |
| 4 | Fig. 6 from the results | Fig. 6 | [robot_comparison/](robot_comparison/README.md) | `docker/run.bash nest -- 'python3 -B -m robot_comparison figure'` |

Order (the Step column):
1. **The TIAGo runs first:** the RAK model and the baselines, then the stuck-joint runs, which compare each controller
   with its own intact run. Everything else compares with them.
2. **The robots of Fig. 6:** they need nothing from each other, but each Gazebo or MuJoCo uses several cores, so run
   them one after another unless the machine is idle.
3. **The export, then the energy runs:** the energy runs read the exported network. `config.json` of every DoF is in
   the repository; `weights.npz` is stored through Git LFS (or made again by the export). Run the energy runs on their
   own, with the machine idle: they pin their cores and fix the CPU clock, and anything else running adds to the
   energy counter. They take about 15 h on this machine (PETS alone about 4 h).
4. **The figures, last.** The robot and energy runners also redraw Fig. 6 when they finish.

## Layout

```
reaching_benchmark/          shared by every model; never imports a model
  geometry/                  rotations, arms (chains), forward kinematics                        NumPy only
  task.py                    IkDesign: the task, goal travel, step limits, when a trial ends and counts as reached
  targets.py                 start poses and goals, and their seeds (TEST_SEED: the reported pairs; TRAIN_SEED: training)
  limits.py                  step caps, limit room, goal travel, the turn and offset errors, the weighted Jacobian
  plants/light_robot.py      the kinematic plant (joints move exactly as told)
  plants/gazebo_robot.py     the TIAGo arm in Gazebo, in lock step                               (ROS)
  closed_loop.py             the closed loop every controller runs in; Trial; trial_row; RuleLoop
  benchmark.py               run_reach: the shared runner (resume, checkpoint, progress bar)
  summary.py, compare.py     the shared reaching summary; every model side by side
  results.py                 where results live and how run files are named
  statistics.py              Wilson intervals, McNemar, paired bootstrap, censoring
  progress.py, status.py     progress bars; python -m reaching_benchmark status
ring_attractor_kinematics/   the RAK model
  config.py                  every design constant of the network (sizes, sheets, gain pairs, observer)
  neurons/, spiking/         the LIF neuron, tuning, ring and sheet layout; populations, rings, sheets in NEST
  network/                   wiring (no NEST), the forward network, the pose-IK network, budgets
  rules/                     cascade_rule (the exact rule and loop), observer_rule, references (DLS, transpose, cascade)
  control/session.py         the network as a controller of the shared closed loop; the forward session
  calibration/, artifacts/   the decoders measured in NEST, and the stored calibrations
  benchmarks/                one module per benchmark, and their summaries
  simulator/                 the browser simulator
dls_ik/                      rule.py (damped least squares), controller.py, __main__.py
ccd_ik/                      rule.py (cyclic coordinate descent), controller.py, __main__.py
jacobian_transpose_ik/       rule.py
learned_dynamics/            setup (device, determinism), kinematics (PyTorch), data, model, train, planner, controller,
                             protocol (the shared protocol and command line of the two learned baselines)
mpc_nn_dynamics/, pets/      config.py (each model's settings), __main__.py
docker/                      run.bash (every container), image.env (pinned images), Dockerfile.baselines
gazebo/                      the Gazebo world
results/                     every run and summary, one folder per model and benchmark (see Result files)
analysis/                    the paper's figures from results/: python -m analysis; figures/ and source_data/ are its output
kangaroo_rak/, franka_rak/,  the RAK model on PAL Kangaroo (MuJoCo), Franka Research 3 and UR5e (Gazebo): each its own
  ur5e_rak/                  arm, Docker image, runner, results/ and README (Fig. 6b)
rak_tiago_inference/         the RAK model for TIAGo 1-7 DoF exported as a fixed spiking network (config.json, weights.npz)
rak_energy_efficiency_benchmark/  energy and latency per tick on the CPU, every controller on TIAGo (Fig. 6c, d)
robot_comparison/            Fig. 6 from the robots' and the energy runs' results; setups/ holds the robot pictures
```

## Install

Everything runs in one of two Docker images, both recorded in `docker/image.env`:

* **`MODEL_IMAGE`** (pinned by digest, pulled from Docker Hub): Ubuntu 20.04, ROS Noetic, Gazebo 11 with the TIAGo,
  NEST, Python 3.8, NumPy, SciPy, Matplotlib. Every model runs here except the two learned baselines.
* **`BASELINE_IMAGE`**: `MODEL_IMAGE` plus PyTorch 2.4.1 (CUDA 12.1 wheel), built locally from
  `docker/Dockerfile.baselines`. The learned baselines run here; with `--cuda` they use the NVIDIA GPU.

```bash
docker pull "$(. docker/image.env; echo "$MODEL_IMAGE")"
docker/run.bash build-baselines          # once, needs the network (about 25 GB image); then put the printed id in
                                         # docker/image.env as BASELINE_IMAGE
```

The GPU needs the NVIDIA driver (525 or later) and the NVIDIA Container Toolkit on the host. Check it:

```bash
docker/run.bash nest --image baselines --cuda -- 'python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

What runs where: the RAK model runs in NEST on the CPU (NEST has no GPU back end for this network); Gazebo's physics runs
on the CPU; DLS IK and CCD IK need little; only the two learned baselines' training and planning
run on the GPU.

## The reaching task

Every controller is measured on the same task (`reaching_benchmark/task.py`, `reaching_benchmark/closed_loop.py`):

* **Arms.** *TIAGo arm, 7 DoF* (`tiago7`): the arm of PAL Robotics' TIAGo, from the shoulder (`arm_1`) to the tool flange
  (`arm_tool_link`), with the joint limits of its robot description. *TIAGo arm, 4 DoF* (`tiago4`): its first four joints
  (shoulder and elbow), asked for position only. *Synthetic arm, 2–7 DoF* (`generic2`…`generic7`): 0.2 m links, joint axes
  alternating x, y, z, no joint limits. Every joint is revolute (one degree of freedom).
* **Plants.** The *kinematic plant* (`light`): every joint moves toward its target as if to arrive after 1/κ (κ = 1 s⁻¹),
  no dynamics. *Gazebo*: the TIAGo arm with its trajectory controller and physics, advanced in lock step with the
  controller, 50 ms per tick.
* **Pairs.** 30 start–goal pairs per arm from `TEST_SEED` (`reaching_benchmark/targets.py`): each goal is the pose of
  another joint configuration within 0.8 rad of the start joint by joint, so every goal can be reached.
* **The written goal.** The goal a controller is given travels toward the final goal at 1 rad/s (lift, pitch, yaw) and
  0.3 reach/s (position), the same for every controller.
* **Step limits.** A joint may be told to move at most 8 *steps* per tick; a step is 1/200 of its range on a circular
  joint, 1/140 on a bounded one (`reaching_benchmark/limits.py`); a step toward a limit fades over the last 5 steps.
* **Errors.** Position error is the Euclidean distance from the hand to the goal; orientation error is the angle of the
  one rotation that turns the hand onto the goal (combining lift, pitch and yaw).
* **End and success.** A trial ends when the written goal has arrived and the hand moved less than 0.5° and 0.4% of
  reach in 2 s, or at 25 s. It counts as **reached** when, at its last sample, orientation is within 5° and position
  within 5% of reach (40.3 mm on the 7-DoF TIAGo arm), only what the task asks. The tolerances only judge a trial;
  no controller and no trial ending reads them.
* **Re-scoring.** The runs stored here were made when the position tolerance was 4% of reach, and were scored again at 5%
  on 27 November 2026 without running them again (`python3 -B -m reaching_benchmark rescore`, then
  `python3 -B -m ring_attractor_kinematics benchmark twins` for the exact-loop twins and the joint-loss reachability
  check, `benchmark screening` and `benchmark joint_map` run again, and every summary recomputed). Reached is decided from the stored final errors, exactly; the time from which the hand
  stays in tolerance is read from the stored time course (one sample every 0.2 s), so it can be up to 0.2 s late.
  Each re-scored run file says so under `scoring`.

## Results: how each one was produced

Times are wall times on 8 NEST threads on a 24-core machine; keep 8 threads (the thread count changes NEST's random
streams). Each command writes the run files and the benchmark's `summary.json` in `results/<model>/<benchmark>/`;
`summarise NAME` recomputes a summary from its run files. Run every command from the repository root.

### RAK model (`results/ring_attractor_kinematics/`)

**Calibration** (stored in `ring_attractor_kinematics/artifacts/`; optional, ~75 min):

```bash
docker/run.bash nest -- 'python3 -B -m ring_attractor_kinematics calibrate all'
```

| Benchmark folder | Question | Command (inside `docker/run.bash nest -- '…'`) | Runs | Wall |
|---|---|---|---|---|
| `screening/` | Which orientation source is worth a spiking build? Exact loop, every source, swept lag, cue noise and gain | `python3 -B -m ring_attractor_kinematics benchmark screening` | 1 (8,640 cases) | 4 min |
| `held_pose/` | The forward network at rest: 30 held poses on 12 arms | `… benchmark held_pose` | 12 | ~1 h |
| `held_pose_neuron_loss/` | The same poses under diffuse neuron loss: every class at 5–30%, each class alone at 10%, lesion seeds 1–3 | `… benchmark held_pose_neuron_loss` | 21 | ~2 h |
| `moving_estimate/` | The forward network while the arm moves: four paths, three methods; then one shared path at three speeds | `… benchmark moving_estimate`, then `… benchmark moving_estimate --condition common` | 7 | ~1.5 h |
| `reach_kinematic/` | Closed-loop reaching on the kinematic plant: 30 pairs each on the 7-DoF TIAGo arm, the synthetic 7-DoF arm and the 4-DoF TIAGo arm (position) | `… benchmark reach_kinematic` (seed 1), `… --variant predictive_encoding`, `… --variant observer`; seed repeats `… --arm tiago7 --seed 2` and `--seed 3`, each also with `--variant predictive_encoding` | 12 | 1–4.5 h each |
| `reach_pole/` | Goals near the lift-pitch-yaw pole (20 pairs, \|pitch\| > 75°) | `… benchmark reach_pole`, `… --variant observer` | 4 | 2–3 h each |
| `reach_gain/` | Loop gain κ = 1.5 and 2 | `… benchmark reach_gain --condition kappa=1.5` (and `kappa=2`), each with the three variants | 6 | 3.5–6 h each |
| `reach_disturbance/` | A 0.3 rad push of one joint at 2 s; a 100 pA noise current (20 pairs) | `… benchmark reach_disturbance`, `… --variant observer` | 4 | ~2.7 h each |
| `reach_gazebo/` | Reaching with the TIAGo arm in Gazebo (30 pairs) | see [Gazebo](#gazebo): `… benchmark reach_gazebo`, with `--variant predictive_encoding` and `--variant observer` | 3 | 2–6 h each |
| `joint_loss/` | One joint disabled 2 s into each reach: actuator lock, motor-neuron loss, allocation-neuron loss; seeds 1–3; and 10% diffuse loss | `… benchmark joint_loss --condition intact` (seed 1), then for seeds 1–3: `--condition lock`, `motor`, `allocation` (`--seed 2`, `--seed 3`); `--condition loss --loss 0.1` | 11 | ~1 h each (1.5 h for loss) |
| `joint_map/` | Every joint disabled in turn, in the exact loop (no NEST; 20 processes) | `… benchmark joint_map` | 1 (840 cases) | ~10 min |
| `cost/` | Neurons, synapses, spikes, speed (run with nothing else running) | `… benchmark cost` | 1 | ~5 min |
| `structure/` | Neuron and wiring counts from the code (no NEST) | `… benchmark structure` | 1 | ~10 s |

The intact reference of `joint_loss` at seeds 2 and 3 is the `reach_kinematic` run of the same seed. `twins`
(`… benchmark twins`) recomputes the exact-loop twins stored beside every closed-loop trial after a change to a rule.

Options of `benchmark`: `--variant` (above), `--arm`, `--seed` (NEST kernel seed), `--condition`, `--pairs`,
`--shard i/n` (every n-th pair from the i-th on, so several jobs can share a run), `--max-minutes M` (stop before the
next trial after M minutes), `--threads` (keep 8), and for `joint_loss` `--onset`, `--loss`, `--loss-class`,
`--lesion-seed`. Running the same command again resumes a run that stopped.

### DLS IK, CCD IK, NN dynamics + MPC, PETS

See [Running the baselines](#running-the-baselines). Their results appear in `results/dls_ik/reach_gazebo/`,
`results/ccd_ik/reach_gazebo/`, `results/mpc_nn_dynamics/` and `results/pets/` once run;
`results/comparison/reach_gazebo.json` puts every model side by side.

## Figures and analysis

Every figure of the paper is drawn from `results/` by the `analysis/` package, so the work is in two steps: run the
models (the commands above and in [Running the baselines](#running-the-baselines); the repository already holds every
run), then

```bash
docker/run.bash nest -- 'python3 -B -m analysis all'          # under a minute
python3 -B -m analysis.architecture.render_figure1_b_final    # on the host: the PDF of Fig. 1 (needs Chrome)
```

This writes every figure to `analysis/figures/` (PDF, SVG, PNG) and the numbers behind every panel to
`analysis/source_data/plotexports/`. One figure: `python3 -B -m analysis figure fig3`; every figure's name, inputs and
what to run first: `python3 -B -m analysis list` and [analysis/README.md](analysis/README.md).

## Running the baselines

These fill the baseline rows of the paper's Fig. 3b: every model on the same 30 pairs of the 7-DoF TIAGo arm in Gazebo.
Gazebo takes one run at a time. Estimated times are for this machine.

**Everything in one command**, in the background, with logs to follow:

```bash
nohup docker/run_tiago_baselines.bash > /dev/null 2>&1 &
tail -f logs/tiago_*.log
```

It uses the machine fully but changes nothing about how a run is measured (Gazebo's physics settings stay as they were):
DLS IK and CCD IK, NN dynamics + MPC, and PETS run at the same time, each in a Gazebo of its own; each learned model trains
in one Gazebo (its rounds depend on each other) and then splits its 30 test reaches over 3 Gazebos (`SHARDS=3`; the
summary puts them back together); then the comparison. It starts and stops its Gazebo containers (`tiago-bl-*`) itself.
Each model has its own log (`logs/tiago_reactive.log`, `logs/tiago_mpc_nn_dynamics.log`, `logs/tiago_pets.log`), with one
line per trial or training episode and a heartbeat every minute. Run it again after a stop and every step goes on where
it stopped. On this machine it takes about 1 hour (one after the other it took about 8). The steps one by one:

**1. DLS IK and CCD IK** (model image):

```bash
docker/run.bash gazebo up rak-gazebo
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m dls_ik reach --plant gazebo'    # ~0.5 h
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m ccd_ik reach --plant gazebo'    # ~0.5–1 h
docker/run.bash gazebo down rak-gazebo
```

**2. The learned baselines** (baselines image, GPU):

```bash
docker/run.bash gazebo up rak-gazebo-gpu --image baselines --cuda
docker/run.bash gazebo exec rak-gazebo-gpu -- 'python3 -B -m mpc_nn_dynamics all --plant gazebo'   # ~2–3 h
docker/run.bash gazebo exec rak-gazebo-gpu -- 'python3 -B -m pets all --plant gazebo'              # ~4–5 h
docker/run.bash gazebo down rak-gazebo-gpu
```

`all` runs the three steps in order; each can be run on its own (`collect`, `train`, `reach`) and each resumes where it
stopped; `reach --shard i/n` runs every n-th test pair from the i-th on, so several Gazebos can share them. Planning takes
about 4 ms per tick for NN dynamics + MPC and about 75 ms for PETS on an RTX 4070 Ti (every predicted step of every rollout
is scored in one batch).

**3. Side by side:**

```bash
docker/run.bash nest -- 'python3 -B -m reaching_benchmark compare reach_gazebo'
```

This writes `results/comparison/reach_gazebo.json` and prints a table: targets reached with Wilson 95% intervals, median
final errors, median time to enter tolerance for good (missed targets at 25 s), median path ratio, and for every
controller paired tests against the RAK model on the same targets (exact McNemar on reached; paired bootstrap of the
differences in final error and time).

Every baseline also runs on the kinematic plant (`--plant light`, results in `reach_kinematic/`), which needs no Gazebo.

**Results** (27 November 2026, `results/comparison/reach_gazebo.json`): the 30 reported pairs of the 7-DoF TIAGo arm in
Gazebo, position and orientation. Errors and times are medians over all 30 targets (missed targets count at 25 s for
time); path ratio is the hand's path over the straight-line distance.

| Controller | Reached (Wilson 95%) | Orientation | Position | Time to enter tolerance | Path ratio | Trained on |
|---|---|---|---|---|---|---|
| RAK model | 28/30 (79–98%) | 1.77° | 17.2 mm | 5.65 s | 1.44 | — |
| RAK model, predictive encoding | 27/30 (74–97%) | 1.95° | 17.2 mm | 5.45 s | 1.41 | — |
| DLS IK | 30/30 (89–100%) | 0.36° | 2.5 mm | 4.65 s | 1.02 | — |
| CCD IK | 30/30 (89–100%) | 0.48° | 2.6 mm | 4.65 s | 1.02 | — |
| NN dynamics + MPC | 29/30 (83–99%) | 1.26° | 7.4 mm | 7.35 s | 5.70 | 15,879 transitions, 50 episodes |
| PETS | 30/30 (89–100%) | 0.69° | 2.8 mm | 3.45 s | 1.77 | 8,394 transitions, 50 episodes |

Against the RAK model on the same targets, no controller reaches significantly more often (exact McNemar p ≥ 0.5; the
RAK model misses 2 targets the others reach). All four have smaller final errors (paired bootstrap intervals exclude 0);
DLS IK, CCD IK and PETS enter tolerance sooner and NN dynamics + MPC later. NN dynamics + MPC reaches with a wandering
path (median path 5.7 times the straight line). Wall time on this machine: DLS IK 8 min, CCD IK 11 min, NN dynamics + MPC
22 min training and 15 min reaching, PETS 18 min training and 17 min reaching (reaches over 3 Gazebos), all at once.

## The learned baselines: protocol and settings

Both learned baselines follow one protocol (`learned_dynamics/protocol.py`), so that they differ only where their papers
differ, the model and the planner:

* **State** `s = (q, q̇)`: the measured joint angles and velocities. **Action** `u`: a joint step within the same caps as
  every controller, sent as the target `q + u/κ`, exactly as DLS IK's step.
* **What is learned**: how the arm responds, `Δs = f(s, u)`. The geometry is supplied: the planner scores predicted joint
  angles by forward kinematics against the written goal, with the task's weighting, cost = θ² + w²·(distance/reach)²
  (w = 3). As the RAK model and DLS IK are given the geometry, nothing about the arm's kinematics is learned.
* **Data.** Training starts and goals come from `TRAIN_SEED`; the 30 reported pairs are never used in training.
  *Phase 1*: 20 episodes of 10 s with a random step every tick (uniform within the caps). *Phase 2*: 10 iterations of
  model-based reinforcement learning as in both papers: 3 episodes of MPC with the current model on training goals, the
  transitions added to the data, the model refitted on everything. The transitions are kept in
  `results/<model>/training/transitions.npz`, the final model in `model.pt`, and every iteration's data, fit and wall
  time in `training.json`.
* **Evaluation.** The final model's MPC on the 30 reported pairs, through the shared runner, without further learning.
* **Reproducibility.** Fixed seeds for NumPy and PyTorch, deterministic algorithms, deterministic cuBLAS; the device,
  PyTorch and CUDA versions are written into every file. On the same device and versions the planners give the same
  actions run after run; Gazebo's physics is the one source of run-to-run variation.

| | NN dynamics + MPC (`mpc_nn_dynamics/config.py`) | PETS (`pets/config.py`) |
|---|---|---|
| Model | 1 deterministic network, 2 hidden layers × 500 ReLU | ensemble of 5 probabilistic networks, 4 hidden layers × 200 swish, Gaussian outputs with learned log-variance bounds |
| Loss | mean squared error of the normalised state change | Gaussian negative log-likelihood; each member on its own bootstrap |
| Training | Adam, learning rate 1e-3, batch 512, 60 epochs per fit | Adam, learning rate 1e-3, weight decay 5e-5, batch 256, 25 epochs per fit |
| Planner | random shooting: 1,000 sequences, horizon 10 ticks | CEM: population 400, 40 elites, 5 iterations, smoothing 0.1, horizon 25 ticks; 20 particles per sequence under TS∞ |
| After each tick | the first step of the best sequence | the first step of the mean; the mean shifted and reused next tick |

## What each controller reads, is given and learns

| Controller | Reads every 50 ms | Given | Learns | Internal model |
|---|---|---|---|---|
| RAK model | measured joint angles | the arm's geometry, wired into the network; calibrated decoders | nothing during reaching (decoders calibrated offline) | its own population estimate of the hand, which lags the arm by about 0.2 s; the *predictive encoding* variant runs it ahead of the measured state |
| DLS IK | measured joint angles | the arm's geometry (Jacobian) | nothing | none: every step recomputed from the measured state (reactive) |
| CCD IK | measured joint angles | the arm's geometry (forward kinematics, joint axes and origins) | nothing | none: CCD solved afresh from the measured state every tick (reactive) |
| NN dynamics + MPC | measured joint angles and velocities | the arm's geometry (for the cost) | the arm's response to joint steps | a learned model, planned 10 ticks ahead (predictive) |
| PETS | measured joint angles and velocities | the arm's geometry (for the cost) | the arm's response to joint steps, with its uncertainty | a learned ensemble, planned 25 ticks ahead (predictive) |

DLS IK and CCD IK are therefore the accuracy references of reactive controllers (CCD IK the coordinate-wise method the
cascade draws on), not like-for-like comparisons with the RAK model; the learned MPC baselines are the predictive,
model-based comparison.

## Gazebo

Start a Gazebo with the TIAGo in the background, run beside it, and stop it when done:

```bash
docker/run.bash gazebo up rak-gazebo                     # add --image baselines --cuda for the learned baselines
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m ring_attractor_kinematics benchmark reach_gazebo'
docker/run.bash gazebo down rak-gazebo
```

Physics is paused; every 50 ms tick sends the joint targets to the arm's trajectory controller and then lets exactly one
tick of physics pass, so a controller of any speed sees the same arm. The mobile base is not anchored and is put back at
the origin before each trial. Add `--gpu` to `up` only for the camera picture in the simulator.

**One joint stuck, every controller** (Fig. 5d; `results/<model>/joint_loss_gazebo/`): the 30 Gazebo reaches again, with
each pair's pre-assigned joint (the joint-loss joints) stuck from the start of the reach, so no controller has done
part of the reach before it sticks: its trajectory target stays at its start angle, whatever the controller asks, and
the controller is not told. Each controller is compared with its own
stored intact `reach_gazebo` run. In one command, in the background (about 2–3 h on this machine):

```bash
nohup docker/run_tiago_stuck.bash > /dev/null 2>&1 &
python3 -m reaching_benchmark status --stuck --watch 60    # one line per controller: done / running / stopped / waiting
tail -f logs/stuck*.log                                    # one line per trial
```

It runs the RAK model and the RAK model with predictive encoding (`benchmark joint_loss_gazebo --condition lock --onset 0`, with
`--variant predictive_encoding` for the second), DLS IK and CCD IK (`reach --plant gazebo --stuck`) at the same time,
then NN dynamics + MPC and PETS (`reach --plant gazebo --stuck`, with their stored trained models), each over
`SHARDS` Gazebos (default 3), and redraws Fig. 5. Every step resumes where it stopped. Any one of them can be run on its
own beside a Gazebo, e.g. `docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m dls_ik reach --plant gazebo --stuck'`.

## Result files

```
results/<model>/<benchmark>/<run>.json     every trial of one run, written after every trial
results/<model>/<benchmark>/summary.json   computed from the run files of that folder only
results/<model>/training/                  the learned baselines' data, model and training record
results/comparison/<benchmark>.json        every model side by side (python -m reaching_benchmark compare)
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
python3 -m reaching_benchmark status --watch 60
python3 -m reaching_benchmark status joint_loss dls_ik/reach_gazebo
```

A run file not written for much longer than a trial (about 8 min for the RAK model on the 7-DoF TIAGo arm) means its
run has stopped; the same command resumes it. In the background with a log:

```bash
nohup docker/run.bash nest -- 'python3 -B -m ring_attractor_kinematics benchmark joint_loss --condition lock' > lock.log 2>&1 &
```

## The simulator

Set a pose goal in the browser and watch an arm reach it (http://localhost:8765/), with the RAK model, its cascade in
exact arithmetic, DLS IK or the Jacobian transpose:

```bash
docker/run.bash sim -- 'python3 -B -m ring_attractor_kinematics simulator --chain tiago7'
docker/run.bash sim -- 'python3 -B -m ring_attractor_kinematics simulator --chain tiago4 --stub'    # no NEST
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m ring_attractor_kinematics simulator --chain tiago7 --gazebo'
```

## Other robots (Fig. 6)

Fig. 6 compares robots. Each runs the same RAK experiment as the TIAGo reaches in Gazebo
(`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`):
- the plain RAK model, kernel seed 1, κ = 1, 8 NEST threads;
- the arm's 30 test pairs, the same placement, tick, settle rule and 25 s limit.

Only the robot changes. Each robot has a self-contained folder: its arm from the official URDF, its own Docker image, a
runner with a progress bar, and a README. Importing the folder registers the arm; nothing else in this
repository changes.

| Robot | Folder | Joints, task | Simulator | Image |
| --- | --- | --- | --- | --- |
| PAL Kangaroo (left and right arm) | [kangaroo_rak/](kangaroo_rak/README.md) | 4, pose | MuJoCo, ROS 2 Humble | own (NEST compiled, ~15 min) |
| Franka Research 3 | [franka_rak/](franka_rak/README.md) | 7, pose | Gazebo 11, ROS Noetic | model image + `franka_ros` |
| Universal Robots UR5e | [ur5e_rak/](ur5e_rak/README.md) | 6, pose | Gazebo 11, ROS Noetic | model image + `universal_robot` |

Each robot, in the background (Kangaroo's MuJoCo draws into a virtual screen in its container, so no window opens):

```bash
nohup kangaroo_rak/run_all.bash > /dev/null 2>&1 &      # Kangaroo, both arms side by side (~1-2 h)
nohup franka_rak/run_all.bash > /dev/null 2>&1 &        # Franka Research 3 (~2-3 h; SHARDS=2 to split it over two Gazebos)
nohup ur5e_rak/run_all.bash > /dev/null 2>&1 &          # UR5e (~2-3 h; SHARDS as above)
python3 -m kangaroo_rak status --watch 60               # each: done / running / stopped / waiting, reached, time left
python3 -m franka_rak status --watch 60
python3 -m ur5e_rak status --watch 60
```

Every run resumes where it stopped and shows a progress bar (`tail -f <robot>_rak/logs/*.log` gives one line per
reach). Each script builds its image the first time, starts its simulator, runs, stops the simulator and redraws
Fig. 6. One robot by hand, e.g. Franka:

```bash
franka_rak/docker/run.bash up fr3
franka_rak/docker/run.bash exec fr3 -- 'python3 -B -m franka_rak reach'
franka_rak/docker/run.bash down fr3
```

**Fig. 6** ([robot_comparison/](robot_comparison/README.md)):

```bash
docker/run.bash nest -- 'python3 -B -m robot_comparison figure'          # -> robot_comparison/figures/fig6_robots.*
```

The figure has four rows:
- **a:** each robot's set-up, a picture from `robot_comparison/setups/<robot>.png`;
- **b:** every robot's 30 reaches: final position and orientation error, with the success limits and targets reached
  (Kangaroo: left arm);
- **c:** the RAK model on TIAGo 1–7 DoF: energy (J/s through idle, the reach and idle again) and latency (ms/s over the
  reach), from [the energy runs](#energy-and-latency-on-the-cpu-fig-6c-d);
- **d:** the same two graphs for every controller on TIAGo 7-DoF.

A run not finished yet is drawn as a placeholder. How each set-up picture was made, and the commands to make them
again, are in `robot_comparison/README.md`.

## The RAK model as a fixed spiking network (towards SpiNNaker2)

[rak_tiago_inference/](rak_tiago_inference/README.md) exports the RAK model for TIAGo with 1 to 7 joints as fixed
spiking networks: per DoF, a readable `config.json` (inputs, outputs, timing, neuron models) and a `weights.npz` (every
node and synapse, Git LFS). A runner that uses only those two files reaches with TIAGo in Gazebo, as the reference for
a SpiNNaker2 port. `check` shows the rebuilt network matches the original within one ring index on every DoF.

```bash
docker/run.bash nest -- 'python3 -B -m rak_tiago_inference export --dof 1-7'      # ~30 min: configs/tiago{n}/
docker/run.bash nest -- 'python3 -B -m rak_tiago_inference check --dof 1-7'       # the export against the original
```

## Energy and latency on the CPU (Fig. 6c, d)

[rak_energy_efficiency_benchmark/](rak_energy_efficiency_benchmark/README.md) measures, per 50 ms tick of a reach on
TIAGo's kinematic arm, each controller's compute time and the CPU package's energy (its RAPL counter). The RAK model
runs from the exported network of `rak_tiago_inference` only, with 1 to 7 joints (Fig. 6c); every controller runs on
TIAGo 7-DoF (Fig. 6d), 30 reaches of a fixed 25 s each, with 2 s of idle before and after. Every device, CPU and
SpiNNaker2, is compared in the same units: J/s and ms/s, per second of reach time (`metrics.py`). The folder's README says what a SpiNNaker2 run must record to be comparable.
SpiNNaker2 runs of the RAK model are added later.

Every run gets the same machine, set in `rak_energy_efficiency_benchmark/machine.env`:
- pinned cores, with nothing else on them;
- fixed threads and RAM, and no GPU;
- CPU boost off, so the clock is steady.

The README explains each setting and what it does not cover.

```bash
sudo rak_energy_efficiency_benchmark/host.bash prepare          # apply machine.env on the host (after every boot)
nohup rak_energy_efficiency_benchmark/run_all.bash > /dev/null 2>&1 &
python3 -m rak_energy_efficiency_benchmark status --watch 60    # one line per run: done / running / waiting
tail -f rak_energy_efficiency_benchmark/logs/run_all.log        # one line per reach
python3 -m rak_energy_efficiency_benchmark compare              # every result file: ms/s and J/s
sudo rak_energy_efficiency_benchmark/host.bash restore          # afterwards
```

## Code conventions

* Imports only at the top of a module. NEST, ROS and PyTorch are imported only by the modules that need them; each command
  line loads its command's module by name, so one command's imports never slow down or break another.
* `reaching_benchmark/` never imports a model. Model packages import `reaching_benchmark/` and not each other, except
  that the RAK model uses DLS IK and the Jacobian transpose as exact-loop references (`rules/references.py`).
* `reaching_benchmark/geometry/`, `ring_attractor_kinematics/neurons/`, `network/*_wiring.py` and `rules/` run without NEST.

## Licences and references

* Nagabandi, A., Kahn, G., Fearing, R. S. & Levine, S. Neural network dynamics for model-based deep reinforcement learning
  with model-free fine-tuning. *IEEE International Conference on Robotics and Automation* (2018).
* Chua, K., Calandra, R., McAllister, R. & Levine, S. Deep reinforcement learning in a handful of trials using
  probabilistic dynamics models. *Advances in Neural Information Processing Systems 31* (2018).
* Wampler, C. W. Manipulator inverse kinematic solutions based on vector formulations and damped least-squares methods.
  *IEEE Transactions on Systems, Man, and Cybernetics* 16, 93–101 (1986).
* Wang, L.-C. T. & Chen, C. C. A combined optimization method for solving the inverse kinematics problems of mechanical
  manipulators. *IEEE Transactions on Robotics and Automation* 7, 489–499 (1991).
* Kenwright, B. Inverse kinematics: cyclic coordinate descent (CCD). *Journal of Graphics Tools* 16, 177–217 (2012).

The learned baselines are reimplemented here in PyTorch from these papers; their original code is not used.

# Ring-attractor kinematics: pose reaching in spiking neurons, and the baselines it is compared with

This repository holds a spiking neural network, the **RAK model** (ring-attractor kinematics), that takes a robot arm's
hand to a goal **pose** (position and orientation together); the controllers it is compared with; the shared benchmark
they are all measured on; and every result and figure of the paper. Everything runs in Docker. Every result in
`results/` can be produced again with the commands below, and every figure redrawn from them.

## Layout

```
README.md          this file: how to reproduce everything
docker/            the images (model, baselines, fast) and run.bash, which starts every container
robots/            every robot: robot.yaml (its arm, from the URDF), its docker/, its set-up picture   robots/README.md
rak_robot_config/  one folder per RAK network: config.yaml, and trained/ once trained              rak_robot_config/README.md
rak_training/      the RAK model's architecture (model/), its calibration, and training             rak_training/README.md
rak_inference/     running a trained network (RakModel), the closed-loop session, the simulator     rak_inference/README.md
baselines/         DLS IK, CCD IK, NN dynamics + MPC, PETS (+ learned_dynamics, Jacobian transpose)  baselines/README.md
benchmark/         the task, the closed loop, the plants, the runner, statistics, status            benchmark/README.md
experiments/       every experiment: rak/, baselines/, robots/, energy/, supplementary/resolution/   experiments/README.md
analysis/          every figure, main and supplementary, from results/                             analysis/README.md
results/           every result: <model>/<benchmark>/, robots/, energy/, supplementary/
```

**The RAK model** (`rak_training/model/`) is a spiking network (NEST, leaky integrate-and-fire neurons). Joint angles
live as bumps on ring attractors; the hand's position as packets on three 2-D attractor sheets; populations compose the
hand's pose from the joints and compare it with the goal; a *cascade* hands the remaining error down the arm joint by
joint. Variants: the default (the turn read from the hand's late decoded matrix), *predictive encoding* (joint angles
written ahead by the commanded velocity) and *observer* (a two-chart orientation observer). Each network the paper runs
is one folder of `rak_robot_config/` (a robot's arm, a task, a variant); `rak_training` makes it, and `rak_inference`
runs it from its saved files alone. **The baselines** are in `baselines/README.md`.

**What "cascade" means, and how it relates to CCD.** The RAK model decides how far each joint moves with a *cascade*:
every 50 ms it goes through the joints from base to wrist; joint 1 takes the part of the remaining hand error (turn and
offset) that its own axis can make, capped at its step limit; that part is subtracted from the error; joint 2 takes its
share of what joint 1 left; and so on to the wrist. Spiking populations compute this. The idea comes from cyclic
coordinate descent (CCD), the classical inverse-kinematics method that also moves one joint at a time, each correcting
what the others left. The cascade is a linearised, single-sweep form of it run continuously in closed loop: each joint's
share comes from its first-order effect (axis and lever) rather than an exact rotation with the pose recomputed, one sweep
is made per tick rather than sweeps to convergence, every joint moves at once while the loop keeps running, and the sweep
goes from base to wrist. Standard CCD IK (`baselines/ccd_ik/`) is therefore one of the baselines. The exact cascade without neurons
(`rak_training/model/rules/cascade_rule.py`) is kept as the RAK model's exact-loop twin of every trial, not as a
benchmark of its own.

## Reproducing everything

The repository already holds every result, so the figures can be redrawn without running anything (step 4). To make
the results again, run the steps in order, from the repository root. Every runner resumes where it stopped and shows a
progress bar; each folder's README gives its options, run times and outputs. Times are for this machine (AMD Ryzen 9
7900X, 32 GB, RTX 4070 Ti).

**1. Install** (below), once.

**2. Train the RAK networks** (`rak_robot_config/`, about 1–4 min each; `trained/` is not in git):

```bash
docker/run.bash nest -- 'python3 -B -m rak_training train all'       # every network (~1 h); or name the ones needed
docker/run.bash nest -- 'python3 -B -m rak_training verify all'      # optional: trained/ is exactly the build
docker/run.bash nest -- 'python3 -B -m rak_training calibrate all'   # optional: the decoders again (~75 min; they are stored)
```

**3. Run the experiments:**

| Step | Experiment | Figures | Start it | README |
|---|---|---|---|---|
| 3a | The RAK model on TIAGo: the forward network, reaching (kinematic arm and Gazebo), gains, pushes, poles, joint and neuron loss, cost | Figs. 2–5, supplementary | `docker/run.bash nest -- 'python3 -B -m experiments.rak benchmark NAME'`, one per row of its table | [experiments/rak](experiments/rak/README.md) |
| 3b | The baselines on TIAGo in Gazebo | Figs. 1a, 3, 4 | `nohup experiments/baselines/run.bash > /dev/null 2>&1 &` | [baselines](baselines/README.md) |
| 3c | One joint stuck from the start, every controller, TIAGo in Gazebo (after 3a, 3b) | Fig. 5d | `nohup experiments/baselines/run_stuck.bash > /dev/null 2>&1 &` | [baselines](baselines/README.md) |
| 3d | The RAK model on Franka Research 3, UR5e and Kangaroo | Fig. 6a, b | `nohup experiments/robots/run.bash ROBOT > /dev/null 2>&1 &` | [experiments/robots](experiments/robots/README.md) |
| 3e | Energy and latency on the CPU, every controller on TIAGo (the machine idle and prepared) | Fig. 6c, d | `sudo experiments/energy/host.bash prepare`, then `nohup experiments/energy/run_all.bash > /dev/null 2>&1 &` | [experiments/energy](experiments/energy/README.md) |
| 3f | The RAK model at NEST steps 0.1–1 ms, TIAGo 1–7 DoF (after 3e; picks Fig. 6c, d's RAK) | supplementary, Fig. 6c, d | `nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &` | [experiments/supplementary/resolution](experiments/supplementary/resolution/README.md) |

`python3 -m benchmark status --watch 60` shows every TIAGo run of every model; each experiment has its own `status`.
Gazebo and MuJoCo use several cores each: run 3b–3d one after another unless the machine is idle. The energy runs
(3e, 3f) must run alone: they pin their cores and fix the CPU clock (`experiments/energy/machine.env`), and anything else
running adds to the energy counter.

**4. Draw every figure:**

```bash
docker/run.bash nest -- 'python3 -B -m analysis all'                 # every figure (~1 min): analysis/figures/
python3 -B -m analysis.architecture.render_figure1_b_final           # on the host: Fig. 1's PDF (needs Chrome)
```

Every figure's name, inputs and panel data: `python3 -B -m analysis list` and [analysis/README.md](analysis/README.md).

## Install

Everything runs in Docker. Three images are recorded in `docker/image.env`; each robot other than TIAGo builds its own (`robots/<robot>/docker/`, done by its runner):

* **`MODEL_IMAGE`** (pinned by digest, pulled from Docker Hub): Ubuntu 20.04, ROS Noetic, Gazebo 11 with the TIAGo,
  NEST, Python 3.8, NumPy, SciPy, Matplotlib. Every model runs here except the two learned baselines.
* **`BASELINE_IMAGE`**: `MODEL_IMAGE` plus PyTorch 2.4.1 (CUDA 12.1 wheel), built locally from
  `docker/Dockerfile.baselines`. The learned baselines run here; with `--cuda` they use the NVIDIA GPU.
* **`FAST_IMAGE`**: Ubuntu 24.04 with NEST 3.10 compiled for this CPU (`docker/Dockerfile.nest_fast`, built locally:
  `docker/run.bash build-fast`). Only the resolution study's settings run here.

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

## Code conventions

* Imports only at the top of a module. NEST, ROS and PyTorch are imported only by the modules that need them; each command
  line loads its command's module by name, so one command's imports never slow down or break another.
* `benchmark/` never imports a model. The models (`rak_training`, `rak_inference`, `baselines/`) import `benchmark/` and
  not each other, except that the RAK model uses DLS IK and the Jacobian transpose as exact-loop references
  (`rak_training/model/rules/references.py`).
* `benchmark/geometry/`, `rak_training/model/neurons/`, `network/*_wiring.py` and `rules/` run without NEST.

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

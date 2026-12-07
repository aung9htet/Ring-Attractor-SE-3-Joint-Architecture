# RAK: ring-attractor kinematics for pose reaching with spiking neurons

The **RAK model** is a spiking neural network that moves a robot arm's hand to a goal **pose** (position and orientation
together). It is built from the arm's geometry, with no training on reaching. This repository holds the model, the
controllers it is compared with, every experiment, every result and the code that draws every figure.

![The RAK model: the hand paths of every controller, the control loop, and its population motifs](analysis/figures/fig1_model_alt.png)

- **State:** joint angles are bumps of activity on ring attractors, and the hand's position is a packet on three 2-D sheets.
- **Correction:** spiking populations compose the hand's pose, compare it with the goal, and pass the remaining error
  down the arm joint by joint (the *cascade*, explained in [rak_training](rak_training/README.md#the-cascade-and-ccd)).
- **Predictive encoding** (optional): the joint angles are written ahead by the commanded velocity, to make up for the
  network's lag.
- **Robots:** TIAGo (1–7 DoF), Franka Research 3, UR5e, Kangaroo, and a synthetic arm.

**See it:** the [video](presentation/presentation_video.mp4) (4 min) and the [poster](presentation/poster.pdf).
**Use the network elsewhere** (for example on SpiNNaker2): the [trained weights](weights/README.md), which need only
Python and NumPy to read.

## Results

The 30 test targets of the TIAGo 7-DoF arm in Gazebo. A target is reached when the hand ends within 5° and 5% of reach
(40.3 mm). Errors, times and path ratios are medians over all 30 targets; a missed target counts as 25 s.

| Controller | Reached | Orientation error | Position error | Time to reach | Path ratio |
|---|---|---|---|---|---|
| RAK | 28/30 | 1.77° | 17.2 mm | 5.65 s | 1.44 |
| RAK, predictive encoding | 28/30 | 1.81° | 17.4 mm | 5.75 s | 1.48 |
| DLS IK | 30/30 | 0.36° | 2.5 mm | 4.65 s | 1.02 |
| CCD IK | 30/30 | 0.48° | 2.6 mm | 4.65 s | 1.02 |
| NN dynamics + MPC | 29/30 | 1.26° | 7.4 mm | 7.35 s | 5.70 |
| PETS | 30/30 | 0.69° | 2.8 mm | 3.45 s | 1.77 |

These rows are `results/comparison/reach_gazebo.json`. Compare the controllers target by target (Fig. 4), not by these
medians alone: with predictive encoding the path is shorter on the same targets (median change in path ratio −0.07, 95%
interval −0.09 to −0.02), although its own median is slightly higher.

## Install

You need Linux, Docker, Git and Python 3 with PyYAML (for the `status` commands). Only the two learned baselines need an
NVIDIA GPU. Fig. 1's PDF needs Chrome or Chromium and Poppler on the host.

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

## Quick start

Train one network, then run one reach of the 4-DoF TIAGo arm (one to two minutes). `RESULTS_ROOT` keeps the new run in
`outputs/`, which Git ignores, so it never touches the stored results:

```bash
docker/run.bash nest -- 'python3 -B -m rak_training train tiago_4_dof'
docker/run.bash nest -- 'RESULTS_ROOT=/work/outputs python3 -B -m experiments.rak benchmark reach_kinematic --arm tiago4 --shard 0/30'
```

The run is in `outputs/ring_attractor_kinematics/reach_kinematic/`. To see the model move an arm in the browser, run
`docker/run.bash sim -- 'python3 -B -m rak_inference simulator --chain tiago7'` (train `tiago_7_dof` first).
To try any other experiment in the same way, see [experiments](experiments/README.md#try-an-experiment-first).

## Reproduce the paper

Every result is already in `results/`, so **step 3 alone redraws every figure**. To make the results again, run the steps
in order from the repository root. Runs resume where they stopped and show their progress. The commands below write to
`results/`, and a run that is already complete there is not run again: to make it again, set `RESULTS_ROOT` or move the stored
file away first. Times are for an AMD Ryzen 9 7900X (12 cores) with 32 GB of RAM and an RTX 4070 Ti.

**1. Train the RAK networks.** `trained/` is not in Git; the plain copies in [weights/](weights/README.md) are for other
simulators and chips, not for these experiments.

```bash
docker/run.bash nest -- 'python3 -B -m rak_training train all'       # every network
docker/run.bash nest -- 'python3 -B -m rak_training verify all'      # optional: is trained/ exactly the build?
docker/run.bash nest -- 'python3 -B -m rak_training calibrate all'   # optional: measure the decoders again (~75 min; they are stored)
```

**2. Run the experiments.**

| Figures | Experiment | Command | Time | Needs | Output in `results/` |
|---|---|---|---|---|---|
| 1a, 2–5, 7, supplementary | [The RAK model on TIAGo and the synthetic arm](experiments/rak/README.md) | `docker/run.bash nest -- 'python3 -B -m experiments.rak benchmark NAME'`; Gazebo runs and every NAME are in its README | minutes to hours each | CPU (8 threads) | `ring_attractor_kinematics/` |
| 1a, 3, 4c, d | [The baselines in Gazebo](baselines/README.md) | `nohup experiments/baselines/run.bash > /dev/null 2>&1 &` | ~1 h | CPU, GPU | `dls_ik/`, `ccd_ik/`, `mpc_nn_dynamics/`, `pets/`, `comparison/` |
| 5d | [One joint stuck, every controller](experiments/rak/README.md#gazebo) (after the two above) | `nohup experiments/baselines/run_stuck.bash > /dev/null 2>&1 &` | 2–3 h | CPU, GPU | `*/joint_loss_gazebo/` |
| 6a, b | [The RAK model on other robots](experiments/robots/README.md) | `nohup experiments/robots/run.bash ROBOT > /dev/null 2>&1 &` (`franka_fr3`, `ur5e`, `kangaroo`) | 1–3 h each | CPU | `robots/` |
| 6c, d | [Energy and latency](experiments/energy/README.md) | `sudo experiments/energy/host.bash prepare`, then `nohup experiments/energy/run_all.bash > /dev/null 2>&1 &` | 6–7 h | an idle CPU with RAPL, sudo | `energy/` |
| 6c, d, supplementary | [The NEST step](experiments/supplementary/resolution/README.md) (after energy) | `nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &` | ~11 h | an idle CPU with RAPL, sudo | `supplementary/resolution/` |
| — | [Checks of the derivations](experiments/supplementary/derivations/README.md) | `docker/run.bash nest -- 'python3 -B experiments/supplementary/derivations/verify.py'` | ~3 min | CPU | none (printed) |

After the energy and NEST-step runs, put the machine back with `sudo experiments/energy/host.bash restore`. Nothing else may
run at the same time as those two. Gazebo and MuJoCo use several cores each, so run the other simulator experiments one
after another unless the machine is idle. `python3 -m benchmark status --watch 60` shows every TIAGo run; the robot, energy
and NEST-step experiments have their own `status` command.

**3. Draw every figure** into `analysis/figures/`, with the numbers behind each panel in `analysis/source_data/`:

```bash
docker/run.bash nest -- 'python3 -B -m analysis all'                 # every figure (about 1 min)
python3 -B -m analysis architecture_alt_pdf                          # on the host: Fig. 1's PDF and PNG (Chrome, Poppler)
docker/run.bash nest -- 'python3 -B -m analysis figure fig4'         # or one figure; the names: python3 -m analysis list
```

[analysis/README.md](analysis/README.md) lists every figure, the results it reads and its panel data.

### What to expect when you run it again

- **Kinematic arm:** the RAK runs depend on the NEST version, the kernel seed and the thread count. Keep the model image
  (NEST 3.4) and 8 threads.
- **Gazebo and MuJoCo:** the simulators vary between runs, so errors and the number of targets reached can change slightly.
- **Energy and time:** these depend on the CPU and what else is running. The RAK results in Fig. 6c, d are the NEST-step
  study's 0.1 ms runs, on NEST 3.10 compiled for the CPU (the fast image). The RAK files in `results/energy/` are earlier
  runs on NEST 3.4 and are not drawn.
- **Time to reach:** score new reaching runs as the stored ones before comparing times ([benchmark](benchmark/README.md#the-reaching-task)).

## Repository layout

```
docker/            the images, and run.bash, which starts every container
robots/            every robot: its arm (from the URDF), simulator image and set-up picture
rak_robot_config/  one folder per RAK network: config.yaml, and trained/ once trained
rak_training/      the RAK model's architecture, its calibration and training
rak_inference/     running a trained network, the closed loop, the browser simulator
baselines/         DLS IK, CCD IK, NN dynamics + MPC, PETS (and the Jacobian transpose)
benchmark/         the task, the closed loop, the simulated arms, scoring and statistics
experiments/       every experiment: its settings, runner and README
analysis/          every figure, and the numbers behind each panel
results/           every stored result
weights/           the trained networks in a plain form, for SpiNNaker2 and other simulators or chips
presentation/      the poster (LaTeX, for Overleaf) and the videos
```

Each folder has its own README. To add a robot, see [robots](robots/README.md#adding-a-robot).

## Code conventions

* Imports only at the top of a module. NEST, ROS and PyTorch are imported only by the modules that need them; each command
  line loads its command's module by name, so one command's imports never slow down or break another.
* `benchmark/` never imports a model. The models (`rak_training`, `rak_inference`, `baselines/`) import `benchmark/` and
  not each other, except that the RAK model uses DLS IK and the Jacobian transpose as exact-loop references
  (`rak_training/model/rules/references.py`).
* `benchmark/geometry/`, `rak_training/model/neurons/`, `network/*_wiring.py` and `rules/` run without NEST.

## References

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

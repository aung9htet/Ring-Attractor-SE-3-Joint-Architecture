# baselines: the controllers the RAK model is compared with

| Package | Model | What it is |
|---|---|---|
| `dls_ik/` | **DLS IK** | Standard inverse kinematics by damped least squares: every tick, the smallest joint step that makes the remaining turn and move, from the measured joint angles and the true geometry. Reactive, exact, no neurons, no internal model. |
| `ccd_ik/` | **CCD IK** (Wang & Chen 1991; Kenwright 2012) | Cyclic coordinate descent: every tick each joint in turn, wrist to base, is turned by the closed-form angle that brings the hand closest to the goal, until the hand is at the goal; the arm then steps toward that solution. Reactive, exact. |
| `mpc_nn_dynamics/` | **NN dynamics + MPC** (Nagabandi et al., ICRA 2018) | A neural-network model of how the arm responds to joint steps, learned from data, with model-predictive control by random shooting. |
| `pets/` | **PETS** (Chua et al., NeurIPS 2018) | An ensemble of probabilistic neural-network models of the arm's response, with model-predictive control by the cross-entropy method. |
| `learned_dynamics/` | | What the two learned baselines share: data, model, training, planner, controller, the protocol and command line. |
| `jacobian_transpose_ik/` | Jacobian transpose | The gradient of the task error; an exact-loop reference beside the RAK model's trials and in the simulator (no benchmark of its own). |

Each has its own command line: `python3 -B -m baselines.<name> …`. They run on the shared benchmark (`benchmark/`).

## Running the baselines

These fill the baseline rows of the paper's Fig. 3b: every model on the same 30 pairs of the 7-DoF TIAGo arm in Gazebo.
Gazebo takes one run at a time. Estimated times are for this machine.

**Everything in one command**, in the background, with logs to follow:

```bash
nohup experiments/baselines/run.bash > /dev/null 2>&1 &
tail -f experiments/baselines/logs/tiago_*.log
```

It uses the machine fully but changes nothing about how a run is measured (Gazebo's physics settings stay as they were):
DLS IK and CCD IK, NN dynamics + MPC, and PETS run at the same time, each in a Gazebo of its own; each learned model trains
in one Gazebo (its rounds depend on each other) and then splits its 30 test reaches over 3 Gazebos (`SHARDS=3`; the
summary puts them back together); then the comparison. It starts and stops its Gazebo containers (`tiago-bl-*`) itself.
Each model has its own log (`experiments/baselines/logs/tiago_reactive.log`, `experiments/baselines/logs/tiago_mpc_nn_dynamics.log`, `experiments/baselines/logs/tiago_pets.log`), with one
line per trial or training episode and a heartbeat every minute. Run it again after a stop and every step goes on where
it stopped. On this machine it takes about 1 hour (one after the other it took about 8). The steps one by one:

**1. DLS IK and CCD IK** (model image):

```bash
docker/run.bash gazebo up rak-gazebo
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m baselines.dls_ik reach --plant gazebo'    # ~0.5 h
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m baselines.ccd_ik reach --plant gazebo'    # ~0.5–1 h
docker/run.bash gazebo down rak-gazebo
```

**2. The learned baselines** (baselines image, GPU):

```bash
docker/run.bash gazebo up rak-gazebo-gpu --image baselines --cuda
docker/run.bash gazebo exec rak-gazebo-gpu -- 'python3 -B -m baselines.mpc_nn_dynamics all --plant gazebo'   # ~2–3 h
docker/run.bash gazebo exec rak-gazebo-gpu -- 'python3 -B -m baselines.pets all --plant gazebo'              # ~4–5 h
docker/run.bash gazebo down rak-gazebo-gpu
```

`all` runs the three steps in order; each can be run on its own (`collect`, `train`, `reach`) and each resumes where it
stopped; `reach --shard i/n` runs every n-th test pair from the i-th on, so several Gazebos can share them. Planning takes
about 4 ms per tick for NN dynamics + MPC and about 75 ms for PETS on an RTX 4070 Ti (every predicted step of every rollout
is scored in one batch).

**3. Side by side:**

```bash
docker/run.bash nest -- 'python3 -B -m benchmark compare reach_gazebo'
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

Both learned baselines follow one protocol (`baselines/learned_dynamics/protocol.py`), so that they differ only where their papers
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

| | NN dynamics + MPC (`baselines/mpc_nn_dynamics/config.py`) | PETS (`baselines/pets/config.py`) |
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

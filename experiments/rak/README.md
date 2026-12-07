# experiments/rak: the RAK model's experiments on TIAGo (Figs. 2–5 and the supplementary figures)

Every RAK run of Figs. 2–5 is one benchmark here: `python3 -B -m experiments.rak benchmark NAME [options]` (in the model
image: `docker/run.bash nest -- '…'`; `reach_gazebo` and `joint_loss_gazebo` beside a Gazebo, below). Each loads its
network from `rak_robot_config/` (`rak_inference.model.load_network`: the arm, the method and the build options pick the
folder; train it first: `python -m rak_training train all`) and writes `results/ring_attractor_kinematics/<benchmark>/`.

## How each result was produced

Times are wall times on 8 NEST threads on a 24-core machine; keep 8 threads (the thread count changes NEST's random
streams). Each command writes the run files and the benchmark's `summary.json` in `results/<model>/<benchmark>/`;
`summarise NAME` recomputes a summary from its run files. Run every command from the repository root.

## RAK model (`results/ring_attractor_kinematics/`)

**Calibration** (stored in `rak_training/calibration/artifacts/`; optional, ~75 min):

```bash
docker/run.bash nest -- 'python3 -B -m rak_training calibrate all'
```

| Benchmark folder | Question | Command (inside `docker/run.bash nest -- '…'`) | Runs | Wall |
|---|---|---|---|---|
| `screening/` | Which orientation source is worth a spiking build? Exact loop, every source, swept lag, cue noise and gain | `python3 -B -m experiments.rak benchmark screening` | 1 (8,640 cases) | 4 min |
| `held_pose/` | The forward network at rest: 30 held poses on 12 arms | `… benchmark held_pose` | 12 | ~1 h |
| `held_pose_neuron_loss/` | The same poses under diffuse neuron loss: every class at 5–30%, each class alone at 10%, lesion seeds 1–3 | `… benchmark held_pose_neuron_loss` | 21 | ~2 h |
| `moving_estimate/` | The forward network while the arm moves: four paths, three methods; then one shared path at three speeds | `… benchmark moving_estimate`, then `… benchmark moving_estimate --condition common` | 7 | ~1.5 h |
| `reach_kinematic/` | Closed-loop reaching on the kinematic plant: 30 pairs each on the 7-DoF TIAGo arm, the synthetic 7-DoF arm and the 4-DoF TIAGo arm (position) | `… benchmark reach_kinematic` (seed 1), `… --variant predictive_encoding`, `… --variant observer`; seed repeats `… --arm tiago7 --seed 2` and `--seed 3`, each also with `--variant predictive_encoding` | 12 | 1–4.5 h each |
| `reach_pole/` | Goals near the lift-pitch-yaw pole (20 pairs, \|pitch\| > 75°) | `… benchmark reach_pole`, `… --variant observer` | 4 | 2–3 h each |
| `reach_gain/` | Loop gain κ = 1.5 and 2 | `… benchmark reach_gain --condition kappa=1.5` (and `kappa=2`), each with the three variants | 6 | 3.5–6 h each |
| `reach_disturbance/` | A 0.3 rad push of one joint at 2 s; a 100 pA noise current (20 pairs) | `… benchmark reach_disturbance`, `… --variant observer` | 4 | ~2.7 h each |
| `reach_workspace/` | Where in the workspace the error is larger (draft Fig. 7): 2 pose goals in every reachable cell of 60 directions × 3 distance shells around the shoulder, chosen so the hand orientations (lift, pitch, yaw ranges) spread evenly at every distance, then more until every cell of Fig. 7's orientation table (shell × lift × pitch × yaw range) has at least 4 (327 pairs, TIAGo 7-DoF, kinematic plant; `benchmark/targets.py`) | `… benchmark reach_workspace` | 1 | ~9 h |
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

## DLS IK, CCD IK, NN dynamics + MPC, PETS

See [baselines/README.md](../../baselines/README.md). Their results appear in `results/dls_ik/reach_gazebo/`,
`results/ccd_ik/reach_gazebo/`, `results/mpc_nn_dynamics/` and `results/pets/` once run;
`results/comparison/reach_gazebo.json` puts every model side by side.

## Gazebo

Start a Gazebo with the TIAGo in the background, run beside it, and stop it when done:

```bash
docker/run.bash gazebo up rak-gazebo                     # add --image baselines --cuda for the learned baselines
docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m experiments.rak benchmark reach_gazebo'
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
nohup experiments/baselines/run_stuck.bash > /dev/null 2>&1 &
python3 -m benchmark status --stuck --watch 60    # one line per controller: done / running / stopped / waiting
tail -f experiments/baselines/logs/stuck*.log                                    # one line per trial
```

It runs the RAK model and the RAK model with predictive encoding (`benchmark joint_loss_gazebo --condition lock --onset 0`, with
`--variant predictive_encoding` for the second), DLS IK and CCD IK (`reach --plant gazebo --stuck`) at the same time,
then NN dynamics + MPC and PETS (`reach --plant gazebo --stuck`, with their stored trained models), each over
`SHARDS` Gazebos (default 3), and redraws Fig. 5. Every step resumes where it stopped. Any one of them can be run on its
own beside a Gazebo, e.g. `docker/run.bash gazebo exec rak-gazebo -- 'python3 -B -m baselines.dls_ik reach --plant gazebo --stuck'`.

# rak_tiago_inference: the RAK model for TIAGo (1–7 joints) as a fixed spiking network, towards SpiNNaker2

This folder holds the RAK model for TIAGo's arm with 1 to 7 joints, exported as **fixed spiking networks**. Each DoF
has two files that contain everything the network needs. A reference runner uses **only those two files** to reach
with TIAGo in Gazebo or on a kinematic arm. It is the starting point for running the model on SpiNNaker2 and measuring
its energy efficiency there; the SpiNNaker2 side is not implemented here.

## The idea in one paragraph

All learning-like work happens once, at **set-up**: calibration and decoders become synaptic weights and bias
currents when this repository builds the network. After that the network is **static and fully spiking**: no weight
changes and no switching during a run. Each 50 ms control **tick**, the host does three things:
1. **encode:** write the joint angles and the goal into the network's input spike rates and currents;
2. **step:** let the network run for 50 ms;
3. **decode:** read the output spike counts as each joint's next target angle.

On SpiNNaker2, step 2 is the chip. Steps 1 and 3 are small host computations at the boundary.

## What is here

| DoF n | Chain | Task | Neurons | Synapses | `weights.npz` |
| --- | --- | --- | --- | --- | --- |
| 1 | `tiago1` | position | 18,613 | 27,290,532 | 16 MB |
| 2 | `tiago2` | position | 23,007 | 28,249,496 | 18 MB |
| 3 | `tiago3` | position | 29,241 | 29,792,220 | 21 MB |
| 4 | `tiago4` | position | 35,995 | 31,297,304 | 23 MB |
| 5 | `tiago5` | position | 39,806 | 32,053,608 | 24 MB |
| 6 | `tiago6` | pose | 58,098 | 36,353,712 | 32 MB |
| 7 | `tiago7` | pose | 69,178 | 38,472,696 | 36 MB |

`tiago{n}` is TIAGo's first n arm joints (`arm_1_joint` …), from the robot's URDF. With six joints or more the hand is
asked for the full pose (orientation and position); below that, the position only. The synapse count is large even
for one joint because the three position sheets that encode the hand position dominate it.

```
rak_tiago_inference/
  configs/tiago{n}/config.json   readable: arm, task, timing, neuron models, node groups, inputs, outputs (with the formulas)
  configs/tiago{n}/weights.npz   every node and every synapse (Git LFS)
  export.py      makes the two files (this repository's model builds the network; NEST reads it back)
  network.py     ExportedNetwork: the network from the two files alone; encode / step / decode   <- the SpiNNaker2 swap-point
  loop.py        that network as the controller of this repo's closed loop; plant = TIAGo in Gazebo or the kinematic arm
  run.py         30 reaches per DoF, resumable, with a progress bar -> results/tiago{n}_<plant>.json
  check.py       is the export complete? the rebuilt network against the original, same inputs
  tests/         the ring codes equal the model's; every config matches its weights
```

## The files

### `config.json`

- **`arm`:** joint names, limits, circular flags, the arm's reach (m).
- **`task`, `ik_design`:** what the hand is asked for, and every task setting.
- **`timing`:**
  - tick 50 ms;
  - NEST resolution 0.1 ms;
  - every synaptic delay 1.0 ms.
- **`nest`:** version, kernel seed 1, 8 threads (the Poisson trains depend on these).
- **`models`:** node models and their per-node parameters (below). **`groups`:** runs of node ids per model.
- **`inputs`:**
  - **`joint_rings`:** per joint, the ids of its 200 input Poisson generators and of the ring neurons they drive, and the ring's angle map;
  - **`goal_rings`** (pose only): the same for yaw, pitch, lift;
  - **`goal_sources`** and **`workspace`:** the goal-position input;
  - **`stimulus`:** the rate law and the input weight.
- **`outputs`:** per joint, the **written goal ring** (200 neurons), its recorder, its angle map and the decoding law.

### `weights.npz`

- **`node_model`:** for every node, in id order (ids start at 1), the index of its model in the sorted model names.
- **`param/<model>/<name>`:** the parameter of every node of that model, in id order.
- **`indptr`, `target`, `weight`, `receptor`:** every synapse in CSR form by source:
  - the synapses of source id `s` are `target[indptr[s-1]:indptr[s]]`;
  - `weight` in pA (float32; NEST holds float64);
  - `receptor` is the port (1–3) of the multisynapse neurons, 0 elsewhere;
  - every delay is 1.0 ms (`timing.delays_ms`; a `delay` array is written only if they ever differ).
- **`goal_source_<i>/gain_x`, `/bias`:** the goal-position encoder of axis i (pA).

## What goes on the chip

- **Neurons:** leaky integrate-and-fire with **alpha-shaped current synapses**, as NEST's `iaf_psc_alpha`:
  - membrane: `C_m dV/dt = -(C_m/tau_m) (V - E_L) + I_syn + I_e`;
  - spike at `V >= V_th`, then `V = V_reset` for `t_ref`;
  - each input spike of weight w adds a current `w (e t / tau_syn) exp(-t / tau_syn)`, with `tau_syn_ex` for w > 0 and `tau_syn_in` for w < 0.
- **Neuron types:**
  - 55,354 `iaf_psc_alpha` (7 DoF);
  - 13,824 `iaf_psc_alpha_multisynapse`: the position sheets. These are the same model, but with 3 receptor ports (1–3), each with its own `tau_syn` (20, 27, 50 ms), chosen per synapse by `receptor` (0 for the plain neurons).
- **Values that occur** (7 DoF):
  - `E_L` = `V_reset` = 0 mV;
  - `V_th` 0.8 to 15 mV;
  - `tau_m` 7.04 to 50 ms;
  - `t_ref` 0 or 2 ms;
  - `C_m` 250 pF, or 3.96e6 pF, a very large capacitance that makes those neurons integrate slowly;
  - `tau_syn` 5 to 100 ms;
  - `V_min` −∞ (no lower bound);
  - every neuron also has its own `I_e` (bias, pA) and starting `V_m`.
- **Never-firing neurons:** some neurons have `V_th` = 1e12 mV. They are silenced parts of the model that never fire, so they and their synapses can be left off the chip.
- **Synapses:** static, as exported. Every delay is 1 ms.
- **Input generators:** 2,000 Poisson generators (7 DoF), all inputs: their rates are set by the host every tick (0 at start).

## What the host does each tick (the formulas are also in `config.json`; `network.py` implements them)

- **Encode joint angles.** For each joint k, find its ring position p = `position(map, q_k)`:
  - circular ring: `(q mod 2π) / 2π · size`;
  - bounded ring: the angle's place between `lower` and `upper`, on an arc of `round(0.7 · size)` indices centred on the ring.

  Then set its 200 generators to a window of 11 neurons at 200 Hz centred at p. For a fractional p, blend the two nearest windows. Each generator drives its ring neuron with weight 4,500 pA.
- **Encode the goal orientation** (pose only): the same for the goal's yaw, pitch and lift on the three goal rings.
- **Encode the goal position:**
  1. `x = clip((goal − centre) / radius, −1, 1)` per axis;
  2. each neuron of that axis' goal source gets `I_e = gain_x · x + bias`.

  This is set only when x changes.
- **Decode:**
  1. per joint, count each written-goal neuron's spikes in this tick and sum over the last 3 ticks (`goal_window_ticks`);
  2. the target is the angle at the centre of that activity (population vector, read on the arc side of a bounded ring);
  3. a silent ring means: keep the joint where it is.

The travelling goal (the goal moved toward the final one at 1 rad/s and 0.3 reach/s) and the arm's motion are this
repository's closed loop (`reaching_benchmark.closed_loop`). They are the same for any back end.

## Is the export complete? (`check`)

The original network (built by this repository) and the network rebuilt from the two files got the same 40 ticks of
input: 20 holding test pair 0's start, then 20 toward its goal. Their outputs:

| DoF | Written-goal spikes, original / exported | Largest target difference (after tick 3) |
| --- | --- | --- |
| 1 | 3,880 / 3,878 | 0.0015 rad (0.08 ring index) |
| 2 | 7,210 / 7,209 | 0.0011 rad (0.06) |
| 3 | 11,818 / 11,818 | 0.0017 rad (0.05) |
| 4 | 14,938 / 14,924 | 0.0137 rad (0.43) |
| 5 | 19,381 / 19,381 (identical) | 0 |
| 6 | 23,220 / 23,221 | 0.0143 rad (0.48) |
| 7 | 27,544 / 27,535 | 0.0033 rad (0.13) |

All pass: every target agrees within one ring index. The small differences come from storing the weights as float32,
which moves a few spikes by a step. A SpiNNaker2 port with fixed-point weights should expect differences of the same
kind. The exported 7-DoF network also reached with TIAGo in Gazebo: test pair 0, 195 mm → 8.5 mm, reached.

## Run it (now, with NEST and the TIAGo simulator)

Everything runs in this repository's model image (NEST, ROS Noetic, Gazebo 11 with TIAGo):

```bash
docker/run.bash nest -- 'python3 -B -m rak_tiago_inference export --dof 1-7'       # ~30 min; writes configs/ (already done)
docker/run.bash nest -- 'python3 -B -m rak_tiago_inference check --dof 1-7'        # the table above
docker/run.bash nest -- 'python3 -B -m rak_tiago_inference reach --dof 7 --plant light'      # kinematic arm, 30 reaches

docker/run.bash gazebo up tiago                                                     # TIAGo in Gazebo, in the background
docker/run.bash gazebo exec tiago -- 'python3 -B -m rak_tiago_inference reach --dof 7 --plant gazebo'
docker/run.bash gazebo down tiago
python3 -m rak_tiago_inference status --watch 60                                     # one line per DoF: done / running / ...
docker/run.bash nest -- 'python3 -B -m unittest discover -s rak_tiago_inference/tests -t .'
```

Options of `reach`:
- `--dof 1-7`, `2,4,7` or one number;
- `--pairs 30`, `--shard i/n` (several Gazebos), `--max-minutes M`.

With fewer than 7 joints in Gazebo, TIAGo's other arm joints hold where they are.

## Moving to SpiNNaker2

1. **Load the network:** read `weights.npz` and map every node and synapse onto the chip.
   - **Leave off:** the spike recorders, apart from the written goal rings' (`outputs`); they only count spikes. Also the neurons with `V_th` = 1e12, which never fire.
   - **Must match NEST:** alpha-shaped synaptic currents, the multisynapse receptor taus, and refractoriness.
   - **Can be cast:** weights, currents and voltages to the chip's fixed-point formats, within its ranges. `C_m` = 3.96e6 pF with small weights means slow integration; check the chip's precision there.
2. **Write a `SpiNNaker2Network`** with the same three calls as `network.ExportedNetwork`:
   - `encode`: set the input generators' rates and the goal sources' `I_e`. On the chip these may become spike sources or rate-coded inputs;
   - `step`: run 50 ms;
   - `counts` / `decode`: read the written goal rings' spikes.

   Hand it to `loop.ExportedLoop`. The TIAGo simulator, the 30 test reaches and the results stay as they are, so its reaches compare directly with NEST's.
3. **Energy:** per tick, the network's spike count and synaptic events are what the chip spends energy on. NEST's spikes per second are in the repository's `results/ring_attractor_kinematics/cost/`. Comparing the same reaches on NEST and SpiNNaker2 gives energy per reach.

## Git LFS (the weights)

`configs/**/weights.npz` are stored with Git LFS (`.gitattributes` in this folder). Install it once, before adding or
cloning: `sudo apt install git-lfs && git lfs install`. All seven files together are about 170 MB, well inside
GitHub's free LFS allowance (1 GB storage, 1 GB download a month). Without LFS, `export` regenerates them in about
30 minutes.

# rak_inference: running a trained RAK network

`rak_inference` runs a network of `rak_robot_config/<name>/` from its `trained/` files alone: the recorded build is
replayed into NEST (the same network, node for node and connection for connection), and the state for running is put
back on those nodes. Nothing is built or calibrated again. `python -m rak_training verify NAME` checks it.

```
rak_inference/
  model.py        RakModel: the parent every use of the model goes through; load_network (what the experiments call)
  load.py         replay the recorded build, restore the state for running
  session.py      the closed-loop controller: PoseIkSession (the full network), LeanSession (the lean loop)
  settings/       how a network is run: paper.yaml (NEST 0.1 ms, 8 threads, the model image), resolution_*.yaml
  simulator/      the browser demo: python -m rak_inference simulator [--chain tiago7] [--gazebo] [--stub]
```

## `RakModel`

```python
from rak_inference.model import RakModel
model = RakModel("tiago_7_dof", "paper", seed=1)          # rak_robot_config/tiago_7_dof, settings/paper.yaml
session = model.session(robot)                           # the full network as the closed loop's controller
q_targets = model.tick(q, goal_lpy, goal_position)       # or the lean loop: encode, step, decode
lesion = model.silence(joint=2, site="motor"); model.restore(lesion)
```

- **full** (`model.network`, `model.session()`): the network with everything it reads every tick (the turn, the offset,
  the shares, every ring and sheet, the read-outs). Every experiment of the paper runs it.
- **lean** (`encode`, `step`, `decode`, `tick`): the joint angles and the goal in, the joint targets out, and nothing
  else read. The same writes and the same simulation as the full step, so the same joint targets (verify checks it,
  tick by tick). The energy runs use it, and it is the reference for other hardware.

**Inference settings** (`settings/<name>.yaml`) say how a network runs, not what it is: NEST's step (`resolution_ms`),
the threads (a number, or `tuned`: the resolution study's tune step chose them), and the Docker image with the NEST to
use (`model`: the paper's NEST, `fast`: NEST 3.10 built for this CPU, `docker/Dockerfile.nest_fast`). The kernel seed
is a run's own (it sets only the random input trains).

## Towards SpiNNaker2

The trained networks are in [weights/](../weights/README.md) in a plain form for another simulator or the chip: how to
get them, read them and check them is there. `python -m rak_training export NAME` writes one again.

- `config.json` (readable): the arm and task, timing, neuron models and their parameters, every group of nodes, and the
  inputs and outputs with how to encode and decode them.
- `weights.npz`: every node (model, per-node parameters, in id order; ids start at 1), every synapse in CSR form by
  source (`indptr`, `target`, `weight` in pA, float64 as NEST holds them; `delay` and `receptor` where they vary),
  and the goal-position encoders (`goal_source_<i>/gain_x`, `/bias`).

| Network | Task | Neurons | Synapses |
| --- | --- | --- | --- |
| `tiago_1_dof` | position | 18,613 | 27,290,532 |
| `tiago_2_dof` | position | 23,007 | 28,249,496 |
| `tiago_3_dof` | position | 29,241 | 29,792,220 |
| `tiago_4_dof` | position | 35,995 | 31,297,304 |
| `tiago_5_dof` | position | 39,806 | 32,053,608 |
| `tiago_6_dof` | pose | 58,098 | 36,353,712 |
| `tiago_7_dof` | pose | 69,178 | 38,472,696 |

The synapse count is large even for one joint because the three position sheets that encode the hand position
dominate it. A port implements the lean loop's three calls on the chip: **encode** (host: joint angles and goal into
input rates and currents), **step** (the chip: 50 ms of the network), **decode** (host: output spikes into joint
targets). The travelling goal and the arm's motion are this repository's closed loop (`benchmark.closed_loop`), the
same for any back end.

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
- **Synapses:** static, as trained. Every delay is 1 ms.
- **Input generators:** 2,000 Poisson generators (7 DoF), all inputs: their rates are set by the host every tick (0 at start).

## What the host does each tick (the formulas are also in `weights/NAME/config.json`; `RakModel.encode` / `decode` implement them)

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
repository's closed loop (`benchmark.closed_loop`). They are the same for any back end.

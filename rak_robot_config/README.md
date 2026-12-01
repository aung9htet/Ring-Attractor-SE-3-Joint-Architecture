# rak_robot_config: one folder per RAK network

Every RAK network of this repository is one folder here. A folder holds:
- `config.yaml`: what network it is;
- after `rak_training`, `trained/`: everything needed to run it.

`rak_inference` runs a network from its folder alone.

## `config.yaml`

Only what differs from the defaults of `RobotConfig` (`rak_robot_config/__init__.py`):

| Field | Meaning | Default |
|---|---|---|
| `name` | the folder's name | (required) |
| `robot` | the robot, `robots/<robot>/robot.yaml` | (required) |
| `chain` | the arm, `<arm>_<n>_dof`: the robot's first n joints | (required) |
| `network` | `pose_ik`: the closed-loop pose IK; `forward`: the forward network alone (Figs. 2, 4) | `pose_ik` |
| `method` | how the network estimates the hand: `matrix` (the paper's default), `lead` (predictive encoding), `observer` | `matrix` |
| `task` | `pose`, `position`, or `default`: pose from six joints on, position below | `default` |
| `options` | build options: `noise_pa` (a noise current into every neuron), `level` (level cells on the forward network's sheets) | none |

How a network is run is not part of its configuration. That means the NEST step, the threads, the NEST kernel seed (it
only sets the random input trains) and the NEST image. Those are inference settings (`rak_inference/settings/`), so any
configuration runs with any settings.

## `trained/`

Written by `python -m rak_training train NAME`:

| File | What it holds |
|---|---|
| `network.npz`, `network.json` | every NEST call of the build, in order, at full precision: nodes and their parameters, connections (source, target, weight, delay, receptor) |
| `groups.json` | every named group of neurons and its node ids: input and output rings, sheets, read-out cells, the classes that can be silenced |
| `state.pkl` | the Python state a build leaves, which `rak_inference` puts back on the replayed network: how to encode inputs and decode outputs |
| `manifest.json` | the code version, the calibration it was built with, the NEST version, and a hash of every file |

## Adding a robot

1. `robots/<robot>/robot.yaml`: the arm from the robot's URDF (copy one and edit it). Add `docker/` if the robot needs its own simulator image.
2. `rak_robot_config/<robot>_<n>_dof/config.yaml`: `name`, `robot`, `chain`, and a description.
3. `docker/run.bash nest -- 'python3 -B -m rak_training train <robot>_<n>_dof'`.
4. `docker/run.bash nest -- 'python3 -B -m rak_training verify <robot>_<n>_dof'`.

Then every experiment can run it by name.

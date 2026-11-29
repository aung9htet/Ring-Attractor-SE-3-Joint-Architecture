# rak_training: making a RAK network

Everything that turns a configuration (`rak_robot_config/<name>/config.yaml`) into a network ready to run
(`rak_robot_config/<name>/trained/`). Run it in the model image: `docker/run.bash nest -- 'python3 -B -m rak_training …'`.

```
rak_training/
  model/          the RAK model's architecture: neurons/ (LIF, tuning, ring and sheet layouts), spiking/ (populations,
                  rings, sheets in NEST), network/ (the wiring, the forward network, the pose IK network, factory.py:
                  the builders), rules/ (the cascade, the observer, the exact references), config.py (every design constant)
  calibration/    the decoders every network is built with, measured in NEST once (artifacts/: robot-independent)
  train.py        Trainer: the parent every configuration uses (build, record, save)
  record.py       RecordingBackend: every NEST call of a build, in order, at full precision; replay
  state.py        the Python state a build leaves, saved for running (state.pkl)
  verify.py       is trained/ exactly the build? (every connection, every output of 60 ticks, the lean loop)
  export.py       trained/ in a plain form for other hardware (trained/export/)
```

## Commands

| Command | What it does | Time |
| --- | --- | --- |
| `calibrate {value_populations \| bounded_readouts \| sheet_anchor \| ramp_readout \| shift_cells \| observer \| all}` | measure the decoders in NEST (stored in `calibration/artifacts/`; optional: they are in the repository) | ~75 min (all) |
| `train NAME [NAME ..] \| all` | build each network and save `trained/` | 1–4 min each |
| `verify NAME [NAME ..] \| all` | build it again, load `trained/` in another process, and compare every connection and every output of 60 ticks of moving inputs (and the lean loop's joint targets) | 5–20 min each |
| `export NAME [NAME ..] \| all` | write `trained/export/` (rak_inference/README.md: "Towards SpiNNaker2") | ~3 min each |

## What training is

1. **The calibration** (once, for every robot): `calibration/` measures in NEST how each kind of neuron population
   encodes and decodes values. The decoders are stored in `calibration/artifacts/`.
2. **The build** (per configuration, `Trainer.build`): the arm's geometry (`robots/<robot>/robot.yaml`) and the task
   are wired into the network with those decoders (`model/network/factory.py`: `build_pose_ik` or `build_forward`).
   Weights, bias currents and starting potentials are computed here; every random start is seeded in NumPy, so the
   build does not depend on NEST's kernel seed or thread count.
3. **The record** (`Trainer.save`): every NEST call of the build in order (`network.npz`, `network.json`), the state for
   running (`state.pkl`), every named group of neurons (`groups.json`) and a manifest (code version, calibration, NEST
   version, hashes).

After that the network is fixed: nothing in it changes while it runs, except what an experiment does on purpose (a
lesion silences named groups; `rak_inference.RakModel.silence`).

A new robot needs no code here: `rak_robot_config/README.md` ("Adding a robot"). A configuration that needs something
the default build does not do overrides one method of `Trainer`.

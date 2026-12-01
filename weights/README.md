# weights: the trained RAK networks

The trained networks in a plain form, for SpiNNaker2 and any other simulator or chip. You need only Python 3 and NumPy
to read them, not NEST, Docker or the rest of this repository.

| Folder | Robot | Task | Where it is used in the paper |
|---|---|---|---|
| `tiago_1_dof` … `tiago_5_dof` | TIAGo, its first 1–5 joints | position | Fig. 6c (energy and time) |
| `tiago_6_dof` | TIAGo, its first 6 joints | pose | Fig. 6c |
| `tiago_7_dof` | TIAGo, all 7 joints | pose | the main model (Figs. 1, 3, 5 and 6) |
| `franka_fr3_7_dof` | Franka Research 3 | pose | Fig. 6b |
| `ur5e_6_dof` | UR5e | pose | Fig. 6b |
| `kangaroo_left_4_dof` | Kangaroo, left arm | pose | Fig. 6b |

These are the default networks, without predictive encoding.

## Get them

They are ordinary files in this repository (no Git LFS), so a normal `git clone` includes them. To get only this folder
and the few files at the top of the repository:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/aung9htet/Ring-Attractor-SE-3-Joint-Architecture.git
cd Ring-Attractor-SE-3-Joint-Architecture
git sparse-checkout set weights
python3 weights/load.py --check         # every file: checksum, sizes and node ids
```

For another branch, add `--branch NAME` to `git clone`.

## Read one

```bash
python3 weights/load.py                 # the networks here
python3 weights/load.py tiago_7_dof     # what is in one
```

```python
import sys; sys.path.insert(0, "weights")
from load import Network

net = Network("tiago_7_dof")
net.config["inputs"], net.config["outputs"]       # what goes in and out, and how to encode and decode it
net.nodes("iaf_psc_alpha")                        # the node ids of one model
net.parameters("iaf_psc_alpha")["V_th"]           # one value per node of that model, in the same order
target, weight, receptor = net.synapses_from(1)   # every synapse that leaves node 1
```

Once it is open, the 7-DoF network takes about 0.6 GB of memory.

## What is in a folder

- **`config.json`** (readable): the arm and task, the timing, the neuron models and their parameters, the groups of nodes,
  and the inputs and outputs with how to encode and decode them.
- **`weights.npz`** (`numpy.load` opens it):

| Array | What it holds |
|---|---|
| `node_model` | each node's model, as an index into the sorted names of `config.json`'s `models` |
| `param/<model>/<name>` | one value per node of that model, in the order of the node ids (mV, ms, pF, pA; generator rates in Hz). `tau_syn` has one row per node, with a value for each receptor port |
| `indptr`, `target`, `weight` | the synapses, grouped by source (CSR). Those of node `i` are `target[indptr[i-1]:indptr[i]]`. Weights are in pA (float64, as in NEST) |
| `receptor` | each synapse's receptor port (0 for neurons with a single input) |
| `delay` | only if the delays differ. Otherwise every delay is the one in `config.json` (`timing.delays_ms`) |
| `goal_source_<i>/gain_x`, `/bias` | the goal position's encoders (x, y, z) |

Node ids start at 1. They include the input generators and the spike recorders, not only the neurons.

## Run one on a chip

[Towards SpiNNaker2](../rak_inference/README.md#towards-spinnaker2) explains the neuron and synapse models, which neurons
never fire, and what the host does every 50 ms: encode the inputs, run the network for 50 ms, decode the joint targets.
`RakModel.encode`, `step` and `decode` ([rak_inference/model.py](../rak_inference/model.py)) do the same in NEST, so use
them as the reference. To compare energy and time with the CPU, see
[Comparing with SpiNNaker2](../experiments/energy/README.md#comparing-with-spinnaker2).

## Make them again

Only needed for a new or changed network. This uses the Docker image:

```bash
docker/run.bash nest -- 'python3 -B -m rak_training train tiago_7_dof'
docker/run.bash nest -- 'python3 -B -m rak_training export tiago_7_dof'     # writes weights/tiago_7_dof/ and SHA256SUMS
```

To run a network in NEST with this repository, you need its `rak_robot_config/<name>/trained/` folder, not these files.
`train` makes it in a few minutes.

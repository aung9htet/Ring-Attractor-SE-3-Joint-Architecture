#!/usr/bin/env python3
"""Read a trained RAK network. Needs only Python 3 and NumPy (not NEST, Docker or the rest of this repository).

    python3 weights/load.py                     # the networks here
    python3 weights/load.py tiago_7_dof         # what is in one of them
    python3 weights/load.py --check             # check every file here (checksums, sizes, node ids)

    import sys; sys.path.insert(0, "weights")
    from load import Network
    net = Network("tiago_7_dof")
    net.config["inputs"], net.config["outputs"]          # what goes in and out, and how to encode and decode it
    net.model_of(1)                                      # a node's model ("iaf_psc_alpha", ...)
    net.parameters("iaf_psc_alpha")["V_th"]              # one value per node of that model, ordered by node id
    target, weight, receptor = net.synapses_from(1)      # every synapse that leaves node 1 (weights in pA)
"""

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def names():
    return sorted(n for n in os.listdir(HERE) if os.path.exists(os.path.join(HERE, n, "weights.npz")))


class Network:
    """One network: ``config`` (``config.json``) and ``arrays`` (``weights.npz``). Node ids start at 1."""

    def __init__(self, name):
        folder = os.path.join(HERE, name)
        if not os.path.exists(os.path.join(folder, "weights.npz")):
            raise ValueError("no network %s here (%s)" % (name, ", ".join(names())))
        self.name = name
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as stream:
            self.config = json.load(stream)
        with np.load(os.path.join(folder, "weights.npz")) as data:
            self.arrays = {key: data[key] for key in data.files}
        self.models = sorted(self.config["models"])

    def model_of(self, node):
        return self.models[int(self.arrays["node_model"][node - 1])]

    def nodes(self, model):
        """The ids of every node of one model, in order."""

        return np.flatnonzero(self.arrays["node_model"] == self.models.index(model)) + 1

    def parameters(self, model):
        """Every parameter of one model: an array each, in the order of ``nodes(model)``."""

        start = "param/%s/" % model
        return {key[len(start):]: value for key, value in self.arrays.items() if key.startswith(start)}

    def synapses_from(self, node):
        """Target ids, weights (pA) and receptor ports (0: the neuron's only input) of a node's outgoing synapses."""

        first, last = self.arrays["indptr"][node - 1], self.arrays["indptr"][node]
        receptor = self.arrays.get("receptor")
        return (self.arrays["target"][first:last], self.arrays["weight"][first:last],
                receptor[first:last] if receptor is not None else np.zeros(last - first, dtype=np.uint8))

    def problems(self):
        """What does not fit together (empty: nothing)."""

        a, c, out = self.arrays, self.config, []
        count, synapses = len(a["node_model"]), len(a["target"])
        if synapses != c["synapses"] or len(a["weight"]) != synapses:
            out.append("the number of synapses")
        if sum(c["models"][m]["count"] for m in self.models if m.startswith("iaf")) != c["neurons"]:
            out.append("the number of neurons")
        if len(a["indptr"]) != count + 1 or a["indptr"][0] != 0 or a["indptr"][-1] != synapses or np.any(np.diff(a["indptr"]) < 0):
            out.append("indptr")
        if synapses and (a["target"].min() < 1 or a["target"].max() > count):
            out.append("a target that is not a node")
        if not np.all(np.isfinite(a["weight"])):
            out.append("a weight that is not a number")
        for model in self.models:
            if len(self.nodes(model)) != c["models"][model]["count"]:
                out.append("the number of %s nodes" % model)
        return out


def check():
    good = True
    with open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8") as stream:
        wanted = dict(reversed(line.split()) for line in stream if line.strip())
    for name in names():
        found = []
        for file in ("config.json", "weights.npz"):
            with open(os.path.join(HERE, name, file), "rb") as stream:
                if hashlib.sha256(stream.read()).hexdigest() != wanted.get("%s/%s" % (name, file)):
                    found.append("%s's checksum" % file)
        found += Network(name).problems()
        print("%-22s %s" % (name, "wrong: " + ", ".join(found) if found else "ok"), flush=True)
        good = good and not found
    missing = sorted({path.split("/")[0] for path in wanted} - set(names()))
    if missing:
        print("missing: " + ", ".join(missing))
    return good and not missing


def main():
    if "--check" in sys.argv[1:]:
        return 0 if check() else 1
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__)
        return 0
    if not sys.argv[1:]:
        print("\n".join(names()))
        return 0
    for name in sys.argv[1:]:
        net = Network(name)
        c = net.config
        print("%s: task %s, %s neurons, %s synapses, NEST step %g ms, control tick %g ms, delays %s ms" % (
            name, c["task"], format(c["neurons"], ","), format(c["synapses"], ","), c["timing"]["resolution_ms"],
            c["timing"]["tick_ms"], c["timing"]["delays_ms"]))
        for model in net.models:
            print("  %-28s %7d nodes" % (model, c["models"][model]["count"]))
        print("  inputs:  %s\n  outputs: %s" % (", ".join(c["inputs"]), ", ".join(c["outputs"])))
        print("  weights: %g to %g pA" % (net.arrays["weight"].min(), net.arrays["weight"].max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

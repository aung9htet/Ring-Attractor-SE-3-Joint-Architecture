"""Recording a build: every call that changes NEST, in order, at full precision, so the network can be made again
exactly (``rak_inference``) without the code that computed it.

:class:`RecordingBackend` stands in for the ``nest`` module while the network is built: it passes every call on to
NEST and keeps a copy of those that change the kernel (``ResetKernel``, ``SetKernelStatus``, ``Create``, ``Connect``,
``SetStatus``, ``Simulate``); reads (``GetStatus`` …) pass through unrecorded. :func:`save_calls` writes the calls to
``network.npz`` (every array under its own key, float64 kept bit for bit) plus their list in ``network.json``;
:func:`replay` makes them again in NEST in the same order, so every node gets the same id and every connection the
same place, weight and delay.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

KERNEL = ("ResetKernel", "SetKernelStatus", "Create", "Connect", "SetStatus", "Simulate")


def _ids(nodes: Any) -> List[int]:
    return [int(i) for i in nodes.tolist()]


class RecordingBackend:
    """The ``nest`` module, with every kernel-changing call recorded in :attr:`calls`."""

    def __init__(self, nest: Any) -> None:
        self.nest = nest
        self.calls: List[Dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:              # reads and everything else: NEST itself
        if name in KERNEL:
            raise AttributeError(name)
        return getattr(self.nest, name)

    def ResetKernel(self) -> None:                         # noqa: N802 (NEST's names)
        self.calls.append({"call": "ResetKernel"})
        self.nest.ResetKernel()

    def SetKernelStatus(self, params: Dict[str, Any]) -> None:   # noqa: N802
        self.calls.append({"call": "SetKernelStatus", "params": dict(params)})
        self.nest.SetKernelStatus(params)

    def Create(self, model: str, n: int = 1, params: Any = None, positions: Any = None) -> Any:   # noqa: N802
        if positions is not None:
            raise ValueError("spatial nodes are not recorded")
        nodes = self.nest.Create(model, n, params=params) if params is not None else self.nest.Create(model, n)
        self.calls.append({"call": "Create", "model": model, "n": int(n), "params": params, "ids": _ids(nodes)})
        return nodes

    def Connect(self, pre: Any, post: Any, conn_spec: Any = None, syn_spec: Any = None, **kwargs: Any) -> Any:   # noqa: N802
        if kwargs:
            raise ValueError("Connect(%s) is not recorded" % ", ".join(kwargs))
        self.calls.append({"call": "Connect", "pre": _ids(pre), "post": _ids(post), "conn_spec": conn_spec, "syn_spec": syn_spec,
                           # node collections (sorted) or plain id arrays (any order: one_to_one with arrays)
                           "as": ["nodes" if type(x).__name__ == "NodeCollection" else "array" for x in (pre, post)]})
        return self.nest.Connect(pre, post, conn_spec, syn_spec)

    def SetStatus(self, nodes: Any, params: Any, val: Any = None) -> None:   # noqa: N802
        if val is not None:
            params = {params: val}
        self.calls.append({"call": "SetStatus", "ids": _ids(nodes), "params": params})
        self.nest.SetStatus(nodes, params)

    def Simulate(self, t: float) -> None:                  # noqa: N802
        self.calls.append({"call": "Simulate", "t": float(t)})
        self.nest.Simulate(t)


# ---- files ------------------------------------------------------------------------------------------------------
def _pack(value: Any, key: str, arrays: Dict[str, np.ndarray]) -> Any:
    """JSON for ``value``; numbers in arrays (and long lists) go to ``arrays`` under ``key``."""

    if isinstance(value, np.ndarray) or (isinstance(value, list) and len(value) > 8 and all(isinstance(v, (int, float)) for v in value)):
        array = np.asarray(value)
        arrays[key] = array
        return {"__array__": key}
    if isinstance(value, dict):
        return {str(k): _pack(v, "%s.%s" % (key, k), arrays) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, dict) for v in value) and len({tuple(sorted(v)) for v in value}) == 1:
            columns = {k: [v[k] for v in value] for k in value[0]}         # one dict per node: one column per key
            return {"__per_node__": {k: _pack(np.asarray(c), "%s.%s" % (key, k), arrays) for k, c in columns.items()}}
        return [_pack(v, "%s.%d" % (key, i), arrays) for i, v in enumerate(value)]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def _unpack(value: Any, arrays: Any) -> Any:
    if isinstance(value, dict):
        if "__array__" in value:
            return arrays[value["__array__"]]
        if "__per_node__" in value:
            columns = {k: _unpack(v, arrays) for k, v in value["__per_node__"].items()}
            n = len(next(iter(columns.values())))
            return [{k: c[i].item() if hasattr(c[i], "item") else c[i] for k, c in columns.items()} for i in range(n)]
        return {k: _unpack(v, arrays) for k, v in value.items()}
    if isinstance(value, list):
        return [_unpack(v, arrays) for v in value]
    return value


def save_calls(calls: List[Dict[str, Any]], folder: str) -> Tuple[str, str]:
    arrays: Dict[str, np.ndarray] = {}
    listed = [_pack(call, "c%d" % i, arrays) for i, call in enumerate(calls)]
    os.makedirs(folder, exist_ok=True)
    npz, js = os.path.join(folder, "network.npz"), os.path.join(folder, "network.json")
    np.savez_compressed(npz, **arrays)
    with open(js, "w", encoding="utf-8") as stream:
        json.dump({"what": "every NEST call of the build, in order (rak_training/record.py); arrays in network.npz",
                   "calls": listed}, stream)
    return npz, js


def load_calls(folder: str) -> List[Dict[str, Any]]:
    with open(os.path.join(folder, "network.json"), encoding="utf-8") as stream:
        listed = json.load(stream)["calls"]
    arrays = np.load(os.path.join(folder, "network.npz"))
    return [_unpack(call, arrays) for call in listed]


def replay(nest: Any, calls: List[Dict[str, Any]], kernel: Optional[Dict[str, Any]] = None) -> None:
    """Make the recorded calls again. ``kernel``: kernel settings to use instead of the recorded ones (threads, seed,
    resolution: the inference settings); they are applied with every recorded ``SetKernelStatus``."""

    for call in calls:
        kind = call["call"]
        if kind == "ResetKernel":
            nest.ResetKernel()
        elif kind == "SetKernelStatus":
            nest.SetKernelStatus(dict(call["params"], **(kernel or {})))
        elif kind == "Create":
            nodes = nest.Create(call["model"], call["n"], params=call["params"]) if call["params"] is not None else nest.Create(call["model"], call["n"])
            if _ids(nodes) != [int(i) for i in call["ids"]]:
                raise RuntimeError("replay: %s got other node ids than the build" % call["model"])
        elif kind == "Connect":
            ends = [nest.NodeCollection([int(i) for i in ids]) if kind == "nodes" else np.asarray(ids, dtype=np.int64)
                    for ids, kind in zip((call["pre"], call["post"]), call.get("as", ("nodes", "nodes")))]
            nest.Connect(ends[0], ends[1], call["conn_spec"], call["syn_spec"])
        elif kind == "SetStatus":
            nest.SetStatus(nest.NodeCollection([int(i) for i in call["ids"]]), call["params"])
        elif kind == "Simulate":
            nest.Simulate(call["t"])
        else:
            raise ValueError("unknown call %s" % kind)

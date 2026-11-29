"""The network's state for running: the Python objects a build leaves (populations, rings, sheets, read-out cells, the
wirings and decoders, the maps), saved so that ``rak_inference`` can run the network without building it.

Saved with Python's pickle, with two things swapped out: NEST itself (the network's ``backend``) and every NEST node
collection (kept as its node ids). Loading puts them back in the NEST kernel the recorded calls were replayed into
(``record.replay``), so the objects point at the same nodes as in the build. ``state.pkl`` is written and read only
by this repository's own code (``rak_training`` and ``rak_inference``).
"""

from __future__ import annotations

import io
import os
import pickle
from typing import Any, Tuple

PROTOCOL = 4                       # readable by Python 3.8 (the model image) and 3.12 (the fast image)


class _Saver(pickle.Pickler):
    def persistent_id(self, obj: Any) -> Any:
        kind = type(obj).__name__              # by type only: NEST objects answer any attribute as a parameter
        if kind == "NodeCollection":
            return ("nodes", tuple(int(i) for i in obj.tolist()))
        if kind in ("RecordingBackend", "NestModule") or (kind == "module" and obj.__name__ == "nest"):
            return ("backend",)
        return None


class _Loader(pickle.Unpickler):
    def __init__(self, stream: Any, nest: Any) -> None:
        super().__init__(stream)
        self.nest = nest

    def persistent_load(self, pid: Tuple[Any, ...]) -> Any:
        if pid[0] == "backend":
            return self.nest
        if pid[0] == "nodes":
            return self.nest.NodeCollection(list(pid[1])) if pid[1] else self.nest.NodeCollection([])
        raise pickle.UnpicklingError("unknown persistent id %r" % (pid,))


def save_state(network: Any, folder: str) -> str:
    path = os.path.join(folder, "state.pkl")
    buffer = io.BytesIO()
    _Saver(buffer, protocol=PROTOCOL).dump(network)
    with open(path, "wb") as stream:
        stream.write(buffer.getvalue())
    return path


def load_state(folder: str, nest: Any) -> Any:
    with open(os.path.join(folder, "state.pkl"), "rb") as stream:
        return _Loader(stream, nest).load()

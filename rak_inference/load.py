"""Loading a trained configuration: its recorded NEST calls replayed (the same network, node for node and connection for
connection), and its state for running put back on those nodes. Nothing is built or computed again.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from rak_training.record import load_calls, replay
from rak_training.state import load_state


def load(name: str, threads: Optional[int] = None, seed: Optional[int] = None, resolution_ms: Optional[float] = None) -> Any:
    """The network of ``rak_robot_config/<name>/trained/`` in this process's NEST, run with ``threads``, kernel ``seed``
    and NEST step ``resolution_ms`` (None: as built: 8 threads, seed 1, 0.1 ms)."""

    import nest
    import rak_robot_config
    import robots
    robots.register()
    folder = rak_robot_config.load(name).trained
    if not os.path.exists(os.path.join(folder, "state.pkl")):
        raise RuntimeError("%s is not trained: python -m rak_training train %s" % (name, name))
    kernel: Dict[str, Any] = {}
    if threads is not None:
        kernel["local_num_threads"] = int(threads)
    if seed is not None:
        kernel["rng_seed"] = int(seed)
    if resolution_ms is not None:
        kernel["resolution"] = float(resolution_ms)
    nest.set_verbosity("M_ERROR")
    replay(nest, load_calls(folder), kernel)
    network = load_state(folder, nest)
    if threads is not None:
        network.options = _replace(network.options, threads=int(threads))
    if seed is not None:
        network.options = _replace(network.options, seed=int(seed))
    return network


def _replace(options: Any, **changes: Any) -> Any:
    import dataclasses
    return dataclasses.replace(options, **changes) if dataclasses.is_dataclass(options) else options

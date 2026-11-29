"""The simulator's spiking back end: pose IK networks in NEST with the stored calibrations."""

from __future__ import annotations

from typing import Any, Callable

import nest

from benchmark.geometry.chains import Chain

from rak_training.calibration.artifacts import Calibrations
from rak_training.model.config import IkDesign
from rak_training.model.network.pose_ik_network import PoseIkNetwork, ik_options
from rak_training.model.neurons.tuning import Tunings


def network_factory(threads: int) -> Callable[[Chain, IkDesign], Any]:
    calibrations, tunings = Calibrations.load(), Tunings()
    return lambda chain, design: PoseIkNetwork(nest, chain, calibrations, tunings, ik_options(threads=threads), design)

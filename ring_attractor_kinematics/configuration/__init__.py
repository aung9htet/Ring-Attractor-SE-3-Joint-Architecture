"""How the RAK model's network is run (inference configurations), one YAML file each in ``inference/``.

Every configuration runs the same exported network (``rak_tiago_inference/configs/tiago{n}/``); a configuration says
how: NEST's step (``resolution_ms``), the inference code (``improved``: ``rak_tiago_inference/network_improved.py``),
the Docker image with the NEST to use, and the threads (a number, or ``tuned``: the study's tune step chose them).
``inference/selected.yaml`` names the configuration Fig. 6c, d draws (written by the resolution study's ``select``).

Standard library and PyYAML only, so the host and every image can read them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Union

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
INFERENCE = os.path.join(HERE, "inference")
SELECTED = os.path.join(INFERENCE, "selected.yaml")


@dataclass(frozen=True)
class InferenceConfig:
    name: str
    description: str
    resolution_ms: float
    inference: str
    image: str
    threads: Union[int, str]

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description, "resolution_ms": self.resolution_ms,
                "inference": self.inference, "image": self.image, "threads": self.threads}


def load_inference(name: str) -> InferenceConfig:
    """``inference/<name>.yaml``."""

    path = os.path.join(INFERENCE, name + ".yaml")
    if not os.path.exists(path):
        raise ValueError("no inference configuration %s (%s)" % (name, ", ".join(inference_names())))
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data.get("name") != name:
        raise ValueError("%s says name %r" % (path, data.get("name")))
    if data["inference"] != "improved":
        raise ValueError("%s: unknown inference %r (improved)" % (path, data["inference"]))
    return InferenceConfig(name=name, description=str(data["description"]), resolution_ms=float(data["resolution_ms"]),
                           inference=str(data["inference"]), image=str(data["image"]), threads=data["threads"])


def inference_names() -> List[str]:
    return sorted(f[:-5] for f in os.listdir(INFERENCE) if f.endswith(".yaml") and f != "selected.yaml")


def selected() -> str:
    """The configuration Fig. 6c, d draws (``inference/selected.yaml``)."""

    with open(SELECTED, encoding="utf-8") as stream:
        return str(yaml.safe_load(stream)["selected"])

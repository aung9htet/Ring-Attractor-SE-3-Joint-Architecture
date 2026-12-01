"""The RAK model's configurations, one folder each: ``rak_robot_config/<name>/config.yaml`` and, once trained,
``<name>/trained/`` (README.md).

A configuration is one network: a robot's arm with a number of joints (``chain``, from ``robots/``), what it is asked
(``task``), which network (``network``: the closed-loop pose IK, or the forward network alone) and how it estimates
the hand (``method``), and the build options (``options``). How it is *run* (NEST step, threads, kernel seed, NEST
image) is not part of it: those are inference settings (``rak_inference/settings/``).

:class:`RobotConfig` is the parent every folder fills in: a ``config.yaml`` gives only what differs from its defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
NETWORKS = ("pose_ik", "forward")
METHODS = ("matrix", "lead", "observer")          # lead: predictive encoding (the paper's second RAK network)


@dataclass(frozen=True)
class RobotConfig:
    """One RAK configuration. Defaults: the closed-loop pose IK network, the paper's default method (the turn read from
    the hand's late decoded matrix), the task pose from six joints on and position below, no build options."""

    name: str
    robot: str                       # robots/<robot>/robot.yaml
    chain: str                       # an arm of that robot: <arm>_<n>_dof
    description: str = ""
    network: str = "pose_ik"
    method: str = "matrix"
    task: str = "default"            # default | pose | position
    options: Dict[str, Any] = field(default_factory=dict)

    @property
    def folder(self) -> str:
        return os.path.join(HERE, self.name)

    @property
    def trained(self) -> str:
        return os.path.join(self.folder, "trained")

    def check(self) -> None:
        if self.network not in NETWORKS:
            raise ValueError("%s: network %r, not one of %s" % (self.name, self.network, NETWORKS))
        if self.method not in METHODS:
            raise ValueError("%s: method %r, not one of %s" % (self.name, self.method, METHODS))
        if self.network == "forward" and self.method != "matrix":
            raise ValueError("%s: the forward network has no method" % self.name)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "robot": self.robot, "chain": self.chain, "network": self.network, "method": self.method,
                "task": self.task, "options": dict(self.options), "description": self.description}


def load(name: str) -> RobotConfig:
    path = os.path.join(HERE, name, "config.yaml")
    if not os.path.exists(path):
        raise ValueError("no configuration %s (rak_robot_config/: %s)" % (name, ", ".join(names())))
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data.get("name") != name:
        raise ValueError("%s says name %r" % (path, data.get("name")))
    config = RobotConfig(**data)
    config.check()
    return config


def names() -> List[str]:
    return sorted(d for d in os.listdir(HERE) if os.path.exists(os.path.join(HERE, d, "config.yaml")))


def find(chain: str, network: str = "pose_ik", method: str = "matrix", options: Dict[str, Any] = None) -> str:
    """The configuration of a network: its arm (``tiago_7_dof``, or the name stored results use, ``tiago7``), network,
    method and build options (the experiments ask for their networks this way)."""

    import robots
    chain = robots.LEGACY.get(chain, chain)
    wanted = {k: v for k, v in (options or {}).items() if v not in (None, 0, 0.0, False)}
    found = [name for name in names() if (lambda c: c.chain == chain and c.network == network and c.method == method
                                         and {k: v for k, v in c.options.items() if v not in (None, 0, 0.0, False)} == wanted)(load(name))]
    if len(found) != 1:
        raise ValueError("%s configuration(s) for %s %s %s %s: %s" % (len(found) or "no", chain, network, method, wanted, found))
    return found[0]

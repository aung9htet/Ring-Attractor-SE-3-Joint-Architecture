"""Start poses and goals of every measurement, with their seeds kept apart.

A goal is the pose of another joint pose of the same arm, so every goal can be reached.  ``spread``: the
goal's joint pose is the start pose with every joint moved by up to that many radians (inside its limits);
``None``: a pose drawn from the whole range.  Calibration never uses any of these seeds.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from benchmark.geometry import kinematics
from benchmark.geometry.chains import Chain, get_chain, workspace
from benchmark.geometry.rotations import lift_pitch_yaw

POSE_SEED = 20261005                  # held poses of the forward measurements
TEST_SEED = POSE_SEED + 51            # reaching trials
DEVELOPMENT_SEED = POSE_SEED + 61     # setting gain and balance (never reported)
STUDY_SEED = POSE_SEED + 71           # the exact-rule study
SCREEN_SEED = POSE_SEED + 81          # the Stage-2 screening of orientation sources
MOTION_SEED = POSE_SEED + 91          # open-loop motions of the estimation benchmark
TRAIN_SEED = POSE_SEED + 101          # training episodes of the learned baselines (never the reported pairs)
#: goals of the reported trials: within this many radians of the start, joint by joint
SPREAD = 0.8


@dataclass(frozen=True)
class PosePair:
    index: int
    start: np.ndarray                 # joint angles at the start
    goal_pose: np.ndarray             # a joint pose with the goal pose (one of many)
    goal: np.ndarray                  # lift, pitch, yaw of the goal
    goal_position: np.ndarray         # position of the goal, m, base frame


def pose_pairs(chain: Chain, count: int, seed: int = TEST_SEED, spread: Optional[float] = SPREAD) -> List[PosePair]:
    key = [int(seed), chain.n, 0 if chain.joints[0].circular else 1] + ([int(round(1000 * spread))] if spread is not None else [])
    rng = np.random.default_rng(key)
    circular = chain.circular_mask()
    out = []
    for index in range(int(count)):
        start = chain.random_pose(rng)
        if spread is None:
            goal_pose = chain.random_pose(rng)
        else:
            moved = start + rng.uniform(-float(spread), float(spread), chain.n)
            goal_pose = np.where(circular, np.angle(np.exp(1j * moved)), chain.clip(moved))
        out.append(PosePair(index, start, goal_pose, np.array(lift_pitch_yaw(chain.rotation(goal_pose))),
                            kinematics.position(chain, goal_pose)))
    return out


def pole_pairs(chain: Chain, count: int, seed: int = STUDY_SEED, within_deg: float = 15.0, spread: float = SPREAD,
               tries: int = 200000) -> List[PosePair]:
    """Pairs whose goal has |pitch| within ``within_deg`` of 90° (the lift-pitch-yaw chart's pole)."""

    rng = np.random.default_rng([int(seed), chain.n, 90])
    circular = chain.circular_mask()
    out: List[PosePair] = []
    for _ in range(int(tries)):
        if len(out) >= int(count):
            break
        start = chain.random_pose(rng)
        moved = start + rng.uniform(-float(spread), float(spread), chain.n)
        goal_pose = np.where(circular, np.angle(np.exp(1j * moved)), chain.clip(moved))
        lpy = np.array(lift_pitch_yaw(chain.rotation(goal_pose)))
        if abs(abs(np.degrees(lpy[1])) - 90.0) <= within_deg:
            out.append(PosePair(len(out), start, goal_pose, lpy, kinematics.position(chain, goal_pose)))
    return out


def disabled_joints(chain: Chain, count: int, seed: int = TEST_SEED) -> np.ndarray:
    """The joint (counting from 0) disabled in each reaching pair of the joint-loss benchmark.

    Pairs come in blocks of ``chain.n``, and each block disables every joint once, in its own seeded order. Every joint is
    therefore disabled equally often, to within one, and pair i gets the same joint whatever the count."""

    blocks = [np.random.default_rng([int(seed), chain.n, 79, block]).permutation(chain.n) for block in range(-(-int(count) // chain.n))]
    return np.concatenate(blocks)[: int(count)] if blocks else np.zeros(0, dtype=int)


def test_poses(chain: Chain, count: int, seed: int = POSE_SEED) -> List[np.ndarray]:
    rng = np.random.default_rng([int(seed), chain.n, 0 if chain.joints[0].circular else 1])
    return [chain.random_pose(rng) for _ in range(int(count))]


# ---- goals spread evenly over the workspace (the reach_workspace benchmark, draft Fig. 7) ------------------------------
#
# The reach ball of :func:`benchmark.geometry.chains.workspace` (centre: the first joint's origin; radius L: the summed
# links) is cut into cells: WORKSPACE_DIRECTIONS directions (a Fibonacci sphere: cells of about equal area, its pole the
# base frame's z, which is vertical) times the shells between WORKSPACE_SHELLS (distance from the centre / L). Many joint
# poses are drawn uniformly within the limits; a cell that none of them reaches is out of reach. Every other cell gets
# WORKSPACE_PER_CELL goals, each one of the drawn poses in it, so it can be reached. Which one: the hand's orientation
# (lift, pitch, yaw) is cut into the ranges of WORKSPACE_ORIENTATION_EDGES, and the goal is a pose whose (shell,
# orientation ranges) cell has the fewest goals so far (of those, the closest to the cell's middle). So the goals
# spread evenly over position and, as far as that allows, over orientation at every distance. The cells are visited
# in a seeded order, all of them once before any twice. Then every (shell, orientation ranges) cell of Fig. 7's table
# with fewer than WORKSPACE_PER_TABLE_CELL goals gets more, in rounds (every such cell one more, in the table's order,
# before any gets the next) until it has that many: an unused drawn pose in it, in the position cell with the fewest
# goals so far (of those, the closest to the cell's middle). These come after the others in the run order, so raising
# WORKSPACE_PER_TABLE_CELL only adds goals at the end: a run with fewer per table cell continues. A goal's start is its joint pose with every joint moved by up to SPREAD, as for
# the reported pairs (there the goal is drawn from the start).

WORKSPACE_SEED = POSE_SEED + 111      # the reach_workspace benchmark's goals and starts
WORKSPACE_DIRECTIONS = 60
WORKSPACE_SHELLS = (0.4, 0.6, 0.8, 1.0)
WORKSPACE_DRAWS = 400_000
WORKSPACE_PER_CELL = 2
WORKSPACE_PER_TABLE_CELL = 5          # at least this many goals in every cell of Fig. 7's orientation table
#: the hand-orientation ranges the goals are spread over (degrees): lift, pitch, yaw
WORKSPACE_ORIENTATION_EDGES = ((-180.0, -60.0, 60.0, 180.0), (-90.0, -30.0, 30.0, 90.0), (-180.0, -60.0, 60.0, 180.0))


def fibonacci_directions(count: int) -> np.ndarray:
    """``count`` unit vectors spread evenly over the sphere (a Fibonacci lattice), from +z down to −z."""

    k = np.arange(int(count), dtype=float)
    z = 1.0 - (2.0 * k + 1.0) / float(count)
    around = k * np.pi * (3.0 - np.sqrt(5.0))
    ring = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    return np.stack([ring * np.cos(around), ring * np.sin(around), z], axis=1)


def _turns(axis: str, angles: np.ndarray) -> np.ndarray:
    """``rot(axis, angle)`` for many angles at once, (m, 3, 3)."""

    c, s = np.cos(angles), np.sin(angles)
    out = np.zeros(angles.shape + (3, 3))
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    k = 3 - i - j
    out[:, k, k] = 1.0
    out[:, i, i], out[:, j, j], out[:, i, j], out[:, j, i] = c, c, -s, s
    return out


def hand_poses(chain: Chain, poses: np.ndarray, chunk: int = 100_000) -> Tuple[np.ndarray, np.ndarray]:
    """The end point (m, 3) and the hand's orientation (m, 3, 3) of many joint poses (m, n) at once, in the base frame:
    the recursion of ``Chain.frames``."""

    poses = np.atleast_2d(np.asarray(poses, dtype=float))
    positions, rotations = np.empty((poses.shape[0], 3)), np.empty((poses.shape[0], 3, 3))
    for first in range(0, poses.shape[0], int(chunk)):
        q = poses[first:first + int(chunk)]
        origin = np.zeros((q.shape[0], 3))
        rotation = np.broadcast_to(np.eye(3), (q.shape[0], 3, 3)).copy()
        for k, joint in enumerate(chain.joints):
            origin = origin + rotation @ np.array(joint.offset, dtype=float)
            rotation = rotation @ joint.fixed_matrix() @ _turns(joint.axis, q[:, k])
        positions[first:first + int(chunk)] = origin + rotation @ np.array(chain.tool_offset, dtype=float)
        rotations[first:first + int(chunk)] = rotation @ np.array(chain.tool_fixed, dtype=float)
    return positions, rotations


def hand_positions(chain: Chain, poses: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """The end point of many joint poses (m, n) at once, in the base frame."""

    return hand_poses(chain, poses, chunk)[0]


def orientation_ranges(lift_pitch_yaw_rad: np.ndarray, edges: Sequence[Sequence[float]] = WORKSPACE_ORIENTATION_EDGES) -> np.ndarray:
    """Which range of ``edges`` each of lift, pitch and yaw falls in (m, 3), from angles in radians (m, 3)."""

    angles = np.degrees(np.atleast_2d(np.asarray(lift_pitch_yaw_rad, dtype=float)))
    return np.stack([np.clip(np.searchsorted(np.asarray(e), angles[:, k], side="right") - 1, 0, len(e) - 2)
                     for k, e in enumerate(edges)], axis=1)


def lift_pitch_yaw_many(rotations: np.ndarray) -> np.ndarray:
    """``rotations.lift_pitch_yaw`` of many rotations (m, 3, 3) at once (radians, m × 3)."""

    r = np.asarray(rotations, dtype=float)
    return np.stack([np.arctan2(r[:, 2, 1], r[:, 2, 2]), -np.arcsin(np.clip(r[:, 2, 0], -1.0, 1.0)),
                     np.arctan2(r[:, 1, 0], r[:, 0, 0])], axis=1)


def workspace_cell(chain: Chain, positions: np.ndarray, directions: np.ndarray, edges: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shell, direction and distance / L of hand positions (m, 3) in the base frame.  The direction is the nearest of
    ``directions`` (its cell is the patch of sphere closest to it); the shell counts from 0, ``-1`` below the first
    edge."""

    ball = workspace(chain)
    relative = np.atleast_2d(np.asarray(positions, dtype=float)) - ball.centre
    distance = np.linalg.norm(relative, axis=1) / ball.radius
    unit = relative / np.maximum(np.linalg.norm(relative, axis=1, keepdims=True), 1e-12)
    direction = np.argmax(unit @ np.asarray(directions, dtype=float).T, axis=1)
    shell = np.digitize(distance, np.asarray(edges, dtype=float)) - 1
    shell = np.where(distance >= edges[-1], len(edges) - 2, shell)
    return shell, direction, distance


@dataclass(frozen=True)
class WorkspaceLayout:
    chain: str
    seed: int
    centre: np.ndarray                # the ball's centre (the first joint's origin), m, base frame
    radius: float                     # L, m
    directions: np.ndarray            # (D, 3) unit vectors, base frame
    edges: Tuple[float, ...]          # shell edges, distance / L
    draws: int
    per_cell: int
    per_table_cell: int
    orientation_edges: Tuple[Tuple[float, ...], ...]
    counts: np.ndarray                # (shells, D): drawn poses whose hand lies in each cell
    cells: List[Tuple[int, int]]      # (shell, direction) of pair i, in run order
    short: List[int]                  # orientation-table cells (index) that no drawn pose could fill to per_table_cell
    pairs: List[PosePair]

    def describe(self) -> dict:
        """What a run file keeps of the layout (everything but the pairs, which are in its rows)."""

        return {"chain": self.chain, "seed": self.seed, "centre_m": self.centre.tolist(), "radius_m": self.radius,
                "draws": self.draws, "per_cell": self.per_cell, "per_table_cell": self.per_table_cell,
                "table_cells_short": list(self.short), "orientation_edges_deg": [list(e) for e in self.orientation_edges],
                "shell_edges": list(self.edges), "directions": np.round(self.directions, 12).tolist(),
                "draw_counts": self.counts.tolist(), "cells": [list(cell) for cell in self.cells]}


@functools.lru_cache(maxsize=4)
def workspace_layout(chain_name: str, seed: int = WORKSPACE_SEED, directions: int = WORKSPACE_DIRECTIONS,
                     edges: Tuple[float, ...] = WORKSPACE_SHELLS, draws: int = WORKSPACE_DRAWS, per_cell: int = WORKSPACE_PER_CELL,
                     per_table_cell: int = WORKSPACE_PER_TABLE_CELL,
                     orientation_edges: Tuple[Tuple[float, ...], ...] = WORKSPACE_ORIENTATION_EDGES,
                     spread: float = SPREAD) -> WorkspaceLayout:
    """``per_cell`` goals in every reachable cell of the workspace, spread over the hand's orientation too, then more
    until every cell of the orientation table has ``per_table_cell`` (see above); each start nearby. The run visits every
    cell once (in a seeded order) before any twice, so a run stopped early still covers the whole ball."""

    chain = get_chain(chain_name)
    circular = 0 if chain.joints[0].circular else 1
    limits = chain.limits()
    poses = np.random.default_rng([int(seed), chain.n, circular]).uniform(limits[:, 0], limits[:, 1], (int(draws), chain.n))
    positions, rotations = hand_poses(chain, poses)
    unit = fibonacci_directions(directions)
    shell, direction, _ = workspace_cell(chain, positions, unit, edges)
    shells = len(edges) - 1
    keep = shell >= 0
    counts = np.zeros((shells, int(directions)), dtype=int)
    np.add.at(counts, (shell[keep], direction[keep]), 1)
    ranges = orientation_ranges(lift_pitch_yaw_many(rotations), orientation_edges)
    sizes = [len(e) - 1 for e in orientation_edges]
    table = ((shell * sizes[0] + ranges[:, 0]) * sizes[1] + ranges[:, 1]) * sizes[2] + ranges[:, 2]
    filled = np.zeros(shells * int(np.prod(sizes)), dtype=int)
    ball = workspace(chain)
    reachable = [(s, d) for s in range(shells) for d in range(int(directions)) if counts[s, d]]
    order = np.random.default_rng([int(seed), chain.n, circular, 2]).permutation(len(reachable))
    members = {cell: np.flatnonzero(keep & (shell == cell[0]) & (direction == cell[1])) for cell in reachable}
    used, chosen = set(), []
    for _ in range(int(per_cell)):
        for which in order:
            s, d = reachable[which]
            free = np.array([m for m in members[(s, d)] if m not in used], dtype=int)
            if not free.size:
                continue
            fewest = filled[table[free]] == filled[table[free]].min()
            middle = ball.centre + 0.5 * (edges[s] + edges[s + 1]) * ball.radius * unit[d]
            pick = free[fewest][np.argmin(np.linalg.norm(positions[free[fewest]] - middle, axis=1))]
            used.add(int(pick))
            filled[table[pick]] += 1
            chosen.append((s, d, int(pick)))
    goals_in = {cell: 0 for cell in reachable}
    for s, d, _ in chosen:
        goals_in[(s, d)] += 1
    short = []
    for level in range(1, int(per_table_cell) + 1):   # top up the orientation table in rounds; appended, so the goals
        for t in range(filled.size):                    # above stay as they are
            if filled[t] >= level or t in short:
                continue
            free = np.array([m for m in np.flatnonzero(keep & (table == t)) if m not in used], dtype=int)
            if not free.size:
                short.append(t)
                continue
            fewest = np.array([goals_in[(shell[m], direction[m])] for m in free])
            free = free[fewest == fewest.min()]
            middle = ball.centre[None, :] + 0.5 * (np.asarray(edges)[shell[free]] + np.asarray(edges)[shell[free] + 1])[:, None] \
                * ball.radius * unit[direction[free]]
            pick = int(free[np.argmin(np.linalg.norm(positions[free] - middle, axis=1))])
            used.add(pick)
            filled[t] += 1
            goals_in[(int(shell[pick]), int(direction[pick]))] += 1
            chosen.append((int(shell[pick]), int(direction[pick]), pick))
    starts = np.random.default_rng([int(seed), chain.n, circular, 3, int(round(1000 * spread))])
    mask = chain.circular_mask()
    cells, pairs = [], []
    for index, (s, d, best) in enumerate(chosen):
        goal_pose = poses[best]
        moved = goal_pose + starts.uniform(-float(spread), float(spread), chain.n)
        start = np.where(mask, np.angle(np.exp(1j * moved)), chain.clip(moved))
        cells.append((s, d))
        pairs.append(PosePair(index, start, goal_pose, np.array(lift_pitch_yaw(chain.rotation(goal_pose))),
                              kinematics.position(chain, goal_pose)))
    return WorkspaceLayout(chain.name, int(seed), ball.centre.copy(), float(ball.radius), unit, tuple(float(e) for e in edges),
                           int(draws), int(per_cell), int(per_table_cell), tuple(tuple(float(v) for v in e) for e in orientation_edges),
                           counts, cells, short, pairs)


def workspace_pairs(chain: Chain) -> List[PosePair]:
    return workspace_layout(chain.name).pairs

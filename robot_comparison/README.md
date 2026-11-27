# robot_comparison: Fig. 6, the same RAK experiment on four robots

```bash
docker/run.bash nest -- 'python3 -B -m robot_comparison figure'     # -> robot_comparison/figures/fig6_robots.{pdf,svg,png}
```

It reads the robots' result files directly and draws whatever exists; the rest are placeholders. The figure has three
rows:

- **a:** the robots' set-ups (TIAGo, Kangaroo, Franka Research 3, UR5e). Each is the picture
  `robot_comparison/setups/<tiago|kangaroo|franka|ur5e>.png`, or a framed placeholder until that picture is there.
- **b:** the RAK model on each robot, 30 targets each:
  - final hand-to-goal distance of every reach (dots), median with interquartile whiskers;
  - each robot's success limit (5% of its arm's reach, dotted), and targets reached (numbers on top);
  - TIAGo is the paper's run (`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`); the others come from `kangaroo_rak/` (left arm), `franka_rak/` and `ur5e_rak/`;
  - arms with six joints or more are asked for the full pose, Kangaroo's four for the position;
  - a run not finished is drawn as "not run yet".
- **c–e:** energy efficiency, placeholders to be filled later.

## The set-up pictures (a)

Each picture is one frame of the robot at the start of its test pair 0, seen from its front side. They are pictures,
not results.

- **TIAGo, Franka Research 3, UR5e:** a camera like the TIAGo world's is added to the running Gazebo
  (`robot_comparison/capture.py`). It is aimed at the middle of the robot and placed so the whole robot fits. The angle
  is measured from the robot's own forward direction; each was chosen from 8 candidates around the robot
  (`--candidates`).
- **Kangaroo:** PAL's MuJoCo model, as the simulation loads it, rendered off-screen by MuJoCo (`kangaroo_rak/capture.py`).

| Picture | View | Command |
| --- | --- | --- |
| `setups/tiago.png` | front, 30° toward the arm (60° from its torso frame's x axis, which points to its right side) | `docker/run.bash gazebo up tiago --gpu`; `docker/run.bash gazebo exec tiago -- 'python3 -B -m robot_comparison capture-tiago'`; `down tiago` |
| `setups/kangaroo.png` | front, 30° to its left, 12° above | `kangaroo_rak/docker/run.bash run -- 'python3 -B -m kangaroo_rak.capture'` |
| `setups/franka.png` | front, 30° to its left, 12° above (as Kangaroo) | `franka_rak/docker/run.bash up fr3 --gpu`; `... exec fr3 -- 'python3 -B -m franka_rak capture'`; `down fr3` |
| `setups/ur5e.png` | front, 30° to its left, 12° above (as Kangaroo) | the same with `ur5e_rak` |

The panel data is `figures/fig6b_reaches.csv`. The runs themselves are described in the main README's section
"Other robots (Fig. 6)".

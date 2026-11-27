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

Each is one frame of the robot at the start of its test pair 0, rendered by its own simulator. They are pictures, not results.

| Picture | How it was made |
| --- | --- |
| `setups/tiago.png` | The paper's Gazebo picture (the TIAGo world's camera, `gazebo/ring_ik.world`; the paper's `scripts/capture_gazebo.py`) |
| `setups/kangaroo.png` | `kangaroo_rak/docker/run.bash run -- 'python3 -B -m kangaroo_rak.capture'`: PAL's MuJoCo model, as the simulation loads it, rendered off-screen by MuJoCo |
| `setups/franka.png` | `franka_rak/docker/run.bash up fr3 --gpu`, then `exec fr3 -- 'python3 -B -m franka_rak capture'`, then `down fr3`: a camera like the TIAGo world's, in Gazebo |
| `setups/ur5e.png` | the same with `ur5e_rak` |

The panel data is `figures/fig6b_reaches.csv`. The runs themselves are described in the main README's section
"Other robots (Fig. 6)".

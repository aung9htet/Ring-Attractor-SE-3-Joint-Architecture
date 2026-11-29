# robots/kangaroo: the PAL Kangaroo

The robot behind its RAK runs (Fig. 6; `experiments/robots/README.md` runs them): its arm (`robot.yaml`, from its URDF), its simulator image (`docker/`: `docker/run.bash build | up NAME | exec NAME -- CMD | down NAME | run -- CMD`) and its set-up picture (`setup.png`).

The RAK model of this repository reaching with the two arms of PAL's Kangaroo in MuJoCo, to compare robots: the same
experiment as the paper's TIAGo reaches in Gazebo, on a second robot.
MuJoCo is run through ROS 2 Humble, in lock step with the 50 ms control tick. The rest of the repository is used
unchanged; this folder only adds the robot and its runs.

- **Same task as the paper's TIAGo reaches:** each arm's 30 reported test pairs, placement at each pair's start, the travelling written goal, the 50 ms tick, the settle rule and the 25 s limit.
- **Full pose:** Kangaroo's official arms have four joints, but the task is still the full pose (orientation and position), as on the other robots of Fig. 6. Every goal is the hand pose of a joint pose of the same arm, so it can be reached exactly. A reach succeeds within 5° and 5% of the arm's reach of the goal.
- **No new calibration:** the RAK model's calibrations do not depend on the arm, so it runs as it is.
- **The same RAK experiment as on TIAGo in Gazebo** (`results/ring_attractor_kinematics/reach_gazebo/tiago7_seed1.json`): the plain RAK model (no predictive encoding), kernel seed 1, κ = 1, the default task settings, 8 NEST threads, and the same warm-up and placement. Only the arm and the simulator change.

## Where it comes from

The robot side is ported from the SO-3 repo's Kangaroo migration by Samiulhaq Chardiwall (`origin/kangaroo-migration`,
commit 39a3ad9). That work tested the arm numbers against PAL's URDF and measured the plant in lock step.

| Here | SO-3 source (sha256 of the source file) |
| --- | --- |
| `chains.py` (arm numbers verbatim, as this repo's `Joint`/`Chain`) | `ring_so3/chains.py` (`4bbb8d33…11b4`) |
| `link.py` (unchanged in behaviour; adds `physics_step_s`, drops the Gazebo-only base and camera calls) | `ring_so3/kangaroo/link.py` (`5f5a739f…552f`) |
| `robot.py` (this repo's `GazeboRobot` loop over that link) | `KangarooRobot` in `ring_so3/robots.py` |
| `docker/Dockerfile` | `docker/kangaroo/Dockerfile` (`6f5f20dc…b928`) |
| `docker/kangaroo_sim.launch.py` (unchanged) | `docker/kangaroo/kangaroo_sim.launch.py` (`f0d020a1…3436`) |
| `docker/run.bash` | the `kangaroo` mode of `docker/run.bash` |

The ported arms give the same frames as SO-3's code, with a largest difference of 0 over 400 random poses.

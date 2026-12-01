# experiments: every experiment of the paper

One folder per experiment, with its runner and a README (commands, options, run times, outputs). Every RAK run loads its
network from `rak_robot_config/` through `rak_inference`; every result goes to `results/`.

| Folder | What it runs | Figures | Results |
|---|---|---|---|
| [rak/](rak/README.md) | the RAK model on TIAGo: the forward network, reaching, gains, pushes, poles, joint and neuron loss, cost, the exact-loop studies | Figs. 2–5, supplementary | `results/ring_attractor_kinematics/<benchmark>/` |
| [baselines/](../baselines/README.md) (`run.bash`, `run_stuck.bash` here) | DLS IK, CCD IK, NN dynamics + MPC, PETS on TIAGo in Gazebo; one joint stuck, every controller | Figs. 1a, 3, 4, 5d | `results/<model>/` |
| [robots/](robots/README.md) | the RAK model on Franka Research 3, UR5e and Kangaroo | Fig. 6a, b | `results/robots/` |
| [energy/](energy/README.md) | energy and latency on the CPU, every controller on TIAGo | Fig. 6c, d | `results/energy/` |
| [supplementary/resolution/](supplementary/resolution/README.md) | the RAK model at NEST steps 0.1–1 ms, TIAGo 1–7 DoF | supplementary; picks Fig. 6c, d's RAK | `results/supplementary/resolution/` |
| [supplementary/derivations/](supplementary/derivations/README.md) | checks of the Supplement's equations with numbers (no neurons) | the Supplement's step-by-step derivations | none (prints its results) |

The order, and how to draw the figures afterwards: the main [README](../README.md), "Reproducing everything".

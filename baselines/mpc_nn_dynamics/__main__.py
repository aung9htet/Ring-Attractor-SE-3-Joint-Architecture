"""``python -m baselines.mpc_nn_dynamics {collect | train | reach | summarise | all} [options]``: see learned_dynamics/protocol.py."""

from baselines.learned_dynamics.protocol import main

from .config import CONFIG

if __name__ == "__main__":
    raise SystemExit(main(CONFIG))

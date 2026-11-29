#!/usr/bin/env bash
# Every energy run of Fig. 6c, d, one after another, then the figure:
#
#   sudo experiments/energy/host.bash prepare     (CPU counter, CPUs kept free, steady clock: machine.env)
#   nohup experiments/energy/run_all.bash > /dev/null 2>&1 &
#   python3 -m experiments.energy status --watch 60
#   tail -f experiments/energy/logs/run_all.log
#   sudo experiments/energy/host.bash restore     (afterwards)
#
# Each run's container is pinned to BENCH_CPUS with THREADS threads and MEMORY of RAM (machine.env); host.bash keeps
# everything else off those cores. The counter still covers the whole CPU, so nothing heavy should run meanwhile.
# Runs never overlap here. Each run resumes where it stopped, so running this again after a stop goes on from there.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
logs=experiments/energy/logs
mkdir -p "$logs"
exec 9> "$logs/.run_all.lock"
flock -n 9 || { echo "run_all.bash is already running" >&2; exit 1; }
export REACHING_PROGRESS=lines
source experiments/energy/machine.env
exec >> "$logs/run_all.log" 2>&1
say() { echo "== $(date "+%F %T") $*"; }
experiments/energy/host.bash show --check || { say "the host is not prepared: sudo experiments/energy/host.bash prepare"; exit 1; }

one() {   # CONTROLLER DOF
    say "start $1 tiago$2"
    if docker/run.bash nest --image baselines --rapl --cpuset "$BENCH_CPUS" --memory "$MEMORY" -- \
            "export BENCH_OTHERS_ON='$(systemctl show user.slice -p AllowedCPUs --value)'; python3 -B -m experiments.energy run --controller $1 --dof $2 --pairs $PAIRS --threads $THREADS --idle-s $IDLE_S --idle-around-s $IDLE_AROUND_S --reach-s $REACH_S"; then
        say "done $1 tiago$2"
    else
        say "FAILED $1 tiago$2 (run this script again to resume)"
    fi
}

for n in 1 2 3 4 5 6 7; do one rak "$n"; done
for c in dls_ik ccd_ik mpc_nn_dynamics pets; do one "$c" 7; done
say "figure"
docker/run.bash nest -- 'python3 -B -m robot_comparison figure'
say "all done"

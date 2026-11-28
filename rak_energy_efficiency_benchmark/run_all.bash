#!/usr/bin/env bash
# Every energy run of Fig. 6c-e, one after another, then the figure:
#
#   sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj         (once after every boot: the CPU's power counter)
#   nohup rak_energy_efficiency_benchmark/run_all.bash > /dev/null 2>&1 &
#   python3 -m rak_energy_efficiency_benchmark status --watch 60
#   tail -f rak_energy_efficiency_benchmark/logs/run_all.log
#
# The counter covers the whole CPU, so nothing else heavy should run meanwhile (no other runs, no simulators). Runs
# never overlap here. Each run resumes where it stopped, so running this again after a stop goes on from there.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
logs=rak_energy_efficiency_benchmark/logs
mkdir -p "$logs"
exec 9> "$logs/.run_all.lock"
flock -n 9 || { echo "run_all.bash is already running" >&2; exit 1; }
export REACHING_PROGRESS=lines
PAIRS=${PAIRS:-5}
exec >> "$logs/run_all.log" 2>&1
say() { echo "== $(date "+%F %T") $*"; }
[[ -r /sys/class/powercap/intel-rapl:0/energy_uj ]] || { say "the power counter is not readable: sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj"; exit 1; }

one() {   # CONTROLLER DOF
    say "start $1 tiago$2"
    if docker/run.bash nest --image baselines --rapl -- "python3 -B -m rak_energy_efficiency_benchmark run --controller $1 --dof $2 --pairs $PAIRS"; then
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

#!/usr/bin/env bash
# The whole resolution study (README.md), on the machine rak_energy_efficiency_benchmark/machine.env sets up:
#
#   sudo rak_energy_efficiency_benchmark/host.bash prepare        (if not prepared already)
#   nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &
#   tail -f experiments/supplementary/resolution/logs/run.log
#   python3 -m experiments.supplementary.resolution status --watch 60
#   sudo rak_energy_efficiency_benchmark/host.bash restore        (afterwards)
#
# Steps, each skipped when done, so running it again goes on where it stopped:
#   1. the fast image (docker/Dockerfile.nest_fast, once)
#   2. tune: the improved code's spikes equal the exported network's at 0.1 ms (else it stops); threads and OpenMP
#   3. every configuration of experiment.yaml (quickest first) on every DoF, 30 reaches each
#   4. select (the coarsest step that reaches as well as the paper's runs), the supplementary figure and Fig. 6
# The energy runs must not overlap: this script and rak_energy_efficiency_benchmark/run_all.bash share a lock.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
cd "$repo"
study=experiments/supplementary/resolution
module=experiments.supplementary.resolution
bench=rak_energy_efficiency_benchmark
mkdir -p "$study/logs" "$bench/logs"
exec 9> "$bench/logs/.run_all.lock"
flock -n 9 || { echo "an energy run is going (run_all.bash or this script): they must not overlap" >&2; exit 1; }
export REACHING_PROGRESS=lines
source $bench/machine.env
exec >> "$study/logs/run.log" 2>&1
say() { echo "== $(date "+%F %T") $*"; }
$bench/host.bash show --check || { say "the host is not prepared: sudo $bench/host.bash prepare"; exit 1; }
others=$(systemctl show user.slice -p AllowedCPUs --value)
container() {   # COMMAND: in the fast image, pinned to FAST_CPUS (8 cores, both threads of each), as machine.env says
    docker/run.bash nest --image fast --rapl --cpuset "$FAST_CPUS" --memory "$MEMORY" -- "export BENCH_OTHERS_ON='$others'; $1"
}

say "start"
docker image inspect "$(. docker/image.env; echo "$FAST_IMAGE")" > /dev/null 2>&1 || docker/run.bash build-fast \
    || { say "FAILED: the fast image could not be built"; exit 1; }
if [[ ! -f $study/tune/settings.env ]]; then
    say "tune"
    container "python3 -B -m $module tune" || { say "FAILED tune (the spikes differ, or an error above): stopping"; exit 1; }
fi
source $study/tune/settings.env
say "settings: $TUNED_THREADS threads, OpenMP '${TUNED_OMP}'"
for config in $(python3 -c "import yaml; print(' '.join(yaml.safe_load(open('$study/experiment.yaml'))['configs']))"); do
    say "start $config"
    if container "${TUNED_OMP:+export $TUNED_OMP; }python3 -B -m $module run --config $config --threads $TUNED_THREADS"; then
        say "done $config"
    else
        say "FAILED $config (run this script again to resume)"
    fi
done
python3 -m $module table
python3 -m $module select && say "selected: $(python3 -c "from ring_attractor_kinematics.configuration import selected; print(selected())")"
say "figures"
docker/run.bash nest -- "python3 -B -m figures.supplementary.resolution && python3 -B -m robot_comparison figure"
say "all done"

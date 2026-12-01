#!/usr/bin/env bash
# The whole resolution study (README.md), on the machine experiments/energy/machine.env sets up:
#
#   sudo experiments/energy/host.bash prepare        (if not prepared already)
#   nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &
#   tail -f experiments/supplementary/resolution/logs/run.log
#   python3 -m experiments.supplementary.resolution status --watch 60
#   sudo experiments/energy/host.bash restore        (afterwards)
#
# Steps, each skipped when done, so running it again goes on where it stopped:
#   1. the networks: rak_robot_config/tiago_<n>_dof/trained/ (python -m rak_training train, model image), the fast image
#   2. tune: threads and OpenMP for the lean loop (tune/settings.env)
#   3. every inference setting of experiment.yaml (quickest first) on every DoF, 30 reaches each
#   4. select (the coarsest step that reaches as well as the study's 0.1 ms runs) and the figures (supp_resolution, fig6)
# The energy runs must not overlap: this script and experiments/energy/run_all.bash share a lock.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
cd "$repo"
study=experiments/supplementary/resolution
module=experiments.supplementary.resolution
energy=experiments/energy
mkdir -p "$study/logs" "$energy/logs"
exec 9> "$energy/logs/.run_all.lock"
flock -n 9 || { echo "an energy run is going (run_all.bash or this script): they must not overlap" >&2; exit 1; }
export REACHING_PROGRESS=lines
source $energy/machine.env
exec >> "$study/logs/run.log" 2>&1
say() { echo "== $(date "+%F %T") $*"; }
$energy/host.bash show --check || { say "the host is not prepared: sudo $energy/host.bash prepare"; exit 1; }
others=$(systemctl show user.slice -p AllowedCPUs --value)
container() {   # COMMAND: in the fast image, pinned to FAST_CPUS (8 cores, both threads of each), as machine.env says
    docker/run.bash nest --image fast --rapl --cpuset "$FAST_CPUS" --memory "$MEMORY" -- "export BENCH_OTHERS_ON='$others'; $1"
}

say "start"
for n in 1 2 3 4 5 6 7; do
    [[ -f rak_robot_config/tiago_${n}_dof/trained/state.pkl ]] && continue
    say "train tiago_${n}_dof"
    docker/run.bash nest -- "python3 -B -m rak_training train tiago_${n}_dof" || { say "FAILED train tiago_${n}_dof"; exit 1; }
done
docker image inspect "$(. docker/image.env; echo "$FAST_IMAGE")" > /dev/null 2>&1 || docker/run.bash build-fast \
    || { say "FAILED: the fast image could not be built"; exit 1; }
if [[ ! -f $study/tune/settings.env ]]; then
    say "tune"
    container "python3 -B -m $module tune" || { say "FAILED tune: stopping"; exit 1; }
fi
source $study/tune/settings.env
say "tuned: $TUNED_THREADS threads, OpenMP '${TUNED_OMP}'"
for settings in $(python3 -c "import yaml; print(' '.join(yaml.safe_load(open('$study/experiment.yaml'))['settings']))"); do
    # one container per DoF, as run_all.bash: each run checks its CPUs before NEST starts (NEST's OpenMP binding then
    # narrows the process to one core, so a second run in the same process would see the wrong CPUs)
    for n in 1 2 3 4 5 6 7; do
        say "start $settings tiago_${n}_dof"
        if container "${TUNED_OMP:+export $TUNED_OMP; }python3 -B -m $module run --settings $settings --dof $n --threads $TUNED_THREADS"; then
            say "done $settings tiago_${n}_dof"
        else
            say "FAILED $settings tiago_${n}_dof (run this script again to resume)"
        fi
    done
done
docker/run.bash nest -- "python3 -B -m $module table"
docker/run.bash nest -- "python3 -B -m $module select" && say "selected: $(sed -n 's/^selected: //p' $study/selected.yaml)"
say "figures"
docker/run.bash nest -- "python3 -B -m analysis figure supp_resolution fig6"
say "all done"

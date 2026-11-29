#!/usr/bin/env bash
# The speed test (README: "The speed test"): the RAK model on TIAGo 7-DoF with the overhead around NEST removed
# (rak_improved: the same spikes) and with the bigger gains too (rak_fast: 1 ms step, more threads, NEST 3.10 built for
# this CPU), 30 reaches each, on the machine machine.env sets up, then a Fig. 6 preview beside the existing results.
#
#   sudo rak_energy_efficiency_benchmark/host.bash prepare     (if not prepared already)
#   nohup rak_energy_efficiency_benchmark/run_improved.bash > /dev/null 2>&1 &
#   tail -f rak_energy_efficiency_benchmark/logs/run_improved.log
#   python3 -m rak_energy_efficiency_benchmark improvement
#   sudo rak_energy_efficiency_benchmark/host.bash restore     (afterwards)
#
# Steps, each skipped when already done, so running it again goes on where it stopped:
#   1. the fast image (docker/Dockerfile.nest_fast, ~15 min, once; if it cannot be built, rak_fast uses the model image)
#   2. tune --part improved: the improved network's spikes equal the exported network's on every tick (else it stops),
#      and the OpenMP settings with the least energy per tick; tune --part fast: threads and OpenMP for rak_fast
#      (improved.env, tune/tiago7.json)
#   3. rak_improved, 30 reaches; 4. rak_fast, 30 reaches (its own set-up: FAST_CPUS, both threads of each core)
#   5. the preview: robot_comparison/figures/preview/fig6_rak_speed.{png,pdf,csv}
# Idle before and after each reach is recorded in even bins (--even-idle-bins), so each recording takes its 2 s.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
bench=rak_energy_efficiency_benchmark
logs=$bench/logs
mkdir -p "$logs"
exec 9> "$logs/.run_improved.lock"
flock -n 9 || { echo "run_improved.bash is already running" >&2; exit 1; }
exec 8> "$logs/.run_all.lock"
flock -n 8 || { echo "run_all.bash is running: the energy runs must not overlap" >&2; exit 1; }
export REACHING_PROGRESS=lines
source $bench/machine.env
exec >> "$logs/run_improved.log" 2>&1
say() { echo "== $(date "+%F %T") $*"; }
$bench/host.bash show --check || { say "the host is not prepared: sudo $bench/host.bash prepare"; exit 1; }
others=$(systemctl show user.slice -p AllowedCPUs --value)

# IMAGE CPUS COMMAND: one container on the pinned machine, as run_all.bash runs them
container() {
    docker/run.bash nest --image "$1" --rapl --cpuset "$2" --memory "$MEMORY" -- "export BENCH_OTHERS_ON='$others'; $3"
}
common="--dof 7 --pairs $PAIRS --idle-s $IDLE_S --idle-around-s $IDLE_AROUND_S --reach-s $REACH_S --even-idle-bins"

say "start"
fast_image=fast
if ! docker image inspect rak-nest-fast:latest > /dev/null 2>&1; then
    say "building the fast image (NEST 3.10, -O3 -march=native)"
    docker/run.bash build-fast || { say "the fast image could not be built: rak_fast runs on the model image's NEST"; fast_image=baselines; }
fi
touch $bench/improved.env
if ! grep -q '^IMPROVED_ENV=' $bench/improved.env; then
    say "tune: improved"
    container baselines "$BENCH_CPUS" "python3 -B -m $bench tune --part improved --dof 7" \
        || { say "FAILED tune improved (the spikes differ, or an error above): stopping"; exit 1; }
fi
if ! grep -q '^FAST_ENV=' $bench/improved.env; then
    say "tune: fast ($fast_image image)"
    container "$fast_image" "$FAST_CPUS" "python3 -B -m $bench tune --part fast --dof 7" \
        || { say "FAILED tune fast: stopping"; exit 1; }
fi
source $bench/improved.env
say "improved.env: IMPROVED_ENV='${IMPROVED_ENV:-}' FAST_ENV='${FAST_ENV:-}' FAST_TUNED_THREADS=${FAST_TUNED_THREADS:-}"

say "start rak_improved tiago7"
if container baselines "$BENCH_CPUS" "${IMPROVED_ENV:+export $IMPROVED_ENV; }python3 -B -m $bench run --controller rak_improved --threads $THREADS $common"; then
    say "done rak_improved tiago7"
else
    say "FAILED rak_improved tiago7 (run this script again to resume)"
fi
say "start rak_fast tiago7 ($fast_image image, ${FAST_TUNED_THREADS:-$FAST_THREADS} threads)"
if container "$fast_image" "$FAST_CPUS" "${FAST_ENV:+export $FAST_ENV; }python3 -B -m $bench run --controller rak_fast --threads ${FAST_TUNED_THREADS:-$FAST_THREADS} $common"; then
    say "done rak_fast tiago7"
else
    say "FAILED rak_fast tiago7 (run this script again to resume)"
fi
say "preview"
docker/run.bash nest -- 'python3 -B -m robot_comparison figure --preview-improved'
python3 -m $bench improvement
say "all done"

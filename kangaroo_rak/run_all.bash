#!/usr/bin/env bash
# Every Kangaroo run of Fig. 6 in one command, then the figure:
#
#   nohup kangaroo_rak/run_all.bash > /dev/null 2>&1 &         (start it in the background)
#   python3 -m kangaroo_rak status --watch 60                     (one line per run: done / running / stopped / waiting)
#   tail -f kangaroo_rak/logs/*.log                               (one line per reach)
#
# The RAK model on the left and the right arm, 30 targets each, every arm's targets shared by SHARDS (default 3) runs
# side by side, each with a MuJoCo of its own (one process steps one simulation), as the TIAGo reaches in Gazebo. Starts are spaced out so the simulations do not all come up at once.
# Every run resumes where it stopped, so running this again after a stop goes on from there. One copy at a time; its
# containers (kangaroo-rak-*) are stopped at the end, or when this script stops.
set -uo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
logs=kangaroo_rak/logs
mkdir -p "$logs"
exec 9> "$logs/.run_all.lock"
if ! flock -n 9; then
    echo "kangaroo_rak/run_all.bash is already running (python3 -m kangaroo_rak status shows it)" >&2
    exit 1
fi
export REACHING_PROGRESS=lines
SHARDS=${SHARDS:-3}                  # MuJoCos per arm sharing its 30 targets (3 x 8 threads fill 24 cores)
THREADS=${THREADS:-8}                # NEST threads: 8, as the TIAGo RAK runs (the count changes results slightly)
run=kangaroo_rak/docker/run.bash
exec >> "$logs/run_all.log" 2>&1

say() { echo "== $(date "+%F %T") $*"; }
stop_all() {
    local n
    for n in $(docker ps -a --format '{{.Names}}' | grep '^kangaroo-rak-' || true); do "$run" down "$n" > /dev/null 2>&1 || true; done
}
trap 'say "stopped"; stop_all' EXIT

one() {   # one ARM, one SHARD
    local name=kangaroo-rak-$1-$2
    say "start Kangaroo $name"
    if ! "$run" up "$name"; then                     # a start-up can fail now and then (MuJoCo's window): once more
        say "start of $name failed, trying once more in 30 s"; sleep 30
        if ! "$run" up "$name"; then say "FAILED to start $name"; return 1; fi
    fi
    say "start [$name]"
    if "$run" exec "$name" -- "python3 -B -m kangaroo_rak reach --arm $1 --shard $2/$SHARDS --threads $THREADS"; then
        say "done [$name]"
    else
        say "FAILED [$name] (run this script again to resume)"
    fi
    "$run" down "$name" > /dev/null 2>&1 || true
}

"$run" build || { say "image build failed"; exit 1; }
stop_all
say "Kangaroo runs: RAK model, arm(s): ${ARMS:-left right}"
for arm in ${ARMS:-left right}; do                      # ARMS=left: one arm only
    for s in $(seq 0 $((SHARDS - 1))); do
        one "$arm" "$s" >> "$logs/rak_${arm}_shard$s.log" 2>&1 &
        sleep 45                              # one simulation comes up at a time
    done
done
wait
say "figure"
"$run" run -- 'python3 -B -m robot_comparison figure'
say "all done"

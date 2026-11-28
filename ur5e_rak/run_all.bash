#!/usr/bin/env bash
# The UR5e run of Fig. 6 in one command: the RAK model on the arm's 30 targets in Gazebo, then Fig. 6.
#
#   nohup ur5e_rak/run_all.bash > /dev/null 2>&1 &       (start it in the background)
#   python3 -m ur5e_rak status --watch 60                   (done / running / stopped / waiting, time left)
#   tail -f ur5e_rak/logs/*.log                             (one line per reach)
#
# SHARDS (default 1, as the TIAGo run) Gazebos share the 30 targets. The run resumes where it stopped, so running this
# again after a stop goes on from there. One copy at a time; its containers are stopped at the end, or when it stops.
set -uo pipefail
robot=ur5e
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$repo"
logs=${robot}_rak/logs
mkdir -p "$logs"
exec 9> "$logs/.run_all.lock"
if ! flock -n 9; then
    echo "${robot}_rak/run_all.bash is already running (python3 -m ${robot}_rak status shows it)" >&2
    exit 1
fi
export REACHING_PROGRESS=lines
THREADS=${THREADS:-8}                # NEST threads: 8, as the TIAGo RAK runs (the count changes results slightly)
SHARDS=${SHARDS:-1}
run=${robot}_rak/docker/run.bash
exec >> "$logs/run_all.log" 2>&1

say() { echo "== $(date "+%F %T") $*"; }
stop_all() {
    local n
    for n in $(docker ps -a --format '{{.Names}}' | grep "^${robot}-rak-" || true); do "$run" down "$n" > /dev/null 2>&1 || true; done
}
trap 'say "stopped"; stop_all' EXIT

one() {   # one SHARD
    local name=${robot}-rak-$1
    say "start Gazebo $name"
    if ! "$run" up "$name"; then say "FAILED to start $name"; return 1; fi
    if [ ! -f ${robot}_rak/pairs.json ]; then
        if ! "$run" exec "$name" -- "python3 -B -m ${robot}_rak pairs"; then say "FAILED: pair check [$name]"; "$run" down "$name" > /dev/null 2>&1; return 1; fi
        say "pairs checked [$name]"
    fi
    if "$run" exec "$name" -- "python3 -B -m ${robot}_rak reach --threads $THREADS --shard $1/$SHARDS"; then
        say "done [$name]"
    else
        say "FAILED [$name] (run this script again to resume)"
    fi
    "$run" down "$name" > /dev/null 2>&1 || true
}

"$run" build || { say "image build failed"; exit 1; }
stop_all
say "RAK model on ${robot}: $SHARDS Gazebo(s)"
for s in $(seq 0 $((SHARDS - 1))); do
    one "$s" >> "$logs/rak_shard$s.log" 2>&1 &
    sleep 20
done
wait
say "figure"
"$run" run -- 'python3 -B -m robot_comparison figure'
say "all done"

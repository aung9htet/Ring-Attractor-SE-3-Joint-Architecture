#!/usr/bin/env bash
# Every Fig. 6b run of one robot, in its own simulator image, then the figure:
#
#   nohup experiments/robots/run.bash ROBOT > /dev/null 2>&1 &      ROBOT: franka_fr3, ur5e or kangaroo
#   python3 -m experiments.robots status --watch 60
#   tail -f experiments/robots/logs/ROBOT*.log
#
# SHARDS=n splits each arm's 30 targets over n simulators side by side (default 1; Kangaroo 3); ARMS=left runs one of
# Kangaroo's arms; THREADS: NEST threads (8, as every TIAGo RAK run: the count changes results slightly). The script
# builds the robot's image the first time, starts its simulators, runs, stops them and redraws Fig. 6. Every run
# resumes where it stopped: run this script again after a stop.
set -uo pipefail
robot=${1:?"robot: franka_fr3, ur5e or kangaroo"}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
logs=experiments/robots/logs
mkdir -p "$logs"
exec 9> "$logs/.$robot.lock"
flock -n 9 || { echo "experiments/robots/run.bash $robot is already running" >&2; exit 1; }
export REACHING_PROGRESS=lines
read -r docker arms <<< "$(python3 -c "
import yaml; s = yaml.safe_load(open('experiments/robots/experiment.yaml'))['robots']['$robot']
print(s['docker'], ','.join(s['arms']))")"
[[ -n $docker ]] || { echo "unknown robot $robot" >&2; exit 1; }
default_shards=1; [[ $robot == kangaroo ]] && default_shards=3
SHARDS=${SHARDS:-$default_shards}
THREADS=${THREADS:-8}
ARMS=${ARMS:-${arms//,/ }}
prefix=${robot//_/-}-rak
exec >> "$logs/$robot.log" 2>&1

say() { echo "== $(date "+%F %T") $*"; }
stop_all() {
    local n
    for n in $(docker ps -a --format '{{.Names}}' | grep "^$prefix-" || true); do "$docker" down "$n" > /dev/null 2>&1 || true; done
}
trap 'say "stopped"; stop_all' EXIT

one() {   # ARM SHARD
    local name=$prefix-$1-$2
    say "start $name"
    if ! "$docker" up "$name"; then                  # a start-up can fail now and then: once more
        say "start of $name failed, trying once more in 30 s"; sleep 30
        if ! "$docker" up "$name"; then say "FAILED to start $name"; return 1; fi
    fi
    if "$docker" exec "$name" -- "python3 -B -m experiments.robots reach --robot $robot --arm $1 --shard $2/$SHARDS --threads $THREADS"; then
        say "done [$name]"
    else
        say "FAILED [$name] (run this script again to resume)"
    fi
    "$docker" down "$name" > /dev/null 2>&1 || true
}

"$docker" build || { say "image build failed"; exit 1; }
for config in $(python3 -c "
import yaml; s = yaml.safe_load(open('experiments/robots/experiment.yaml'))['robots']['$robot']
print(' '.join(s['arms'].values()))"); do
    [[ -f rak_robot_config/$config/trained/state.pkl ]] && continue
    say "train $config"
    docker/run.bash nest -- "python3 -B -m rak_training train $config" || { say "FAILED train $config"; exit 1; }
done
stop_all
say "RAK model on $robot: arm(s) $ARMS, $SHARDS simulator(s) each"
for arm in $ARMS; do
    for s in $(seq 0 $((SHARDS - 1))); do
        one "$arm" "$s" >> "$logs/${robot}_${arm}_shard$s.log" 2>&1 &
        sleep 45                                     # one simulator comes up at a time
    done
done
wait
say "figure"
docker/run.bash nest -- 'python3 -B -m analysis figure fig6'
say "all done"

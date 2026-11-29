#!/usr/bin/env bash
# The UR5e in Gazebo 11 (ROS Noetic) beside this repo, in its image (robots/ur5e/docker/Dockerfile):
#
#   robots/ur5e/docker/run.bash build                     build the image once (the model image plus the robot's packages)
#   robots/ur5e/docker/run.bash up NAME [--gpu]           start Gazebo with the robot, headless, in the background (--gpu:
#                                                    render through the desktop's GPU, which the set-up picture needs)
#   robots/ur5e/docker/run.bash exec NAME -- COMMAND      run a command beside it (ROS, NEST and this repo set up)
#   robots/ur5e/docker/run.bash down NAME                 stop it
#   robots/ur5e/docker/run.bash run -- COMMAND            one-shot in the image, no simulation (tests)
#
# COMMAND is one shell string, run in /work (this repo, mounted read-write). Each container has its own ROS master.
set -uo pipefail
robot=ur5e
title="UR5e"
launch='roslaunch /opt/ur5e_gazebo.launch transmission_hw_interface:=hardware_interface/PositionJointInterface controllers:="joint_state_controller pos_joint_traj_controller" stopped_controllers:=""'
controller=pos_joint_traj_controller

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$repo_dir/docker/image.env"
source "$here/image.env"
setup='source /opt/ros/noetic/setup.bash; source /usr/local/nest/bin/nest_vars.sh; export PYTHONPATH=/work:${PYTHONPATH:-}; cd /work'
banner='^\s*$|-- N E S T --|Copyright \(C\) 2004|Version: HEAD|Built: |This program is provided|NO WARRANTY|Problems or suggestions|Visit https://www.nest|Type .nest.help'
die() { echo "Error: $*" >&2; exit 1; }
usage() { sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
build() { [[ -n $(docker images -q "$IMAGE") ]] || docker build --build-arg "MODEL_IMAGE=$MODEL_IMAGE" -t "$IMAGE" "$here"; }
env_args=(--user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=model -e LOGNAME=model -e PYTHONDONTWRITEBYTECODE=1 -e MPLBACKEND=Agg
          -e MPLCONFIGDIR=/tmp/mpl -e ROS_HOME=/tmp/ros -e "REACHING_PROGRESS=${REACHING_PROGRESS:-}")
controller_running() {
    docker exec "$1" bash -c 'source /opt/ros/noetic/setup.bash; rosservice call /controller_manager/list_controllers 2>/dev/null' \
        | tr -d '\n ' | grep -q "name:\"\?$controller\"\?state:\"\?running"
}

action=${1:-}; shift || true
case "$action" in
build) docker build --build-arg "MODEL_IMAGE=$MODEL_IMAGE" -t "$IMAGE" "$here" ;;
run)
    build || die "building $IMAGE failed"
    [[ ${1:-} == -- ]] && shift
    (($# == 1)) || die 'give one command string after --'
    docker run --rm -i --init --shm-size 1g --network none "${env_args[@]}" -v "$repo_dir:/work" --entrypoint bash \
        "$IMAGE" -c "$setup && $1" 2>&1 | { grep --line-buffered -v -E "$banner" || true; }
    exit "${PIPESTATUS[0]}"
    ;;
up)
    name=${1:-}; [[ -n $name ]] || die 'up needs a NAME'
    gpu=(); [[ ${2:-} == --gpu ]] && {
        [[ -n ${DISPLAY:-} ]] || die '--gpu needs a desktop session (DISPLAY)'
        xauth_file=$(mktemp /tmp/robot-rak-xauth.XXXXXX)
        xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$xauth_file" nmerge -
        chmod 644 "$xauth_file"
        gpu=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e "DISPLAY=$DISPLAY" -e XAUTHORITY=/tmp/.xauth
             -v "$xauth_file:/tmp/.xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
    }
    build || die "building $IMAGE failed"
    [[ -z $(docker ps -aq -f "name=^${name}\$") ]] || die "a container named $name exists already: stop it with \"$(realpath --relative-to="$repo_dir" "$here")/run.bash down $name\""
    docker run -d --init --name "$name" --shm-size 1g "${env_args[@]}" "${gpu[@]}" -v "$repo_dir:/work" --entrypoint bash "$IMAGE" \
        -c "source /opt/ros/noetic/setup.bash; exec $launch" >/dev/null
    started=$SECONDS
    until controller_running "$name"; do
        if [[ -z $(docker ps -q -f "name=^${name}\$") ]]; then
            docker logs --tail 30 "$name" >&2; docker rm -f "$name" >/dev/null
            die 'the container exited during start-up'
        elif ((SECONDS - started > 300)); then
            docker logs --tail 30 "$name" >&2; docker rm -f "$name" >/dev/null
            die "the arm controller ($controller) did not come up in 300 s"
        fi
        sleep 3
    done
    echo "$title ready after $((SECONDS - started)) s. Stop it with: $(realpath --relative-to="$repo_dir" "$here")/run.bash down $name"
    ;;
exec)
    name=${1:-}; shift || die 'exec needs NAME -- COMMAND'
    [[ ${1:-} == -- ]] && shift
    (($# == 1)) || die 'give one command string after --'
    [[ -n $(docker ps -q -f "name=^${name}\$") ]] || die "no running container named $name: start it with \"$(realpath --relative-to="$repo_dir" "$here")/run.bash up $name\""
    tty=(); [[ -t 0 ]] && tty=(-t)
    docker exec -i "${tty[@]}" -e "REACHING_PROGRESS=${REACHING_PROGRESS:-}" "$name" bash -c "$setup && $1" 2>&1 | { grep --line-buffered -v -E "$banner" || true; }
    exit "${PIPESTATUS[0]}"
    ;;
down) name=${1:-}; [[ -n $name ]] || die 'down needs a NAME'; docker rm -f "$name" >/dev/null && echo "stopped $name" ;;
-h|--help|'') usage ;;
*) die "unknown action $action (build, up, exec, down, run)" ;;
esac

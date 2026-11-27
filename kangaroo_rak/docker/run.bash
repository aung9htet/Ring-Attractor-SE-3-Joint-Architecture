#!/usr/bin/env bash
# PAL's Kangaroo in MuJoCo (ROS 2 Humble) beside this repo, in the Kangaroo image (kangaroo_rak/docker/Dockerfile):
#
#   kangaroo_rak/docker/run.bash build                        build the image once (about 15 min: NEST is compiled)
#   kangaroo_rak/docker/run.bash up NAME                      start the simulation in the background (needs a desktop
#                                                             session: MuJoCo opens a window)
#   kangaroo_rak/docker/run.bash exec NAME -- COMMAND         run a command beside it (ROS 2, NEST and this repo set up)
#   kangaroo_rak/docker/run.bash down NAME                    stop it
#   kangaroo_rak/docker/run.bash run -- COMMAND               one-shot in the image, no simulation (tests, the figure)
#
# COMMAND is one shell string, run in /work (this repo, mounted read-write). Adapted from the SO-3 repo's
# docker/run.bash "kangaroo" mode (origin/kangaroo-migration 39a3ad9); each simulation gets ROS_LOCALHOST_ONLY=1, so
# several can run side by side without sharing one ROS graph.
set -uo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
here="$repo_dir/kangaroo_rak/docker"
source "$here/image.env"
setup='source /opt/ros/humble/setup.bash; source /usr/local/nest/bin/nest_vars.sh; export PYTHONPATH=/work:${PYTHONPATH:-}; cd /work'
banner='^\s*$|-- N E S T --|Copyright \(C\) 2004|Version: HEAD|Built: |This program is provided|NO WARRANTY|Problems or suggestions|Visit https://www.nest|Type .nest.help'
die() { echo "Error: $*" >&2; exit 1; }
usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
build() { [[ -n $(docker images -q "$KANGAROO_RAK_IMAGE") ]] || docker build -t "$KANGAROO_RAK_IMAGE" "$here"; }
env_args=(--user "$(id -u):$(id -g)" -e HOME=/tmp -e USER=model -e LOGNAME=model -e PYTHONDONTWRITEBYTECODE=1 -e MPLBACKEND=Agg
          -e MPLCONFIGDIR=/tmp/mpl -e "REACHING_PROGRESS=${REACHING_PROGRESS:-}")

action=${1:-}; shift || true
case "$action" in
build) docker build -t "$KANGAROO_RAK_IMAGE" "$here" ;;
run)
    build || die "building $KANGAROO_RAK_IMAGE failed"
    [[ ${1:-} == -- ]] && shift
    (($# == 1)) || die 'give one command string after --'
    docker run --rm -i --init --shm-size 1g --network none "${env_args[@]}" -v "$repo_dir:/work" --entrypoint bash \
        "$KANGAROO_RAK_IMAGE" -c "$setup && $1" 2>&1 | { grep --line-buffered -v -E "$banner" || true; }
    exit "${PIPESTATUS[0]}"                  # the command's own exit code (a failure must not look like success)
    ;;
up)
    name=${1:-}; [[ -n $name ]] || die 'up needs a NAME'
    build || die "building $KANGAROO_RAK_IMAGE failed"
    [[ -n ${DISPLAY:-} ]] || die 'up needs a desktop session (DISPLAY): MuJoCo opens a window'
    [[ -z $(docker ps -aq -f "name=^${name}\$") ]] || die "a container named $name exists already: stop it with \"kangaroo_rak/docker/run.bash down $name\""
    # the container runs detached and needs this file for as long as it lives, so it stays in /tmp
    xauth_file=$(mktemp /tmp/kangaroo-rak-xauth.XXXXXX)
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$xauth_file" nmerge -
    chmod 644 "$xauth_file"
    docker run -d --init --name "$name" --shm-size 1g "${env_args[@]}" -e ROS_LOCALHOST_ONLY=1 \
        --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e __NV_PRIME_RENDER_OFFLOAD=1 -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
        -e "DISPLAY=$DISPLAY" -e XAUTHORITY=/tmp/.xauth -v "$xauth_file:/tmp/.xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
        -v "$repo_dir:/work" --entrypoint bash "$KANGAROO_RAK_IMAGE" \
        -c 'source /opt/ros/humble/setup.bash; exec ros2 launch /opt/kangaroo_sim.launch.py' >/dev/null
    started=$SECONDS
    until [[ $(docker exec "$name" bash -c 'source /opt/ros/humble/setup.bash; ros2 control list_controllers 2>/dev/null' | sed 's/\x1b\[[0-9;]*m//g' | grep -cE '^arm_(left|right)_controller .* active') == 2 ]]; do
        if [[ -z $(docker ps -q -f "name=^${name}\$") ]]; then
            docker logs --tail 30 "$name" >&2; docker rm -f "$name" >/dev/null
            die 'the Kangaroo container exited during start-up'
        elif ((SECONDS - started > 300)); then
            docker logs --tail 30 "$name" >&2; docker rm -f "$name" >/dev/null
            die 'the arm controllers did not come up in 300 s'
        fi
        sleep 3
    done
    echo "Kangaroo ready after $((SECONDS - started)) s. Stop it with: kangaroo_rak/docker/run.bash down $name"
    ;;
exec)
    name=${1:-}; shift || die 'exec needs NAME -- COMMAND'
    [[ ${1:-} == -- ]] && shift
    (($# == 1)) || die 'give one command string after --'
    [[ -n $(docker ps -q -f "name=^${name}\$") ]] || die "no running container named $name: start it with \"kangaroo_rak/docker/run.bash up $name\""
    tty=(); [[ -t 0 ]] && tty=(-t)
    docker exec -i "${tty[@]}" -e "REACHING_PROGRESS=${REACHING_PROGRESS:-}" "$name" bash -c "$setup && $1" 2>&1 | { grep --line-buffered -v -E "$banner" || true; }
    exit "${PIPESTATUS[0]}"
    ;;
down) name=${1:-}; [[ -n $name ]] || die 'down needs a NAME'; docker rm -f "$name" >/dev/null && echo "stopped $name" ;;
-h|--help|'') usage ;;
*) die "unknown action $action (build, up, exec, down, run)" ;;
esac

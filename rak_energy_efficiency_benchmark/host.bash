#!/usr/bin/env bash
# The host's side of the energy runs, from machine.env (changes last until reboot or "restore"):
#
#   sudo rak_energy_efficiency_benchmark/host.bash prepare    before the runs
#   sudo rak_energy_efficiency_benchmark/host.bash restore    after them (or reboot)
#        rak_energy_efficiency_benchmark/host.bash show       the current state; "show --check" fails unless prepared
#
# prepare: makes the CPU's energy counter readable; moves every other program (user.slice, system.slice, init.scope)
# onto HOST_CPUS, so BENCH_CPUS and RESERVED_CPUS are left to the run container (run_all.bash pins it there, in
# bench.slice); sets BOOST and GOVERNOR on every CPU. The previous state is kept in /run and put back by restore.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/machine.env"
counter=/sys/class/powercap/intel-rapl:0/energy_uj
cpufreq=/sys/devices/system/cpu/cpufreq
saved=/run/rak-energy-benchmark.state
slices=(user.slice system.slice init.scope)
die() { echo "Error: $*" >&2; exit 1; }
need_root() { ((EUID == 0)) || die "run with sudo: sudo $0 $1"; }
governor() { cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; }
allowed() { systemctl show "$1" -p AllowedCPUs --value; }
# a CPU list ("0-3,12-15" or systemd's "0-3 12-15") as one CPU number per line, sorted: lists compare by their CPUs
cpus() { local part a b; for part in ${1//,/ }; do a=${part%-*}; b=${part#*-}; seq "$a" "$b"; done | sort -n; }
same_cpus() { [[ $(cpus "$1") == $(cpus "$2") ]]; }

show() {
    local ok=1 s
    printf '%-22s %s\n' "energy counter" "$([[ -r $counter ]] && echo readable || { ok=0; echo "NOT readable"; })"
    printf '%-22s %s (want %s)\n' "boost" "$(cat $cpufreq/boost)" "$BOOST"; [[ $(cat $cpufreq/boost) == "$BOOST" ]] || ok=0
    printf '%-22s %s (want %s)\n' "governor" "$(governor)" "$GOVERNOR"; [[ $(governor) == "$GOVERNOR" ]] || ok=0
    for s in "${slices[@]}"; do
        printf '%-22s %s (want %s)\n' "$s CPUs" "$(allowed $s)" "$HOST_CPUS"; same_cpus "$(allowed $s)" "$HOST_CPUS" || ok=0
    done
    printf '%-22s %s\n' "run container CPUs" "$BENCH_CPUS (empty siblings $RESERVED_CPUS), $THREADS threads, $MEMORY RAM"
    printf '%-22s %s\n' "load average" "$(cut -d' ' -f1-3 /proc/loadavg)"
    ((ok)) && echo "prepared" || echo "not prepared: sudo $0 prepare"
    ((ok))
}

case "${1:-show}" in
prepare)
    need_root prepare
    [[ -e $saved ]] || { echo "boost=$(cat $cpufreq/boost)"; echo "governor=$(governor)"
                         echo "epp=$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || true)"
                         for s in "${slices[@]}"; do echo "${s//./_}=$(allowed $s)"; done; } > "$saved"
    chmod a+r "$counter"
    for s in "${slices[@]}"; do systemctl set-property --runtime "$s" AllowedCPUs="$HOST_CPUS"; done
    echo "$BOOST" > $cpufreq/boost
    for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do echo "$GOVERNOR" > "$g"; done
    show ;;
restore)
    need_root restore
    [[ -e $saved ]] || die "nothing to restore ($saved missing: not prepared since boot)"
    source "$saved"
    for s in "${slices[@]}"; do v=${s//./_}; systemctl set-property --runtime "$s" AllowedCPUs="${!v}"; done
    echo "$boost" > $cpufreq/boost
    for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do
        echo "$governor" > "$c/scaling_governor"
        [[ -z $epp || ! -w $c/energy_performance_preference ]] || echo "$epp" > "$c/energy_performance_preference" 2>/dev/null || true
    done
    rm -f "$saved"
    echo "restored: boost $boost, governor $governor, all CPUs to every program" ;;
show) shift || true; if [[ ${1:-} == --check ]]; then show; else show || true; fi ;;
*) die "unknown command $1 (prepare, restore, show)" ;;
esac

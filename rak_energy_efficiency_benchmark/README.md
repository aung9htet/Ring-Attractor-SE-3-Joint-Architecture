# rak_energy_efficiency_benchmark: energy and latency on TIAGo, on the CPU (Fig. 6c–e)

How much energy and time each controller spends per 50 ms control tick while it reaches, measured on this machine's
CPU. TIAGo only. SpiNNaker2 measurements of the RAK model are added later, beside the CPU runs.

- **Fig. 6c:** the RAK model on TIAGo with 1 to 7 joints. Energy per tick (J) over the reach, and how many times
  1 DoF's each DoF uses.
- **Fig. 6d:** every controller on TIAGo 7-DoF (RAK, DLS IK, CCD IK, NN dynamics + MPC, PETS). Energy per tick over the reach.
- **Fig. 6e:** the same runs. Compute time (latency) per tick over the reach; the 50 ms tick (real time) is dotted.

## What is measured

- **Arm:** TIAGo's kinematic arm (`--plant light` elsewhere in this repo): no physics simulator, the joints follow
  their commands within their speed limits. No simulator runs, so the CPU's power is the controller's own.
- **Reaches:** the first 5 of the arm's 30 test pairs, the same task and limits as the paper's runs.
- **Controllers, each as in its paper run:**
  - **RAK model:** built only from the exported network in `rak_tiago_inference/configs/tiago{n}/` (`config.json`
    and `weights.npz`), through `ExportedNetwork`. NEST on the CPU, `THREADS` threads (8).
  - **DLS IK, CCD IK:** the repo's solvers, one thread.
  - **NN dynamics + MPC, PETS:** the trained models of the paper (`results/<name>/training/model.pt`) and their
    planners, PyTorch on the CPU with `THREADS` threads (`--device cuda` runs them on the GPU, whose power is not measured).
- **Per tick (`meter.py`):** every controller computes in two hooks of the shared closed loop, `targets()` and
  `advance()`. Both are timed (`perf_counter`), and the CPU package's energy counter is read around them. The arm's
  own step between them is not counted, nor placement or warm-up.
- **Energy counter (`power.py`):** RAPL through Linux powercap, `/sys/class/powercap/intel-rapl:0/energy_uj`, the
  whole CPU package (AMD Ryzen 9 7900X here). It counts every program, so the machine must be otherwise quiet. The
  package's idle power is measured for 10 s before each run, and the figure subtracts it.
- **Fixed resources (`machine.env`, `host.bash`):** see [The machine set-up](#the-machine-set-up) below. Every run
  has the same cores to itself, the same RAM, no GPU and a steady clock, whatever else the computer is doing.
- **Fast ticks:** a DLS IK tick (about 0.5 ms) is shorter than the counter's update (about 1 ms), so one tick's
  reading is coarse; it is unbiased summed over ticks. The figure averages power and energy over 10 ticks (0.5 s of
  reach time).

The time axis is **reach time**: tick k is at k × 50 ms, the same for every controller and for SpiNNaker2. On the CPU
the RAK model needs more than 50 ms of computing per tick with many joints, so its reach takes longer than its reach
time; Fig. 6e shows by how much.

## Layout

```
rak_energy_efficiency_benchmark/
  machine.env       the machine set-up: CPUs, threads, RAM, clock, reaches per run (change it here)
  host.bash         sudo host.bash prepare | restore: applies machine.env on the host; show: the current state
  machine.py        reads machine.env; the resources a result is defined for, and whether the run had them
  power.py          the CPU's energy counter; idle power
  meter.py          per tick: latency and energy around the controller's two hooks
  controllers.py    the five controllers on TIAGo's kinematic arm (RAK from rak_tiago_inference only)
  run.py            one run (a controller, a DoF), resumable -> results/<controller>_tiago<n>.json
  __main__.py       python -m rak_energy_efficiency_benchmark run | status
  run_all.bash      every run, one after another, then Fig. 6
  tests/            one DLS IK and one RAK reach with a fake counter
  results/          per run: its resources; per reach: reached, errors, idle_w, load, per tick latency_s and energy_j
    resources.json  the whole folder: each set-up of resources, and the files measured with it
  logs/             run_all.bash's log (not committed)
```

## The machine set-up

A measurement is only comparable if every run gets the same machine. `machine.env` fixes it, and is the one place to
change it (defaults for this machine, an AMD Ryzen 9 7900X with 12 cores, 24 CPUs and 32 GB):

| Setting | Default | What it does |
|---|---|---|
| `BENCH_CPUS` | `4-11` | The run container is pinned to these CPUs, one per physical core (Docker `--cpuset-cpus`). |
| `RESERVED_CPUS` | `16-23` | The second thread (SMT sibling) of each of those cores, kept empty, so no other program shares a core with the run. |
| `HOST_CPUS` | `0-3,12-15` | Every other program (the desktop, system services, other containers) is moved here during the runs. |
| `THREADS` | `8` | NEST and PyTorch threads, one per pinned core. 8 is what the RAK export was made and checked with. |
| `MEMORY` | `16g` | RAM of the run container, without swap (Docker `--memory`, `--memory-swap`). |
| `BOOST` | `0` | CPU boost off: the clock no longer jumps with temperature and load. |
| `GOVERNOR` | `performance` | The clock policy on every CPU (Linux cpufreq). |
| `PAIRS`, `IDLE_S` | `5`, `10` | Reaches per run; seconds of idle power measured before each run. |

How they are applied:
- **On the host, `sudo host.bash prepare`:**
  - makes the energy counter readable;
  - moves every other program onto `HOST_CPUS` (systemd's `AllowedCPUs` on `user.slice`, `system.slice` and `init.scope`);
  - sets `BOOST` and `GOVERNOR`.

  These changes last until `sudo host.bash restore`, which puts back what was there before, or until a reboot.
- **For each run, `run_all.bash`:**
  - starts the container on `BENCH_CPUS` with `MEMORY`, in a cgroup of its own (`bench.slice`);
  - starts it without the GPU, so the GPU is out of the measurement;
  - refuses to start if the host is not prepared (`host.bash show --check`).
- **The results say what they were measured on.** Each result file has a `resources` block:
  - `label`: one line, e.g. "AMD Ryzen 9 7900X, 8 cores (CPUs 4-11, siblings empty), 8 threads, 16g RAM, boost off,
    performance governor, CPU";
  - `hardware`: CPU model, CPUs, cores, RAM, kernel, the energy counter, no GPU;
  - `set_up`: the `machine.env` values the run was meant for;
  - `had`: what the run actually had (its CPUs, RAM limit, swap, boost, governor, clock, load, and where other
    programs were kept);
  - `as_set_up`, `differences`: whether the two agree, and if not, how.

  Each reach also stores the load average. `results/resources.json` lists every set-up in the folder and the files
  measured with it.
- **No mixing:** a run refuses to start unless the machine is as `machine.env` sets it up. `--any-resources` runs
  anyway, and the file then records the differences. A run also refuses to add reaches to a file measured on other
  resources. Fig. 6c–e draws only files measured as set up, and its panel data `fig6cde_energy.csv` gives the
  resources of every curve.

**What it does not cover:**
- **The counter:** it measures the whole CPU package, so the desktop on `HOST_CPUS` still adds to it. Its idle power,
  measured before each run, is subtracted. Keep the machine idle anyway: no other runs, simulators or video.
- **Interrupts:** the kernel's own work can still land on the pinned cores.

On another machine, check its layout with `lscpu -e` (which CPUs are threads of the same core) and set the CPU lists
to match.

## How to run

From the repository root:

```bash
rak_energy_efficiency_benchmark/host.bash show                    # current state; "prepared" or what is missing
sudo rak_energy_efficiency_benchmark/host.bash prepare            # apply machine.env (after every boot)
nohup rak_energy_efficiency_benchmark/run_all.bash > /dev/null 2>&1 &   # RAK 1-7 DoF, the others on 7 DoF, then Fig. 6
python3 -m rak_energy_efficiency_benchmark status --watch 60      # one line per run: done / running / stopped / waiting
tail -f rak_energy_efficiency_benchmark/logs/run_all.log          # one line per reach
sudo rak_energy_efficiency_benchmark/host.bash restore            # afterwards: the machine as before
```

On this machine all runs take about 40–60 minutes. Runs never overlap, and running `run_all.bash` again after a stop
goes on where it stopped. To measure again from scratch, move `results/` away first.

One run by hand, with the same set-up (the baselines image has NEST and PyTorch):

```bash
source rak_energy_efficiency_benchmark/machine.env
docker/run.bash nest --image baselines --rapl --cpuset "$BENCH_CPUS" --memory "$MEMORY" -- \
    'python3 -B -m rak_energy_efficiency_benchmark run --controller rak --dof 1-7'
docker/run.bash nest --image baselines --rapl -- 'python3 -B -m unittest discover -s rak_energy_efficiency_benchmark/tests -t .'
```

Options of `run` (defaults from `machine.env`): `--controller rak|dls_ik|ccd_ik|mpc_nn_dynamics|pets`, `--dof 7`,
`1-7` or `2,4`, `--pairs`, `--threads`, `--device cpu|cuda`, `--idle-s`, `--max-minutes M`, `--any-resources`.

Fig. 6 alone, from the results: `docker/run.bash nest -- 'python3 -B -m robot_comparison figure'`.

## Adding SpiNNaker2

A SpiNNaker2 run of the RAK model writes the same file shape (per reach: `latency_s` and `energy_j` per tick,
`idle_w`) and its own `resources` block (the board, its chips and clock), for example
`results/rak_tiago7_spinnaker2.json`. To draw it beside the CPU run, add it to
`ENERGY_CONTROLLERS` in `robot_comparison/figure.py`.

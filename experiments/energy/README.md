# experiments/energy: energy and latency on TIAGo, on the CPU (Fig. 6c, d)

How much energy and time each controller spends per 50 ms control tick while it reaches, measured on this machine's
CPU. TIAGo only. SpiNNaker2 measurements of the RAK model are added later, beside the CPU runs.

- **Fig. 6c:** the RAK model on TIAGo with 1 to 7 joints, two graphs. Left, energy per second (J/s) through idle
  (2 s), the reach (25 s) and idle again (2 s), so the rise from idle and the fall back after the reach show; the
  legend gives J/s above idle and how many times 1 DoF's each DoF uses. Right, compute time (ms/s) over the reach,
  with each DoF's ms/s and its multiple of 1 DoF's; 1000 ms/s (real time) is dotted.
- **Fig. 6d:** the same two graphs for every controller on TIAGo 7-DoF (RAK, DLS IK, CCD IK, NN dynamics + MPC, PETS).

SpiNNaker2 runs of the RAK model are drawn beside the CPU ones (dashed in c) once their files exist; see
[Comparing with SpiNNaker2](#comparing-with-spinnaker2).

## The two numbers: J/s and ms/s

Every device is compared on the same two numbers, computed by the same code (`metrics.py`) from the same file shape.
**Reach time** is the controller's own time: one 50 ms control tick per step of the loop, the same on every device.

- **ms/s:** milliseconds of computing per second of reach time. 1000 ms/s is real time; below it the device keeps up.
- **J/s:** joules per second of reach time, two ways:
  - **total:** everything the device's meter counts, its baseline included;
  - **above baseline:** total minus baseline power × the time counted. This is what running the controller adds, and
    what Fig. 6c, d show.
- **Traces (Fig. 6c, d):** J/s with the baseline included, so idle is the baseline power. During the reach it is the
  paced J/s per second of reach time.
- **Paced:** a device paced in real time (SpiNNaker2 runs on a timer and sleeps until the next tick) also spends its
  baseline while it waits. The CPU runs tick after tick without waiting. So `metrics.py` also gives the CPU's *paced*
  numbers: each tick lasts at least 50 ms, and any rest is spent at baseline power. A run slower than real time is
  the same both ways.

`python3 -m experiments.energy compare` prints every result file, CPU and SpiNNaker2 alike, with these
numbers and the resources it was measured on. A file that cannot be compared is listed with the reason.

## What is measured

- **Arm:** TIAGo's kinematic arm (`--plant light` elsewhere in this repo): no physics simulator, the joints follow
  their commands within their speed limits. No simulator runs, so the CPU's power is the controller's own.
- **Reaches:** the arm's 30 test pairs (`PAIRS`), the same task and limits as the paper's runs. Every reach runs the
  full 25 s of reach time (`REACH_S`) and does not stop when the arm settles, so every run has the same length and
  the traces fill the axis. Whether it reached is read at its end.
- **Idle around each reach:** after the arm is placed, 2 s of idle (`IDLE_AROUND_S`), then the reach, then 2 s of idle,
  recorded in 50 ms bins (`idle_before_w`, `idle_after_w`).
- **Controllers, each as in its paper run:**
  - **RAK model:** the trained network `rak_robot_config/tiago_<n>_dof/` run by `rak_inference.RakModel`'s lean loop
    (the joint angles and goal in, the joint targets out) with inference settings (`--settings`, default `paper`:
    NEST 0.1 ms, `THREADS` threads (8)). The paper's RAK files here were measured with the earlier float32 export of the
    same networks (`ExportedNetwork`, kept in the backup), which the lean loop replaces.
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
time; Fig. 6c, d (latency graphs) show by how much.

## Layout

```
experiments/energy/
  machine.env       the machine set-up: CPUs, threads, RAM, clock, reaches per run (change it here)
  host.bash         sudo host.bash prepare | restore: applies machine.env on the host; show: the current state
  metrics.py        J/s and ms/s from any result file, CPU or SpiNNaker2 (the numbers compared)
  machine.py        reads machine.env; the resources a result is defined for, and whether the run had them
  power.py          the CPU's energy counter; idle power
  meter.py          per tick: latency and energy around the controller's two hooks
  controllers.py    the five controllers on TIAGo's kinematic arm (RAK: rak_robot_config through rak_inference)
  run.py            one run (a controller, a DoF), resumable -> results/<controller>_tiago<n>.json
  __main__.py       python -m experiments.energy run | status
  run_all.bash      every run, one after another, then Fig. 6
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
| `PAIRS`, `IDLE_S` | `30`, `10` | Reaches per run; seconds of idle power measured before each run (the baseline). |
| `IDLE_AROUND_S` | `2` | Idle recorded just before and just after every reach. |
| `REACH_S` | `25` | Reach time of every reach; never ended early. |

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
  resources. Fig. 6c, d draws only files measured as set up, and its panel data `fig6cde_energy.csv` gives the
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
experiments/energy/host.bash show                    # current state; "prepared" or what is missing
sudo experiments/energy/host.bash prepare            # apply machine.env (after every boot)
nohup experiments/energy/run_all.bash > /dev/null 2>&1 &   # RAK 1-7 DoF, the others on 7 DoF, then Fig. 6
python3 -m experiments.energy status --watch 60      # one line per run: done / running / stopped / waiting
python3 -m experiments.energy compare                # every result: ms/s, J/s, resources
tail -f experiments/energy/logs/run_all.log          # one line per reach
sudo experiments/energy/host.bash restore            # afterwards: the machine as before
```

On this machine all runs take about 6–7 hours, most of it PETS (about 3 h: 0.6 s of computing per 50 ms tick) and
the RAK model with 6 and 7 joints (about 1.5 h). Runs never overlap, and running `run_all.bash` again after a stop
goes on where it stopped. To measure again from scratch, move `results/` away first.

One run by hand, with the same set-up (the baselines image has NEST and PyTorch):

```bash
source experiments/energy/machine.env
docker/run.bash nest --image baselines --rapl --cpuset "$BENCH_CPUS" --memory "$MEMORY" -- \
    'python3 -B -m experiments.energy run --controller rak --dof 1-7'
```

Options of `run` (defaults from `machine.env`): `--controller rak|dls_ik|ccd_ik|mpc_nn_dynamics|pets`, `--dof 7`,
`1-7` or `2,4`, `--pairs`, `--threads`, `--device cpu|cuda`, `--idle-s`, `--max-minutes M`, `--any-resources`.

Fig. 6 alone, from the results: `docker/run.bash nest -- 'python3 -B -m robot_comparison figure'`.

## The RAK model at other NEST steps

`run --controller rak --settings NAME --results-dir DIR` runs the RAK model with those inference settings
(`rak_inference/settings/`: NEST step, threads, image). The resolution study uses it
([experiments/supplementary/resolution/](../supplementary/resolution/README.md)); its selected settings are what
Fig. 6c, d draws for the RAK model. Without `--settings`, `rak` runs with `paper`.

## Comparing with SpiNNaker2

SpiNNaker2 is measured as in its paper (*The SpiNNaker2 chip: a many-core platform for flexible and scalable
brain-inspired computing*, arXiv:2607.24396):
- **Meter:** the test board's power measurement on the chip's voltage domains;
- **What it counts:** the chip total, which includes periphery, I/O and clock (the paper's Table 2 "total");
- **Baseline:** about 235 mW with the cores asleep at 0.5 V, and not subtracted;
- **Neuron time step:** 1 ms, on a timer.

The CPU side here is measured the same way in every respect that matters:

| | CPU (this folder) | SpiNNaker2 run, to be comparable |
|---|---|---|
| **Task** | `tiago{n}`, the first `PAIRS` test pairs, kinematic arm, 50 ms control tick | the same, through `rak_inference.RakModel`'s lean loop with a SpiNNaker2 back end (`encode` / `step` / `decode`) |
| **Network** | `rak_robot_config/tiago_<n>_dof/trained/` | the same network: `trained/export/` (`python -m rak_training export`) |
| **`latency_s`** per control tick | wall time of `targets()` + `advance()`: encoding the inputs, one 50 ms network step, decoding the targets | wall time from sending one tick's inputs to having its decoded targets, host↔board transfers included |
| **`energy_j`** per control tick | the CPU package, over that same window, total (baseline included) | the chip total over that window, all voltage domains |
| **`idle_w`** | the package with nothing of ours running, 10 s before each run | the chip with the network loaded and the cores asleep, on the same meter |
| **`tick_s`** | 0.05 | 0.05 |
| **Reach** | 25 s of reach time (500 ticks), never ended early | the same |
| **`idle_before_w`, `idle_after_w`** | 2 s of idle just before and after each reach, power per 50 ms bin | the same, on the chip's meter |
| **`resources`** | `machine.py` (CPU, cores, threads, RAM, clock) | `device: "spinnaker2"`, a `label` (e.g. "SpiNNaker2, 1 chip, N of 152 cores, 150 MHz, 0.5 V"), the board, and `as_set_up` |

Points to keep in mind:
- **Energy per tick:** if the board's meter cannot be read per control tick, put a reach's total energy (or average
  power × its wall time) into equal per-tick shares. J/s uses only sums, and the curves of Fig. 6 then show the
  reach's average.
- **Paced or not:** if the SpiNNaker2 run is paced in real time and its energy is read over the whole run, its
  waiting time is included. Compare its *total* J/s with the CPU's *paced total*. The RAK model on the CPU is
  slower than real time at every DoF, so for it the two are the same.
- **Neuron time step:** NEST here steps the neurons every 0.1 ms (`config.json`: `resolution_ms`); SpiNNaker2
  steps them every 1 ms by default. The energy per second is still comparable, but the two networks do not
  compute exactly the same thing. Record the step in `resources`, and check that the SpiNNaker2 run reaches as
  well as the CPU run (`reached`, `final_error_*` in the same file).
- **The host computer:** a SpiNNaker2 run also uses a host computer for encoding, decoding and transfers, and
  the chip's meter does not count it. Here the CPU's numbers include that work. To count it on SpiNNaker2 too,
  read the host's CPU counter (`power.py`) during the run and report it beside the chip's numbers.

Write it as `results/energy/rak_tiago{n}_spinnaker2.json`; `run.py`'s `run_path(controller, n, "spinnaker2")` gives the
name. Then `python3 -m experiments.energy compare` checks it and prints it beside the CPU run, and
`python -m robot_comparison figure` draws it: dashed in Fig. 6c, and as "RAK (SpiNNaker2)" in d and e
(`ENERGY_CONTROLLERS` in `robot_comparison/figure.py`).

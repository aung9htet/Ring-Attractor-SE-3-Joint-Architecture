# rak_energy_efficiency_benchmark: energy and latency on TIAGo, on the CPU (Fig. 6c–e)

How much energy and time each controller spends per 50 ms control tick while it reaches, measured on this machine's
CPU. TIAGo only. SpiNNaker2 measurements of the RAK model are added later, beside the CPU runs.

- **Fig. 6c:** the RAK model on TIAGo with 1 to 7 joints. CPU power over the reach.
- **Fig. 6d:** every controller on TIAGo 7-DoF (RAK, DLS IK, CCD IK, NN dynamics + MPC, PETS). Energy per tick over the reach.
- **Fig. 6e:** the same runs. Compute time (latency) per tick over the reach; the 50 ms tick (real time) is dotted.

## What is measured

- **Arm:** TIAGo's kinematic arm (`--plant light` elsewhere in this repo): no physics simulator, the joints follow
  their commands within their speed limits. No simulator runs, so the CPU's power is the controller's own.
- **Reaches:** the first 5 of the arm's 30 test pairs, the same task and limits as the paper's runs.
- **Controllers, each as in its paper run:**
  - **RAK model:** built only from the exported network in `rak_tiago_inference/configs/tiago{n}/` (`config.json`
    and `weights.npz`), through `ExportedNetwork`. NEST on the CPU, 8 threads.
  - **DLS IK, CCD IK:** the repo's solvers, one thread.
  - **NN dynamics + MPC, PETS:** the trained models of the paper (`results/<name>/training/model.pt`) and their
    planners, PyTorch on the CPU with 8 threads (`--device cuda` runs them on the GPU, whose power is not measured).
- **Per tick (`meter.py`):** every controller computes in two hooks of the shared closed loop, `targets()` and
  `advance()`. Both are timed (`perf_counter`), and the CPU package's energy counter is read around them. The arm's
  own step between them is not counted, nor placement or warm-up.
- **Energy counter (`power.py`):** RAPL through Linux powercap, `/sys/class/powercap/intel-rapl:0/energy_uj`, the
  whole CPU package (AMD Ryzen 9 7900X here). It counts every program, so the machine must be otherwise quiet. The
  package's idle power is measured for 10 s before each run, and the figure subtracts it.
- **Fast ticks:** a DLS IK tick (about 0.5 ms) is shorter than the counter's update (about 1 ms), so one tick's
  reading is coarse; it is unbiased summed over ticks. The figure averages power and energy over 10 ticks (0.5 s of
  reach time).

The time axis is **reach time**: tick k is at k × 50 ms, the same for every controller and for SpiNNaker2. On the CPU
the RAK model needs more than 50 ms of computing per tick with many joints, so its reach takes longer than its reach
time; Fig. 6e shows by how much.

## Layout

```
rak_energy_efficiency_benchmark/
  power.py          the CPU's energy counter; idle power
  meter.py          per tick: latency and energy around the controller's two hooks
  controllers.py    the five controllers on TIAGo's kinematic arm (RAK from rak_tiago_inference only)
  run.py            one run (a controller, a DoF), resumable -> results/<controller>_tiago<n>.json
  __main__.py       python -m rak_energy_efficiency_benchmark run | status
  run_all.bash      every run, one after another, then Fig. 6
  tests/            one DLS IK and one RAK reach with a fake counter
  results/          per reach: reached, errors, idle_w, and per tick latency_s and energy_j
  logs/             run_all.bash's log (not committed)
```

## Run it

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj      # once after every boot: the counter is root-only
nohup rak_energy_efficiency_benchmark/run_all.bash > /dev/null 2>&1 &   # RAK 1-7 DoF, then the others on 7 DoF, then Fig. 6
python3 -m rak_energy_efficiency_benchmark status --watch 60    # one line per run: done / running / stopped / waiting
tail -f rak_energy_efficiency_benchmark/logs/run_all.log
```

Nothing else heavy should run meanwhile (no other runs or simulators): the counter covers the whole CPU. Runs never
overlap. One run by hand (the baselines image has NEST and PyTorch):

```bash
docker/run.bash nest --image baselines --rapl -- 'python3 -B -m rak_energy_efficiency_benchmark run --controller rak --dof 1-7'
docker/run.bash nest --image baselines --rapl -- 'python3 -B -m rak_energy_efficiency_benchmark run --controller dls_ik --dof 7'
docker/run.bash nest --image baselines --rapl -- 'python3 -B -m unittest discover -s rak_energy_efficiency_benchmark/tests -t .'
```

Options of `run`: `--controller rak|dls_ik|ccd_ik|mpc_nn_dynamics|pets`, `--dof 7`, `1-7` or `2,4`, `--pairs 5`,
`--threads 8`, `--device cpu|cuda`, `--idle-s 10`, `--max-minutes M`.

## Adding SpiNNaker2

A SpiNNaker2 run of the RAK model writes the same file shape (per reach: `latency_s` and `energy_j` per tick,
`idle_w`), for example `results/rak_tiago7_spinnaker2.json`. To draw it beside the CPU run, add it to
`ENERGY_CONTROLLERS` in `robot_comparison/figure.py`.

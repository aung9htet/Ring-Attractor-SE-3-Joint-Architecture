# Supplementary: the RAK model at four NEST steps

How the NEST step (resolution) changes the RAK model's accuracy, latency, energy and speed, on TIAGo 1–7 DoF (the
kinematic arm), 30 reaches per run. Only the step differs between the four configurations
(`ring_attractor_kinematics/configuration/inference/resolution_{0.1,0.2,0.5,1.0}.yaml`). Everything else is the same:
- **the network:** the exported one, `rak_tiago_inference/configs/tiago{n}/`, the one behind the paper's energy runs;
- **NEST:** 3.10, built for this CPU (`docker/Dockerfile.nest_fast`);
- **the inference code:** the improved inference (`rak_tiago_inference/network_improved.py`). At 0.1 ms it gives the same spikes as the exported network, which `tune` checks.
- **threads and OpenMP:** chosen once by `tune`;
- **the machine:** `rak_energy_efficiency_benchmark/machine.env`'s fast set-up: 8 cores, both threads of each, the clock fixed;
- **the task:** fixed 25 s reaches, with 2 s of idle on each side recorded in even 50 ms bins.

The reference is the paper's runs (`rak_energy_efficiency_benchmark/results/rak_tiago{n}.json`: NEST 2023, 0.1 ms,
8 threads); nothing of it is rerun. The coarsest step that reaches as well as the paper's runs on every DoF
(`experiment.yaml`: `selection`) becomes Fig. 6c, d's RAK model
(`ring_attractor_kinematics/configuration/inference/selected.yaml`).

| File | What it is |
|---|---|
| `experiment.yaml` | DoFs, configurations (run order), reaches, the reference, the selection rule, the tune plan |
| `run.bash` | the whole study: fast image → `tune` → every configuration on every DoF → `select` → figures; resumable |
| `tune.py` | exactness at 0.1 ms; threads × OpenMP (`tune/settings.env`, `tune/tiago_7_dof.json`) |
| `study.py` | the files, the table, `select`, `status` (host: standard library and PyYAML) |
| `results/<config>/tiago_<n>_dof.json` | one run each (the energy benchmark's format, plus `config`) |
| `../../../figures/supplementary/resolution.py` | the figure: `figures/supplementary/output/supp_resolution.*` |

```bash
sudo rak_energy_efficiency_benchmark/host.bash prepare           # if not prepared already
nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &      # about 6 h
tail -f experiments/supplementary/resolution/logs/run.log
python3 -m experiments.supplementary.resolution status --watch 60
python3 -m experiments.supplementary.resolution table           # every run beside the paper's
sudo rak_energy_efficiency_benchmark/host.bash restore           # afterwards
docker/run.bash nest -- 'python3 -B -m figures.supplementary.resolution'    # the figure again
```

# experiments/supplementary/resolution: the RAK model at four NEST steps

How NEST's step (resolution) changes the RAK model's accuracy, latency, energy and speed on TIAGo 1–7 DoF (the kinematic
arm), 30 reaches per run. The networks are `rak_robot_config/tiago_<n>_dof` (trained/); the four inference settings
(`rak_inference/settings/resolution_{0.1,0.2,0.5,1.0}.yaml`) differ only in the step. Everything else is the same for
all: NEST 3.10 built for this CPU (the fast image), the lean loop, the threads and OpenMP setting `tune` chose, the
machine (`experiments/energy/machine.env`, its fast set-up) and the task (fixed 25 s reaches, 2 s of idle on each side).

The reference is the paper's runs (`results/energy/rak_tiago{n}.json`: NEST 2023, 0.1 ms, 8 threads). The coarsest step
whose every DoF reaches as well as the paper's runs (`experiment.yaml`: `selection`) is written to `selected.yaml`, and
Fig. 6c, d draws the RAK model's runs at that step.

| File | What it is |
|---|---|
| `experiment.yaml` | the networks, DoFs, settings (run order), reaches, the reference, the selection rule, the tune plan |
| `run.bash` | the whole study: train the networks if needed → fast image → `tune` → every setting on every DoF → `select` → figures |
| `tune.py` | threads × OpenMP for the lean loop (`tune/settings.env`, `tune/record.json`) |
| `study.py` | the files, the table, `select`, `status` (runs on the host: standard library and PyYAML) |
| `results/supplementary/resolution/<settings>/tiago_<n>_dof.json` | one run each (the energy benchmark's format) |
| `analysis/supp_resolution.py` | the figure: `analysis/figures/supp_resolution.*` |

```bash
sudo experiments/energy/host.bash prepare                     # if not prepared already
nohup experiments/supplementary/resolution/run.bash > /dev/null 2>&1 &      # about 6 h
tail -f experiments/supplementary/resolution/logs/run.log
python3 -m experiments.supplementary.resolution status --watch 60
python3 -m experiments.supplementary.resolution table          # every run beside the paper's
sudo experiments/energy/host.bash restore                     # afterwards
docker/run.bash nest -- 'python3 -B -m analysis figure supp_resolution fig6'
```

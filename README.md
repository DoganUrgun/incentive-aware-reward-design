# Incentive-Aware Reward Design

Reproduce the cooperative reward design experiments in Forced Coordination, Asymmetric Advantages and Level-Based Foraging. The incentive module measures which actions a reward encourages and how agents share credit.

[Study guide](STUDIES.md) | [Results](results/) | [Prompts](prompts/)

## Install

Use Python 3.9 and a clean virtual environment. Run these commands from the repository root.

```text
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

```text
python -m pip install pip==24.0 setuptools==65.5.0 wheel==0.38.4
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --no-build-isolation gym==0.17.2 overcooked-ai==1.1.0
python -m pip install -r requirements.txt
python run.py check
```

## Reproduce Table 2

The supplied reward programs run locally without an API key. Preview the workload with `--plan`, then run the desired task.

```text
python run.py reproduce fc --plan
python run.py reproduce fc
python run.py reproduce aa
python run.py reproduce lbf
```

For a smaller run, use `python run.py reproduce fc --methods manual --seeds 710 --output runs/example`.

Each study writes `summary.csv` and `contrasts.csv` under `runs/<study>/report/`. To redraw Figure 3 from the supplied data, run `python results/figure3/plot.py`.

## Project files

| Path | Purpose |
|---|---|
| `run.py`, `summarize.py` | Run studies and calculate summary statistics |
| `configs/`, `rewards/` | Training settings, policy seeds and reward programs |
| `incentive_aware/` | Training, diagnostics and optional reward search |
| `mappo/`, `overcooked/` | Policy learner and environment adapter |
| `repair.py`, `credit.py` | Worked example and credit allocation analysis |
| [Study guide](STUDIES.md) | Controls and search settings |
| [Third-party notices](THIRD_PARTY_NOTICES.md) | Simulator sources |

# TraceCalib-SE

TraceCalib-SE is a Python toolkit for measuring uncertainty in software engineering agents. It normalizes Mini-SWE-agent and Agentless traces, extracts features from the observed trajectory prefix, and evaluates failure prediction, stage attribution, selective interventions, and model-family portability. It also includes tools for analyzing review activity in agent-authored pull requests.

This repository contains source code, configuration, and tests. Manuscripts, study outputs, and private research inputs are maintained separately.

## Install and verify

The setup below uses Python 3.11. From the repository root on Linux or macOS, create and activate a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, call the virtual environment's Python directly.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements file installs TraceCalib-SE and the development, analysis, and reporting dependencies declared in [pyproject.toml](pyproject.toml). To install only the base package, use `python -m pip install -e .`.

Run the following checks from the repository root. On Windows, substitute `.\.venv\Scripts\python.exe` for `python`.

```bash
python scripts/validate_config.py
python -m pytest tests/test_schema.py tests/test_adapters.py tests/test_prefix_features.py tests/test_chat_messages.py tests/test_metrics.py tests/test_rq5.py
python scripts/smoke_rq5.py --output-dir artifacts/smoke/rq5
```

These checks use local or synthetic inputs and run without a GPU, Docker, model weights, or API credentials. The final command tests the reporting pipeline with synthetic data. Use its outputs only to verify the software.

The repository also includes tests for study-specific scripts. Those tests can require frozen manifests, review evidence, or other experiment inputs. The command above is the data-free suite run by the public CI workflow.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/tracecalib/adapters/`](src/tracecalib/adapters/) | Normalize agent trajectories into shared events. |
| [`src/tracecalib/instrumentation/`](src/tracecalib/instrumentation/) | Define trace schemas, checkpoint observations, and redaction. |
| [`src/tracecalib/features/`](src/tracecalib/features/) | Extract features from the observed trace prefix. |
| [`src/tracecalib/analysis/`](src/tracecalib/analysis/) and [`src/tracecalib/evaluation/`](src/tracecalib/evaluation/) | Build risk models and evaluate discrimination, calibration, and portability. |
| [`src/tracecalib/control/`](src/tracecalib/control/) and [`src/tracecalib/rq4/`](src/tracecalib/rq4/) | Apply intervention policies and validate human-reviewed labels. |
| [`configs/`](configs/), [`scripts/`](scripts/), and [`tests/`](tests/) | Configure, run, and test the workflows. |

## Set up an experiment

- **Datasets.** [The dataset registry](configs/datasets.yaml) specifies the SWE-bench Verified and AIDev sources and revisions. Use `python scripts/download_datasets.py --dataset swebench_verified` or `python scripts/download_datasets.py --dataset aidev` to acquire an individual dataset. The downloader records resolved revisions and file checksums. Keep raw data and generated manifests local, and consult the dataset terms before redistributing any content.
- **Benchmark harness.** [The agent configuration](configs/agents.yaml) lists the upstream Mini-SWE-agent, Agentless, and SWE-bench repositories and their revisions. Obtain the required checkouts separately. Benchmark execution also needs Docker and the harness images for the selected tasks.
- **Local models.** Install the platform-appropriate PyTorch build and `python -m pip install -e '.[local]'` for local serving. Acquire the selected weight revision from [the model configuration](configs/models.yaml) and follow its access terms. Use `python scripts/preflight.py --write artifacts/private/machine_manifest.json` to record local prerequisites.
- **API models.** Supply your own credentials using your local environment and [the example variable names](.env.example). Verify the exact provider route and set request budgets before execution. Keep credentials and provider billing records local.
- **Study-specific workflows.** Experiment, annotation, or analysis scripts that take frozen manifests, evidence, or model outputs require those separately governed inputs. Validate the configuration and run a small pilot before scaling a new experiment.

## Reproducibility

- Keep train, calibration, and test repositories disjoint, and keep task variants in the same split.
- Use only observations available at the requested checkpoint for prediction. Reserve gold patches and hidden test outcomes for offline evaluation.
- For model-family transfer, exclude the target family from fitting and calibration. Track infrastructure and provider failures separately from agent failures.
- Record revisions, input checksums, seeds, and failure dispositions with each run. Keep private traces, reviewer materials, model weights, and secrets out of Git.

## License

Original TraceCalib-SE code is licensed under [Apache-2.0](LICENSE). Upstream agents, benchmarks, datasets, and models retain their own licenses and terms.

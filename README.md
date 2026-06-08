# CUJBench: Anonymous Review Corpus

Anonymous review corpus release for **CUJBench: Benchmarking LLM-Agent on Cross-Modal Failure Diagnosis from Browser to Backend**.

CUJBench is a benchmark for failure diagnosis that combines browser-visible evidence with backend observability in a diagnostic setting. This repository contains the frozen review-period corpus artifact under `artifacts/`, together with its manifest and a helper script for restoring the corpus into a local workspace.

## Corpus Stats

- 87 scenarios total
- 59 OpenTelemetry Demo scenarios
- 28 Tractor Store scenarios
- 5 scenario families spanning browser-visible, backend-observable, and cross-modal diagnostic regimes

### Scenario Taxonomy

| Family | Apps | Representative Signal | Easy | Medium | Hard | N |
|---|---|---|---:|---:|---:|---:|
| Baseline | Both | Healthy end-to-end CUJs with no injected failure | 2 | 0 | 0 | 2 |
| Browser proxy faults | Both | HAR, screenshots, DOM, console, and browser-visible timing or content anomalies | 5 | 48 | 3 | 56 |
| Backend flag faults | OTel Demo | Recent changes, traces, logs, metrics, and backend service symptoms | 0 | 4 | 0 | 4 |
| Compound faults | OTel Demo | Cross-modal evidence linking browser symptoms with backend change or telemetry signal | 0 | 0 | 18 | 18 |
| Frontend mutations | Tractor Store | Event-flow drift, listener failures, and browser state inconsistencies | 0 | 3 | 4 | 7 |

## Quick Start

```bash
git clone <repo-url>
cd cuj-bench-corpus
git lfs pull
uv sync --group dev
```

Restore the corpus into the repository workspace:

```bash
uv run cujbench restore --dest .
```

This extracts a `scenarios/` directory into the destination path. If you want
to restore a non-default archive, pass `--bundle /path/to/archive.tar.gz`.

## Browse Example Scenarios

If you want to inspect a few representative released scenarios without
restoring the full bundle, see [examples/](examples).

## Repository Layout

```text
cuj-bench-corpus/
├── artifacts/        # Corpus bundle and manifest
├── docs/             # Evaluation documentation
├── examples/         # Small browseable subset of released scenarios
├── harness/          # Source code of the evaluation harness
├── scripts/          # Restore helper
├── tests/            # Python tests for the harness
├── .env.example      # Environment variable template
└── batch_config.json # Batch-evaluation concurrency configuration
```

## Run Evaluation

Set `OPENROUTER_API_KEY` in `.env`, then run a single evaluation:

```bash
uv run cujbench eval \
  --scenario-id SCEN-005-cart-failure \
  --baseline agent-full \
  --model anthropic/claude-sonnet-4.6
```

Supported baselines:

- `agent-full`
- `agent-browser-only`
- `baseline-retrieval`

For batch runs, model roster details, and output layout, see
[docs/evaluation.md](docs/evaluation.md).

## Restored Scenario Layout

After extraction, the corpus is organized under `scenarios/`:

```text
scenarios/
├── registry.json
├── taxonomy/
├── eval_sets/
└── SCEN-xxx-.../
    ├── browser/
    │   └── screenshots/
    ├── context/
    │   └── alert.json
    ├── ground_truth/
    │   ├── root_cause.json
    │   └── reference_trajectory.json
    └── tool_cache/
```

Each scenario directory contains the frozen evidence exposed to agents through the deterministic tool interface, together with the corresponding ground-truth annotation files used for scoring.

In evaluation:

- `tool_cache/` is the main interface exposed to the agent. Tool calls are answered from these precomputed files rather than from a live system, which keeps runs deterministic and directly comparable.
- `browser/screenshots/` backs the screenshot-viewing tool.
- `context/alert.json` provides the initial incident prompt shown to the agent.
- `ground_truth/` contains the reference labels and trajectory files used after the run for scoring.

## Scenario ID Convention

- `SCEN-0xx-*` IDs correspond to **OpenTelemetry Demo**
- `SCEN-1xx-*` IDs correspond to **Tractor Store**

For the full mapping and metadata for every scenario, see `scenarios/registry.json`.

## Notes

- The main dataset artifact is the tarball in `artifacts/`.
- Integrity and bundle metadata are recorded in the adjacent manifest JSON.
- This repository is intentionally anonymized for review and includes the frozen corpus artifact, representative examples, and the evaluation harness.

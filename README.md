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
```

Restore the corpus into a local directory:

```bash
bash scripts/restore_scenario_bundle.sh \
  --bundle artifacts/cuj-scenarios-review-public-2026-04-25-15bf9db.tar.gz \
  --dest /path/to/workspace
```

This extracts a `scenarios/` directory into the destination path.

## Browse Example Scenarios

If you want to inspect a few representative released scenarios without
restoring the full bundle, see [examples/](examples).

## Extracted Layout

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
- This repository is intentionally corpus-only for anonymous review.

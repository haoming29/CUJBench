# CUJBench: Anonymous Review Corpus

Anonymous review corpus release for **CUJBench: Benchmarking LLM-Agent on Cross-Modal Failure Diagnosis from Browser to Backend**.

CUJBench is a benchmark for failure diagnosis that combines browser-visible evidence with backend observability in a diagnostic setting. This repository contains the frozen review-period corpus artifact under `artifacts/`, together with its manifest and a helper script for restoring the corpus into a local workspace.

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

## Notes

- The main dataset artifact is the tarball in `artifacts/`.
- Integrity and bundle metadata are recorded in the adjacent manifest JSON.
- This repository is intentionally corpus-only for anonymous review.

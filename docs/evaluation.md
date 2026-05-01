# CUJBench Evaluation

This repository includes the released CUJBench evaluation harness for running
agents against the restored scenario corpus.

## Prerequisites

- Python 3.11+
- `uv`
- A restored `scenarios/` directory, either:
  - at the repository root, or
  - in another location referenced by `CUJBENCH_SCENARIOS_DIR`
- An LLM API key
  - recommended: `OPENROUTER_API_KEY`

## Install

```bash
uv sync
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. If your restored corpus is not located at
`./scenarios`, also set:

```bash
CUJBENCH_SCENARIOS_DIR=/absolute/path/to/scenarios
```

## Restore The Corpus

If you want to restore the released corpus into this repository:

```bash
uv run cujbench restore --dest .
```

This creates `./scenarios`, which the harness will detect automatically.
If you need a specific archive, pass `--bundle /path/to/archive.tar.gz`.

## Run One Evaluation

```bash
uv run cujbench eval \
  --scenario-id SCEN-005-cart-failure \
  --baseline agent-full \
  --model anthropic/claude-sonnet-4.6
```

Other supported baselines:

- `agent-full`
- `agent-browser-only`
- `baseline-retrieval`

## Available Models

The current evaluation roster is:

| Model | Notes |
|---|---|
| `anthropic/claude-sonnet-4.6` | Frontier model via OpenRouter |
| `openai/gpt-5.4` | Frontier model via OpenRouter |
| `google/gemini-3.1-pro-preview` | Frontier model via OpenRouter |
| `qwen/qwen3-vl-235b-a22b-instruct` | Open-source vision-language model |
| `z-ai/glm-4.6v` | Open-source multimodal model |
| `meta-llama/llama-4-scout:groq` | Llama 4 Scout pinned to the Groq provider |

These defaults are used by `cujbench batch`. You can also pass other
LiteLLM-compatible model IDs directly to `cujbench eval`.

Example browser-only run:

```bash
uv run cujbench eval \
  --scenario-id SCEN-113-ts-checkout-fragment-500 \
  --baseline agent-browser-only \
  --model openai/gpt-5.4
```

Example retrieval baseline:

```bash
uv run cujbench eval \
  --scenario-id SCEN-005-cart-failure \
  --baseline baseline-retrieval \
  --model google/gemini-3.1-pro-preview
```

Outputs are written under `results/trial_NNN_TIMESTAMP/` by default.

## Run Batch Evaluation

```bash
uv run cujbench batch --smoke
```

For a custom slice:

```bash
SCENARIOS="SCEN-001-baseline SCEN-005-cart-failure" \
MODELS="anthropic/claude-sonnet-4.6 openai/gpt-5.4" \
BASELINES="agent-full baseline-retrieval" \
uv run cujbench batch
```

Concurrency is controlled by `batch_config.json`.

The direct module forms `python -m harness.run_eval` and
`python -m harness.run_batch` also work, but the installed `cujbench` entry
point is the intended UX.

## Output Layout

Each run writes:

```text
results/trial_NNN_TIMESTAMP/
└── SCEN-xxx-.../
    └── baseline/
        └── model_slug/
            ├── trajectory.json
            ├── transcript.json
            └── scores.json
```

- `trajectory.json`: ordered tool calls, submission, and final answer
- `transcript.json`: full step trace or retrieval transcript
- `scores.json`: deterministic scoring against released ground truth

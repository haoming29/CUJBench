# Example Scenarios

This folder is a **browsable preview** of CUJBench for readers who want to see
the released scenario structure without restoring the full archive.

The files under `examples/scenarios/` are copied **verbatim from the released
review bundle** in `artifacts/cuj-scenarios-review-public-2026-04-25-15bf9db.tar.gz`.
They are intentionally sourced from the release artifact rather than the evolving
internal capture tree, so the preview matches what was actually packaged.

## Included Scenarios

- `SCEN-005-cart-failure`: OTel Demo backend failure with traces, logs, recent changes, and a grounded cart root cause
- `SCEN-020-payment-100pct-plus-checkout-delay`: OTel Demo compound fault linking a backend payment failure with checkout latency
- `SCEN-049-reviews-llm-rate-limit`: OTel Demo proxy fault with a clear `429` browser/API failure path
- `SCEN-113-ts-checkout-fragment-500`: Tractor Store micro-frontend proxy failure affecting checkout/cart composition
- `SCEN-121-ts-cart-event-wrong-name`: Tractor Store frontend mutation showing a broken custom-event contract

## What To Open First

For any example scenario, start with:

1. `context/alert.json`
2. `tool_cache/get_cuj_report.json`
3. `ground_truth/root_cause.json`
4. one screenshot under `browser/screenshots/`

Then open one or two modality-specific files depending on the scenario:

- OTel Demo backend cases: `tool_cache/get_traces.json`, `search_logs.json`, `get_recent_changes.json`
- Tractor Store frontend cases: `tool_cache/get_browser_console.json`, `get_network_requests.json`, `get_frontend_spans.json`

## Layout

```text
examples/
├── README.md
├── registry.json
└── scenarios/
    └── SCEN-xxx-.../
        ├── browser/screenshots/
        ├── context/alert.json
        ├── ground_truth/
        └── tool_cache/
```

`examples/registry.json` is a five-scenario subset of the released registry so
the preview keeps the same basic navigation model as the full corpus.

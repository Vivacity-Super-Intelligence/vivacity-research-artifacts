# Vivacity Research Artifacts

This research artifact documents two separate experiments on identification in simulated mechanical systems.

| Study | Included results | Unit |
| --- | --- | --- |
| The Machine Doesn't Tell You Its Physics | Two exploratory selector panels using four probes and a common numerical fitter. Historical fitter comparison and plant-only detection sensitivities. | Plant |
| Nothing Moves Alone | Matched 2–4 DoF confirmatory results, 5–6 DoF descriptive scaling results and post hoc edge-threshold sensitivity. | Mechanical system |

## Run the checks

Run from the repository root with Python 3.11 or newer. No external packages, credentials or network calls are needed.

    python scripts/verify_aggregates.py

The script checks family and tier weighting, paired mean differences, applicable denominators, the frozen threshold graph counts, Holm adjustment inputs and scaling failure accounting. The data files retain the aggregate interval endpoints. Re-estimating those intervals from repeated runs requires the original system-level archive.

## Evidence boundaries

The two studies use different systems, budgets, endpoints and cohorts. Keep their metrics and denominators separate. The four-probe rail panels use a deterministic reference instrument with quantized position measurements. Their two same-host blocks do not establish independent execution waves. The 2–4 DoF coupled-mechanics comparison uses the frozen pooled NRMSE and typed macro-F1 co-primary tests. The 4-DoF exact graph comparison and alternate thresholds are descriptive.

The source archives for independent replay are held by the project custodian. This aggregate release contains no protected assessment waveforms, hidden seeds, row-level traces, API credentials, model weights or personal data. The executable check reproduces reductions available from the released summaries. The measurements concern simulated dynamics.

See [Data dictionary](DATA_DICTIONARY.md) for fields and effect directions.

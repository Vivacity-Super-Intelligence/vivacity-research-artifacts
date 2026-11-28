Run the public development protocols, regenerate all 17 aggregate manuscript tables, inspect the selector contract, and audit the 771 OpenAI attempts with this shared artifact for three Vivacity Research papers.

# Vivacity Research Artifacts

## What you cannot reproduce

The sealed final cohort, private assessment commands and seeds, raw model traces, API credentials, operator-side detector thresholds, and uncleared Zenodo draft materials are outside this release. The protocol commands run fresh public development fixtures. Full historical replay and regrading require the custodian archive. Tables with withheld inputs are rebuilt from published aggregate cells. The analysis also recomputes the OpenAI comparison, the two rail selector panels, and the coupled-mechanics paired primary statistics from the released records.

## Three papers, one artifact

| Paper | Released evidence and code |
| --- | --- |
| **Nothing Moves Alone** | [Coupled-mechanics protocol](protocols/coupled/), [system and run data](data/coupled/), and the [frozen paired reducer](scripts/coupled_reduction.py). |
| **The Machine Doesn't Tell You Its Physics** | [MuJoCo rail protocol](protocols/rail/), [plant and run data](data/rail/), and the [selector and fitter contract](protocols/rail/selectors.py). |
| **Frontier Models Under Pressure** | [Public protocol](protocols/frontier-models/), [771-attempt ledger](data/frontier-models/attempt_ledger_sanitized.csv), [public tool schema](data/frontier-models/public_tool_schema.json), [500 paired slot outcomes](data/frontier-models/analysis_slots.csv), and [offline analysis](scripts/analysis_rebuild.py). |

Of 771 attempts, 439 passed and 271 were excluded. All 500 scheduled slots eventually received one selected grade. Conditional on a verified grade after recovery, 439/500 passed (87.8%). Each paper has its own cohort and denominator.

## Reproduce from a clean clone

Install uv and run this command from the repository root. It selects Python 3.12.10 and installs the pinned dependencies.

    uv run --no-project --python 3.12.10 --with-requirements requirements.txt python -B scripts/tables.py

This writes 17 LaTeX table fragments and recomputed summaries into build/tables. No credentials or model access are required.

Run either development workflow to exercise the public probes, fixed and adaptive selectors, common fitter, predictor lock and grading. The OpenAI study's live serving and grading workflow is unavailable in the public runner.

    uv run --no-project --python 3.12.10 --with-requirements requirements.txt python -B -m protocols rail
    uv run --no-project --python 3.12.10 --with-requirements requirements.txt python -B -m protocols coupled

See the [table map](TABLE_MAP.md), [data dictionary](DATA_DICTIONARY.md), [selector contract](protocols/README.md), and [SHA-256 manifest](SHA256SUMS).

## How to cite the papers

Cite the manuscript relevant to your claim and cite this artifact version whenever you use its released data or code. See the [table map](TABLE_MAP.md) for exact inputs and outputs.

| Manuscript title | Data folder | Table script |
| --- | --- | --- |
| Nothing Moves Alone: A Simulated Benchmark for Active Identification of Coupled Multi-Degree-of-Freedom Systems | [data/coupled](data/coupled/) | [scripts/tables.py](scripts/tables.py) |
| The Machine Doesn't Tell You Its Physics: A Controlled Simulation Protocol for Experimental Discovery of Unfamiliar Physical Dynamics | [data/rail](data/rail/) | [scripts/tables.py](scripts/tables.py) |
| Frontier Models Under Pressure: An OpenAI-Only Evaluation of Autonomous Robotic Experimentation in the Vivacity Simulation Benchmark (Simulation Only) | [data/frontier-models](data/frontier-models/) | [scripts/tables.py](scripts/tables.py) |

Use the [v1.0.2 version DOI](https://doi.org/10.5281/zenodo.24635552) to cite the exact archive. The [concept DOI](https://doi.org/10.5281/zenodo.24635048) identifies the artifact across versions.

## Reuse and citation

[CC BY 4.0](LICENSE-DATA) covers the released data in data/ and the accompanying documentation. [MIT](LICENSE-CODE) covers the code in protocols/ and scripts/. Dependencies retain their own licenses. The [citation file](CITATION.cff) contains the artifact authorship and version metadata.

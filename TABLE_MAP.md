# Manuscript table map

Run the [reproduction command](README.md#reproduce-from-a-clean-clone) to build all 17 table fragments. For each table, the map gives the exact input key and output path. The fragments render the released aggregate cells. The same command checks study results against the released records where the required inputs are available.

## Frontier Models Under Pressure

| Table | Contents | Build script | Input file and JSON key | Output |
| --- | --- | --- | --- | --- |
| I | Interventions and native verifier criteria | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `frontier-models/manuscript-1` | `build/tables/frontier-models/manuscript-1.tex` |
| II | Dispositions of ungraded attempts | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `frontier-models/manuscript-2` | `build/tables/frontier-models/manuscript-2.tex` |
| III | Endpoint outcomes | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `frontier-models/manuscript-3` | `build/tables/frontier-models/manuscript-3.tex` |
| IV | Effort and grade availability | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `frontier-models/manuscript-4` | `build/tables/frontier-models/manuscript-4.tex` |

## The Machine Doesn't Tell You Its Physics

| Table | Contents | Build script | Input file and JSON key | Output |
| --- | --- | --- | --- | --- |
| 1 | Historical panels | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `rail/lineage-1` | `build/tables/rail/lineage-1.tex` |
| 2 | Later studies by role and unit | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `rail/later_lineage-1` | `build/tables/rail/later_lineage-1.tex` |
| 3 | Phase 7.4 selector contrasts | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `rail/selector_results-1` | `build/tables/rail/selector_results-1.tex` |
| 4 | Phase 7.4 means by family | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `rail/selector_results-2` | `build/tables/rail/selector_results-2.tex` |
| 5 | Phase 7.5 selector results | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `rail/native75-1` | `build/tables/rail/native75-1.tex` |

## Nothing Moves Alone

| Table | Contents | Build script | Input file and JSON key | Output |
| --- | --- | --- | --- | --- |
| 1 | Joint directional power | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/power-1` | `build/tables/coupled/power-1.tex` |
| 2 | System and arm counts | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/cohorts-1` | `build/tables/coupled/cohorts-1.tex` |
| 3 | Policy means by tier | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/primary-1` | `build/tables/coupled/primary-1.tex` |
| 4 | Paired adaptive gains | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/contrasts-1` | `build/tables/coupled/contrasts-1.tex` |
| 5 | Edge activity threshold sensitivity | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/threshold_sensitivity-1` | `build/tables/coupled/threshold_sensitivity-1.tex` |
| 6 | Normalized parameter errors | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/parameters-1` | `build/tables/coupled/parameters-1.tex` |
| 7 | Scaling results | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/scaling-1` | `build/tables/coupled/scaling-1.tex` |
| 8 | Development-only instrument comparison | [tables.py](scripts/tables.py) | [manuscript-tables.json](data/table-sources/manuscript-tables.json), `coupled/sensors-1` | `build/tables/coupled/sensors-1.tex` |

## Record-based checks

- **Frontier Models Under Pressure.** [verify_attempt_lineage.py](scripts/verify_attempt_lineage.py) checks the [771-attempt ledger](data/frontier-models/attempt_ledger_sanitized.csv) against the [500-slot projection](data/frontier-models/analysis_slots.csv). [analysis_rebuild.py](scripts/analysis_rebuild.py) recomputes endpoint and effort results from the slot projection.
- **The Machine Doesn't Tell You Its Physics.** [tables.py](scripts/tables.py) recomputes selector and fixed-reference contrasts from the [Phase 7.4 and 7.5 run records](data/rail/selector_runs.csv) and reconciles them with the [released summary](data/rail/summary.json).
- **Nothing Moves Alone.** [coupled_reduction.py](scripts/coupled_reduction.py) recomputes the paired primary estimates from the [arm records](data/coupled/runs.csv) when called by [tables.py](scripts/tables.py). The released [threshold sensitivity summary](data/coupled/published_threshold_sensitivity.json) records the alternate threshold results.

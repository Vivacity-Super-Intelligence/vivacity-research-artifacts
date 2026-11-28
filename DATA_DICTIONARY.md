# Released data and its units

## Frontier Models Under Pressure

- data/frontier-models/attempt_ledger_sanitized.csv contains all 771 captured attempts. slot_id is a release alias for the task, scenario_block, endpoint and effort tuple. attempt_alias uniquely identifies a captured request sequence. parent_attempt_alias is empty for the first local attempt.
- terminal_classification preserves the reason for each graded pass or failure and identifies excluded attempts. exclusion_category distinguishes HTTP 429, transport, financial preflight, deadline and interrupted captures. grade is empty for exclusions. An excluded attempt never supplies a verified grade.
- analysis_slots.csv holds one selected and first-attempt outcome per scheduled slot. Cost fields are estimates or conservative exposure under dated rates. Scenario aliases B1 through B4 are meaningful within task only.
- analysis_physical_measurements.csv contains aggregate control and prediction summaries. The public contract and scenario-block allocation are in the JSON files. Per-slot detector rules and the private scenario registry are withheld.

## The Machine Doesn't Tell You Its Physics

- data/rail/selector_runs.csv contains 96 scripted arms from Phase 7.4 and 120 from Phase 7.5. Each method uses four public probes and a common fitter. Per-plant NRMSE averages four held-out command scores. A negative selector-minus-fixed difference favors the selector.
- selector_systems.csv gives one row per plant in each panel. Aliases pair policies within a panel. The two serial blocks on a host do not establish independent waves.
- historical_fitter_pairs.csv records the earlier matched B-versus-C comparison from 12 separate validation plants. model_panel_74.csv and model_panel_75.csv record the local model subpanels. The 7.5 startup attempts that ended before arm execution are counted in model_panel_75_attempts.csv.
- The reported minimum detectable differences assume independent approximately Gaussian paired contrasts and no additional wave-level variance. The final evaluation cohort is sealed.

## Nothing Moves Alone

- data/coupled/runs.csv contains 1,050 scheduled arms across development, the reported confirmatory comparison and the separate scaling experiment. system_id pairs arms within the study. The published confirmatory sample has 130 systems, with 260 completed arms. Failed arms have no NRMSE or graph score.
- systems.csv lists the 265 distinct development, confirmatory and scaling systems separately by phase. parameter_errors.csv provides registered normalization and coefficient error on support. The frozen primary comparison weights the 15 dimension-by-family strata equally. Positive gains favor adaptive acquisition.
- The alternate activity thresholds rescore locked coefficients without refitting. Exact recovery requires every typed edge to match. Runtime and arm means use completed arms. Scaling paired means use complete pairs.

The table-sources directory contains the approved typesetting values for all 17 tabular blocks across the manuscripts. It covers aggregate-only results such as the historical cohort registers, Monte Carlo power and threshold sensitivity. The offline reducer independently recomputes the comparisons supported by the released records.

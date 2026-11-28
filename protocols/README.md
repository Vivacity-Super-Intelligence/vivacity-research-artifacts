# Public experiment and selector contract

## Frontier Models Under Pressure

The [OpenAI study protocol](frontier-models/) links the public task and tool contracts to the attempt and slot audit.

## Rail discovery

The registered families are viscous, quadratic and delayed. The native MuJoCo carriage exposes the seven force probes in rail/phase_2_1/physical.py. Each probe spends one credit. The reference sensor reports position at 10 Hz with 1 mm quantization and deterministic reset. The registered ranges are in rail/prototype/simulator.py. The common finite-grid fitter uses quantization-aware loss in rail/phase_2_1/inference.py.

The selector accepts only prior public readings. Fixed chooses the next unused member of the four-probe schedule. Receding information scores joint observation entropy for two unused probes and replans after seeing the first observation. Both hand four public readings to the same fitter. The grader compares the locked predictor with actual trajectories on distinct public demo inputs.

## Coupled mechanics

coupled/physics.py generates development plants from the registered mass, damping and stiffness ranges. coupled/experiment.py defines legal force waveforms, public observations and energy and credit enforcement. coupled/policies.py accepts legal probe IDs and public history and returns one legal probe. Fixed orthogonal and adaptive information policies use the same fitter in coupled/estimation.py. coupled/metrics.py computes trajectory error and typed graph scores. The demo uses public evaluation waveforms created for this release.

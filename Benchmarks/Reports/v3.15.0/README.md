# SwiftSci 3.15.0 Reproducibility Archive & Evidence Index

This directory indexes the release-gate evidence for **SwiftSci `3.15.0`** on branch `release/3.15.0` (commit `e60f1060c67553788e4a97aeaa30a04a10270f0c`, source tree SHA-256 `e8a6c08388ecb911f6c8ffa209ec8be4b9e0e938f4ed3e3b7eabd8a6a91c08bb`; `dirty: true` only for the untracked `Documentation/Handbook-3.15.0.md` draft).

## Cryptographic Fingerprints (SHA-256)

| Artifact | Path | SHA-256 |
|---|---|---|
| Release-gate summary (build/inventory/unittest) | `Benchmarks/Runs/v3.15.0-release-gate-r5/summary.json` | `6c1ef0f757a0157800b41915e66047b7b4d888378034b7c9962505f83ded8601` |
| Scientific validation JSON | `Benchmarks/Runs/v3.15.0-release-gate-r4/scientific_validation.json` | `2ecfc01a21de9d0e955edad95d91984e223493d15a7ed2a1458e00bba952cf94` |
| Release-gate acceptance JSON | `Benchmarks/Runs/v3.15.0-release-gate-r4/acceptance/acceptance.json` | `2c40f39ba601862e58e2b6eca9b2dd7d2d234c5f644ff9de44e96454c8edf78c` |
| Comparison suite manifest | `Benchmarks/Runs/v3.15.0-release-gate-r4/comparison/suite.json` | `d1000830914a8b414ec616f012fd74f54a75abcef9495f4448ef99a019bcdaa0` |
| Comparison measurements JSON | `Benchmarks/Runs/v3.15.0-release-gate-r4/comparison/measurements.json` | `af401e3858c99fb7c53572404eb53c768a6effbe97a4cd58058d0eff606b2d93` |
| Comparison CPU acceptance JSON | `Benchmarks/Runs/v3.15.0-release-gate-r4/comparison/cpu-acceptance/acceptance.json` | `6401f471f1b9676851b07aa8a93f194cdb37aac73d6c6c750cd7377a45f3b2e4` |
| Pretrained inspection controls | `Benchmarks/Runs/v3.15.0-release-gate-r4/pretrained-inspection/controls.json` | `46de05983aa6e8e48d078ba4518fa32423b9b9f7a4d41c146f521da25f0a2764` |
| Workflow mutation controls | `Benchmarks/Runs/v3.15.0-release-gate-r4/workflow-controls/controls.json` | `45d070bdfc119e136d2e529e8f078fb6f502ecfcb984ea244e8e3885c913713f` |
| Benchmark worker (Release) | `SwiftSciBenchmarkWorker` | `4461c86da1eabac78304ace051d4c062d308626f4b055d1d821ad8b5ea3b92ea` |

## Run Provenance Notes

- **Release gate (`v3.15.0-release-gate-r4`, AC power)**: `acceptance-cpu` (`400/404`; the `4` failures are pandas NIST Wampler 4/5 comparator mismatches, `0` SwiftSci failures), `pretrained-controls` (passed), `workflow-controls` (passed), `scientific-validation` (`39/39` workloads, `3/3` rolling-origin backtests, `2/2` expected-error checks), and `comparison-suite` (`6/6` profiles audited and certified, `10,300` validated samples across `412` engine-case rows, `0` failures, CPU-acceptance policy exit `0`). Every profile recorded `power_state.source = "AC"`.
- **Gate orchestrator interruption**: the orchestrator process of `r4` was terminated by a session restart after its comparison child had started; the child finished normally (`suite.json` at `14:41:56 UTC`), but the orchestrator never wrote `r4/summary.json`. Each step's own artifact above records its outcome.
- **Build, inventory and unit tests (`v3.15.0-release-gate-r5`)**: re-run on the same commit to produce a gate summary for the steps without their own artifact: `build` (`passed`), `inventory` (`passed`), `unittest` (`passed`); this run was on battery power and contains no timing evidence.
- **Earlier attempts**: `v3.15.0-release-gate` failed because sources were edited during its build, and `-r2` lacked the Polars/DuckDB engines; neither is used.
- **Changes after the gate commit**: `G-062` (batch-level YOLO training progress) and `G-063` (bounded MLX cache during YOLO training/evaluation) landed after `e60f106`. They change only `SwiftVision` YOLO training code, which no release-gate workload exercises; they are covered by unit tests and GitHub CI on the release commit.
- **Measurement caveat**: the `standard` campaign overlapped another workload on the same machine; all four engines are uniformly slower than in `3.14.0` there.
- **YOLO parity and training results** were measured separately (Ultralytics `8.4`, onnxruntime) and are not power-controlled; see [accuracy.deep.md](accuracy.deep.md#yolov8-parity-measured-outside-the-release-gate).
- **Verification & docs**: GitHub CI passed on `e60f106` (Debug/Release builds, unit tests, benchmark conformance, DocC coverage, CodeQL); `verify_doc_coverage.py` reports `100.00%` (`2,863/2,863`), `15/15` DocC archives build with `--warnings-as-errors`, all DocC snippets type-check, and `CookbookVerification` passes `74/74` recipes.

## Deep Audit Reports

- [3.15.0 Deep Accuracy & Conformance Audit](accuracy.deep.md)
- [3.15.0 Deep Performance Audit](performance.deep.md)

[Runner guide](../../README.md) · [Performance](../../../PERFORMANCE/3.15.0.md) · [Accuracy](../../../ACCURACY/3.15.0.md)

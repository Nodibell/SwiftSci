> **Navigation**: [← Evidence Index](README.md) · [Accuracy Overview](../../../ACCURACY/3.15.0.md) · [Performance Deep Audit](performance.deep.md)

# SwiftSci 3.15.0 Deep Accuracy & Conformance Audit

## NIST StRD (`nist` campaign): maximum absolute error per dataset

| Dataset | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `nist-lew-mean` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `nist-lew-stddev` | `1.137e-13` | `1.137e-13` | `1.137e-13` | `1.137e-13` |
| `nist-lew-variance` | `7.276e-11` | `5.821e-11` | `7.276e-11` | `7.276e-11` |
| `nist-lottery-mean` | `3.411e-13` | `3.411e-13` | `3.411e-13` | `3.411e-13` |
| `nist-lottery-stddev` | `5.684e-14` | `1.137e-13` | `5.684e-14` | `5.684e-14` |
| `nist-lottery-variance` | `4.366e-11` | `5.821e-11` | `4.366e-11` | `4.366e-11` |
| `nist-mavro-mean` | `0.000e+00` | `4.441e-16` | `0.000e+00` | `0.000e+00` |
| `nist-mavro-stddev` | `3.242e-17` | `3.242e-17` | `3.247e-17` | `3.823e-16` |
| `nist-mavro-variance` | `2.782e-20` | `2.782e-20` | `2.785e-20` | `3.281e-19` |
| `nist-michelso-mean` | `0.000e+00` | `0.000e+00` | `5.684e-14` | `5.684e-14` |
| `nist-michelso-stddev` | `1.138e-15` | `1.124e-15` | `1.124e-15` | `3.277e-14` |
| `nist-michelso-variance` | `1.795e-16` | `1.787e-16` | `1.787e-16` | `5.177e-15` |
| `nist-numacc1-mean` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `nist-numacc1-stddev` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `nist-numacc1-variance` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `nist-numacc2-mean` | `0.000e+00` | `0.000e+00` | `4.441e-16` | `1.110e-14` |
| `nist-numacc2-stddev` | `1.388e-17` | `1.388e-17` | `2.776e-17` | `5.551e-17` |
| `nist-numacc2-variance` | `1.735e-18` | `1.735e-18` | `5.204e-18` | `1.214e-17` |
| `nist-numacc3-mean` | `3.492e-10` | `1.164e-10` | `1.164e-10` | `5.821e-10` |
| `nist-numacc3-stddev` | `3.492e-11` | `3.492e-11` | `3.506e-11` | `3.510e-11` |
| `nist-numacc3-variance` | `6.985e-12` | `6.985e-12` | `7.011e-12` | `7.021e-12` |
| `nist-numacc4-mean` | `5.588e-09` | `1.863e-09` | `0.000e+00` | `9.872e-08` |
| `nist-numacc4-stddev` | `5.588e-10` | `5.588e-10` | `5.566e-10` | `5.589e-10` |
| `nist-numacc4-variance` | `1.118e-10` | `1.118e-10` | `1.113e-10` | `1.118e-10` |
| `nist-pidigits-mean` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `nist-pidigits-stddev` | `1.776e-15` | `1.776e-15` | `1.776e-15` | `3.109e-15` |
| `nist-pidigits-variance` | `1.066e-14` | `1.066e-14` | `1.066e-14` | `1.776e-14` |

## CPU acceptance (16 profiles)

| Profile | Passed | Failures |
|---|---:|---|
| `vision-conformance` | 16/16 | — |
| `boundary-cpu-conformance` | 8/8 | — |
| `certification` | 54/54 | — |
| `controlled-conformance` | 20/20 | — |
| `dataframe-conformance` | 48/48 | — |
| `migration-smoke` | 72/72 | — |
| `model-conformance` | 6/6 | — |
| `neural-cpu-conformance` | 10/10 | — |
| `numerical-binary64` | 36/38 | `nist-wampler4-binary64` (pandas): Output mismatch at 0: 1.0000000028854616 != 1.0; `nist-wampler5-binary64` (pandas): Output mismatch at 0: 1.0000003429656807 != 1.0 |
| `numerical-conformance` | 36/38 | `nist-wampler4-decimal` (pandas): Output mismatch at 0: 1.0000000028854616 != 1.0; `nist-wampler5-decimal` (pandas): Output mismatch at 0: 1.0000003429656807 != 1.0 |
| `public-smoke` | 22/22 | — |
| `smoke` | 28/28 | — |
| `supervised-conformance` | 12/12 | — |
| `scientific-workflow` | 8/8 | — |
| `persisted-workflow` | 12/12 | — |
| `neural-shaped-cpu-conformance` | 12/12 | — |

## Scientific gates (all 39)

| Workload | Passed | Key metrics |
|---|:---:|---|
| `ts_hw_syn500_opt` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 0.59163722476564, "rmse": 0.7500398786727281, "wape": 0.004164012617565019, "smape": 0.004189639898780322, "smape_zero_denom_count": 0, "r2": 0.9869419704459097, "max_abs_err": 1.7565075423914038, "mase": 0.` |
| `ts_hw_syn500_fixed` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 1.3356944956634227, "rmse": 1.5472199381527176, "wape": 0.009400775509617067, "smape": 0.009375896520822156, "smape_zero_denom_count": 0, "r2": 0.9444334998083237, "max_abs_err": 2.9516100106991416, "mase": ` |
| `ts_hw_syn50k_fixed` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 1.139245482343161, "rmse": 1.4209779636022823, "wape": 0.0042267462414572535, "smape": 0.004261730254396352, "smape_zero_denom_count": 0, "r2": 0.9458612794884774, "max_abs_err": 3.1295300779300987, "mase": ` |
| `ts_arima_syn500_matched_hr` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 7.982685185827873, "rmse": 9.710845065454675, "wape": 0.05618308051695647, "smape": 0.05676891552947319, "smape_zero_denom_count": 0, "r2": -1.1888852140924446, "max_abs_err": 17.32566189370516, "mase": 2.61` |
| `ts_arima_syn500_vs_statespace` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 7.982685185827873, "rmse": 9.710845065454675, "wape": 0.05618308051695647, "smape": 0.05676891552947319, "smape_zero_denom_count": 0, "r2": -1.1888852140924446, "max_abs_err": 17.32566189370516, "mase": 2.61` |
| `ts_arima_syn50k_vs_statespace` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 11.070556492232901, "rmse": 12.631249464742767, "wape": 0.04107317849366805, "smape": 0.04167788172033212, "smape_zero_denom_count": 0, "r2": -3.2778536873774877, "max_abs_err": 20.816497041130617, "mase": 8` |
| `ts_arima_dgp_syn50k_matched_hr` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 9.504505436314298, "rmse": 10.810511422489382, "wape": 0.02503472790762678, "smape": 0.024817533244806123, "smape_zero_denom_count": 0, "r2": -3.3189825546376817, "max_abs_err": 15.950762417773944, "mase": 1` |
| `ts_arima_dgp_syn500_matched_hr` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 2.119992706729731, "rmse": 2.504659308713953, "wape": 0.024171216501169223, "smape": 0.024355039186793676, "smape_zero_denom_count": 0, "r2": -2.2466572629379327, "max_abs_err": 4.209458154402952, "mase": 2.` |
| `ts_sarima_expect_fail_syn500` | ✅ | `{"swift_error_occurred": true, "swift_error_type": "SwiftMLError", "swift_is_fitted": false, "python_converged": true}` |
| `ts_sarima_expect_fail_syn50k` | ✅ | `{"swift_error_occurred": true, "swift_error_type": "SwiftMLError", "swift_is_fitted": false, "python_converged": true}` |
| `ts_sarima_airpassengers_110_010` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 69.36506923048637, "rmse": 75.15053223494684, "wape": 0.15337770974126338, "smape": 0.16510742986201787, "smape_zero_denom_count": 0, "r2": -0.012716329397296056, "max_abs_err": 128.7509480949201, "mase": 2.` |
| `ts_sarima_airpassengers_011_011` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 67.61814809762143, "rmse": 73.49715228863529, "wape": 0.14951497644581851, "smape": 0.16020050091593738, "smape_zero_denom_count": 0, "r2": 0.03135483303684339, "max_abs_err": 128.15251163693182, "mase": 2.3` |
| `ts_sarima_airpassengers_144_g037` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 28.300057725757213, "rmse": 28.30509104780734, "wape": 0.059433092878734085, "smape": 0.05892645677050079, "smape_zero_denom_count": 0, "r2": 0.8553692216361974, "max_abs_err": 29.15855446867431, "mase": 0.8` |
| `ts_auto_arima_valid` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 1.5970337651017317, "rmse": 1.7581859911446613, "wape": 0.01820867061165443, "smape": 0.018280583958148775, "smape_zero_denom_count": 0, "r2": -0.5998112800934439, "max_abs_err": 2.64922494589068, "mase": 1.` |
| `ts_auto_arima_zero_variance` | ✅ | `{"best_order": [0, 0, 0, 0, 0, 0, 1], "predictions_finite": true, "max_abs_err_from_42": 0.0}` |
| `ts_auto_arima_poly_sign_check` | ✅ | `{"bool_flags": [true, true], "expected_flags": [true, true]}` |
| `ts_auto_arima_poly_unstable_check` | ✅ | `{"bool_flags": [false, false], "expected_flags": [false, false]}` |
| `anomaly_syn144_s04` | ✅ | `{"anomaly": {"predicted_indices": [30, 75, 120], "truth_indices": [30, 75, 120], "tp": 3, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "threshold": 3}}` |
| `anomaly_syn500_holdout` | ✅ | `{"anomaly": {"predicted_indices": [45, 130, 131, 250, 360, 440], "truth_indices": [45, 130, 250, 360, 440], "tp": 5, "fp": 1, "fn": 0, "precision": 0.8333333333333334, "recall": 1.0, "f1": 0.9090909090909091, "threshold": 5}}` |
| `anomaly_syn500_trended_diagnostic` | ✅ | `{"anomaly": {"predicted_indices": [0, 1, 2, 3, 4, 5, 45, 126, 130, 133, 245, 249, 250, 360, 436, 439, 440, 441, 445, 494, 495, 496, 497, 498, 499], "truth_indices": [45, 130, 250, 360, 440], "tp": 5, "fp": 20, "fn": 0, "precision": 0.2, "recall": 1.0, "f1": 0.` |
| `ml_ols_regression` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 0.19579742458205054, "rmse": 0.24521915031350877, "wape": 0.039978114213222865, "smape": 0.12768878561706307, "smape_zero_denom_count": 0, "r2": 0.998017818078773, "max_abs_err": 0.7746118376136994}, "python` |
| `ml_logistic_regression` | ✅ | `{"swift": {"valid": true, "all_finite": true, "accuracy": 0.96, "macro_f1": 0.96, "confusion": {"0": {"0": 192, "1": 5}, "1": {"0": 11, "1": 192}}}, "python": {"valid": true, "all_finite": true, "accuracy": 0.9575, "macro_f1": 0.9574997343733398, "confusion": ` |
| `ml_linear_svc` | ✅ | `{"swift": {"valid": true, "all_finite": true, "accuracy": 0.9575, "macro_f1": 0.9574997343733398, "confusion": {"0": {"0": 192, "1": 5}, "1": {"0": 12, "1": 191}}}, "python": {"valid": true, "all_finite": true, "accuracy": 0.9575, "macro_f1": 0.957499734373339` |
| `ml_decision_tree_regressor` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 1.275827777092458, "rmse": 1.7270039120943073, "wape": 0.5815925305002206, "smape": 0.9041579792336407, "smape_zero_denom_count": 0, "r2": 0.6003667585920924, "max_abs_err": 6.982878667302139}, "python": {"v` |
| `ml_decision_tree_classifier` | ✅ | `{"swift": {"valid": true, "all_finite": true, "accuracy": 0.745, "macro_f1": 0.744993624840621, "confusion": {"0": {"0": 148, "1": 49}, "1": {"0": 53, "1": 150}}}, "python": {"valid": true, "all_finite": true, "accuracy": 0.745, "macro_f1": 0.744993624840621, ` |
| `ml_random_forest_regressor` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 1.2740992037569772, "rmse": 1.7182668455150594, "wape": 0.5808045516222027, "smape": 0.8723382124016414, "smape_zero_denom_count": 0, "r2": 0.604400090536692, "max_abs_err": 7.181591638891593}, "python": {"v` |
| `ml_random_forest_classifier` | ✅ | `{"swift": {"valid": true, "all_finite": true, "accuracy": 0.86, "macro_f1": 0.859873886497848, "confusion": {"0": {"0": 178, "1": 19}, "1": {"0": 37, "1": 166}}}, "python": {"valid": true, "all_finite": true, "accuracy": 0.85, "macro_f1": 0.84998499849985, "co` |
| `ml_gbdt_regressor` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 0.9908328789812902, "rmse": 1.4224678794748982, "wape": 0.45167616800350197, "smape": 0.7226065038450602, "smape_zero_denom_count": 0, "r2": 0.7288810338468055, "max_abs_err": 5.907183183857275}, "python": {` |
| `ml_hist_gbdt_regressor` | ✅ | `{"swift": {"valid": true, "all_finite": true, "mae": 0.8441359598440339, "rmse": 1.263386972784044, "wape": 0.38480363712628757, "smape": 0.6292452279196215, "smape_zero_denom_count": 0, "r2": 0.7861310428753384, "max_abs_err": 6.016011073000643}, "python": {"` |
| `ml_hist_gbdt_classifier` | ✅ | `{"swift": {"valid": true, "all_finite": true, "accuracy": 0.8625, "macro_f1": 0.8624303553674048, "confusion": {"0": {"0": 177, "1": 20}, "1": {"0": 35, "1": 168}}}, "python": {"valid": true, "all_finite": true, "accuracy": 0.87, "macro_f1": 0.869970743417269,` |
| `cluster_pca` | ✅ | `{"swift": {"total_evr": 0.9718823289045408, "all_finite": true, "shape": [1500, 4]}, "python": {"total_evr": 0.9718823289045404}, "total_evr_abs_diff": 4.440892098500626e-16}` |
| `cluster_kmeans` | ✅ | `{"swift": {"wcss": 6528.643054543668, "all_finite": true, "n": 1500}, "python": {"wcss": 6528.6430545436715}, "wcss_rel_gap": 5.57233528728428e-16}` |
| `explain_treeshap_dt_k4` | ✅ | `{"swift": {"exact_flag": true, "all_finite": true, "max_additivity_diff": 8.881784197001252e-16}, "coalition_oracle": {"applicable": true, "passed": true, "instances_verified": 25, "trees_verified": 1, "max_coalition_phi_diff": 8.881784197001252e-16, "max_addi` |
| `explain_treeshap_rf_k8` | ✅ | `{"swift": {"exact_flag": true, "all_finite": true, "max_additivity_diff": 5.551115123125783e-16}, "coalition_oracle": {"applicable": true, "passed": true, "instances_verified": 25, "trees_verified": 10, "max_coalition_phi_diff": 4.440892098500626e-16, "max_add` |
| `explain_treeshap_dt_k16_mc` | ✅ | `{"swift": {"exact_flag": true, "all_finite": true, "max_additivity_diff": 3.552713678800501e-15}, "python": {"all_finite": true}}` |
| `stats_ddof1_small5` | ✅ | `{"swift": {"skewness_ddof1": 0, "kurtosis_ddof1": -1.9120000000000004}, "python": {"scipy_skew_bias_true": 0.0, "scipy_kurtosis_bias_true": -1.3}, "ddof1_relation": {"n": 5, "expected_skew_from_scipy": 0.0, "expected_kurt_from_scipy": -1.912, "skew_diff": 0.0,` |
| `stats_ddof1_100k` | ✅ | `{"swift": {"skewness_ddof1": 0.0019426551260681535, "kurtosis_ddof1": -0.0015191982453615083}, "python": {"scipy_skew_bias_true": 0.0019426842662592725, "scipy_kurtosis_bias_true": -0.0014592277297493794}, "ddof1_relation": {"n": 100000, "expected_skew_from_sc` |
| `llm_kvcache_ablation_p24_d16` | ✅ | `{"swiftllm": {"max_abs_logit_diff": 2.980232238769531e-07, "decode_steps": 16, "prompt_len": 24}}` |
| `llm_kvcache_ablation_p64_d24` | ✅ | `{"swiftllm": {"decode_steps": 24, "prompt_len": 64, "max_abs_logit_diff": 2.980232238769531e-07}}` |

Rolling-origin backtests passed: `True`; expected-error checks verified: `2`.

## YOLOv8 parity (measured outside the release gate)

| Check | Result |
|---|---|
| Network stages vs onnxruntime (`yolov8n`, real weights) | all within `~1e-5` |
| All sizes `n`–`x`, random weights, vs onnxruntime | boxes `≤ 1.2e-4` px, scores `~1e-7`; classifier probabilities `≤ 4e-10` |
| Parameter counts, 5 detection + 5 classification sizes | equal to Ultralytics 8.4 |
| Detection loss vs `v8DetectionLoss` (random predictions, 3 classes) | box / cls / dfl within `1e-4` |
| `yolov8n` fine-tune, 2,000 coco_car images, 10 epochs, Ultralytics `val` | SwiftSci mAP@50 `0.679` / mAP@50:95 `0.452`; Ultralytics `0.686` / `0.450` |
| `yolov8n-cls` fine-tune, 3,000 crops, 5 epochs | top-1 `0.937` (Ultralytics `0.938`) |
| ONNX export of Ultralytics `yolov8n` / `yolov8n-cls` | identical outputs under onnxruntime (max abs diff `0.0`) |

## Fingerprints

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

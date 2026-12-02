> **Navigation**: [← Evidence Index](README.md) · [Performance Overview](../../../PERFORMANCE/3.15.0.md) · [Accuracy Deep Audit](accuracy.deep.md)

# SwiftSci 3.15.0 Deep Performance Audit

All six campaigns ran under `production-default` on AC power (`5` rotating fresh worker processes per engine-case, `5` samples per process). Values are the median of process medians; `CV%` is the standard deviation of process medians over their mean.

> The `standard` campaign overlapped another workload on the same machine; all engines are uniformly slower than in `3.14.0`. Treat its timings as upper bounds.

## `standard`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `medium-csv-read` | `2.415 ms` (6.2%) | `10.745 ms` (43.0%) | `1.729 ms` (89.6%) | `26.146 ms` (48.3%) |
| `medium-filter` | `0.413 ms` (43.7%) | `0.785 ms` (24.8%) | `2.133 ms` (26.1%) | `1.808 ms` (16.3%) |
| `medium-flat-matrix` | `0.321 ms` (43.0%) | `0.724 ms` (66.0%) | `1.811 ms` (28.7%) | `2.927 ms` (43.7%) |
| `medium-group-sum` | `0.399 ms` (41.9%) | `1.690 ms` (44.4%) | `4.241 ms` (66.4%) | `0.961 ms` (46.2%) |
| `medium-mean` | `0.008 ms` (0.7%) | `0.015 ms` (3.7%) | `0.028 ms` (3.9%) | `0.203 ms` (18.3%) |
| `medium-minmax-scale` | `0.798 ms` (1.7%) | `0.844 ms` (8.0%) | `1.861 ms` (5.2%) | `2.588 ms` (1.3%) |
| `medium-sort` | `4.199 ms` (27.4%) | `6.980 ms` (29.9%) | `5.373 ms` (60.2%) | `15.821 ms` (30.8%) |
| `medium-standard-scale` | `2.029 ms` (36.9%) | `0.831 ms` (20.8%) | `1.539 ms` (21.3%) | `2.540 ms` (32.9%) |
| `medium-stddev` | `0.053 ms` (0.2%) | `0.056 ms` (0.1%) | `0.064 ms` (1.6%) | `0.526 ms` (1.1%) |
| `medium-target` | `0.058 ms` (51.3%) | `0.078 ms` (51.9%) | `0.094 ms` (31.5%) | `2.549 ms` (28.9%) |
| `medium-variance` | `0.053 ms` (0.1%) | `0.056 ms` (0.8%) | `0.063 ms` (5.2%) | `0.534 ms` (3.6%) |
| `nist-mean` | `0.000 ms` (11.0%) | `0.003 ms` (2.3%) | `0.014 ms` (4.6%) | `0.130 ms` (7.4%) |
| `nist-stddev` | `0.001 ms` (6.2%) | `0.008 ms` (4.0%) | `0.014 ms` (3.0%) | `0.119 ms` (9.0%) |
| `nist-variance` | `0.001 ms` (2.2%) | `0.008 ms` (1.4%) | `0.014 ms` (15.1%) | `0.144 ms` (13.6%) |

## `extended`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `large-csv-read` | `24.795 ms` (3.4%) | `95.291 ms` (1.7%) | `5.871 ms` (8.9%) | `53.668 ms` (0.6%) |
| `large-filter` | `2.203 ms` (3.7%) | `4.806 ms` (1.5%) | `1.036 ms` (5.0%) | `6.166 ms` (0.6%) |
| `large-flat-matrix` | `1.116 ms` (1.5%) | `2.678 ms` (4.5%) | `2.267 ms` (4.0%) | `6.219 ms` (1.8%) |
| `large-group-sum` | `3.732 ms` (1.6%) | `3.533 ms` (2.3%) | `2.663 ms` (2.8%) | `0.569 ms` (10.9%) |
| `large-mean` | `0.079 ms` (1.3%) | `0.119 ms` (0.8%) | `0.108 ms` (4.7%) | `0.319 ms` (8.0%) |
| `large-minmax-scale` | `9.267 ms` (8.3%) | `3.805 ms` (2.1%) | `4.486 ms` (8.6%) | `10.881 ms` (3.3%) |
| `large-sort` | `23.253 ms` (1.5%) | `32.547 ms` (1.9%) | `11.196 ms` (1.6%) | `20.579 ms` (2.3%) |
| `large-standard-scale` | `20.273 ms` (2.1%) | `4.789 ms` (2.6%) | `4.109 ms` (8.4%) | `10.702 ms` (2.6%) |
| `large-stddev` | `0.530 ms` (0.5%) | `0.497 ms` (2.2%) | `0.469 ms` (1.3%) | `0.728 ms` (8.5%) |
| `large-target` | `0.570 ms` (7.6%) | `0.233 ms` (2.2%) | `0.597 ms` (3.0%) | `4.015 ms` (4.2%) |
| `large-variance` | `0.534 ms` (0.6%) | `0.484 ms` (2.4%) | `0.474 ms` (2.2%) | `0.804 ms` (7.2%) |
| `nist-mean` | `0.000 ms` (11.1%) | `0.003 ms` (4.3%) | `0.013 ms` (15.0%) | `0.129 ms` (8.5%) |
| `nist-stddev` | `0.001 ms` (6.2%) | `0.008 ms` (3.2%) | `0.014 ms` (3.5%) | `0.119 ms` (13.2%) |
| `nist-variance` | `0.001 ms` (8.9%) | `0.007 ms` (0.8%) | `0.013 ms` (8.2%) | `0.137 ms` (7.7%) |

## `public-data`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `medium-hot-key-h2o-q1` | `1.832 ms` (2.5%) | `1.188 ms` (2.2%) | `1.306 ms` (5.9%) | `1.531 ms` (4.5%) |
| `medium-hot-key-h2o-q2` | `5.813 ms` (0.9%) | `2.886 ms` (1.9%) | `2.114 ms` (5.6%) | `2.598 ms` (1.8%) |
| `medium-hot-key-h2o-q3` | `2.356 ms` (0.6%) | `1.948 ms` (3.2%) | `1.850 ms` (4.3%) | `2.047 ms` (2.1%) |
| `medium-hot-key-h2o-q4` | `1.201 ms` (1.6%) | `2.215 ms` (1.2%) | `1.249 ms` (2.9%) | `1.037 ms` (2.6%) |
| `medium-hot-key-h2o-q5` | `1.391 ms` (6.2%) | `1.831 ms` (2.9%) | `1.462 ms` (6.1%) | `1.079 ms` (4.1%) |
| `medium-uniform-h2o-q1` | `1.991 ms` (3.5%) | `1.206 ms` (3.8%) | `1.123 ms` (6.6%) | `1.543 ms` (1.1%) |
| `medium-uniform-h2o-q2` | `7.125 ms` (0.6%) | `3.206 ms` (2.1%) | `2.070 ms` (6.0%) | `2.635 ms` (2.3%) |
| `medium-uniform-h2o-q3` | `2.524 ms` (1.5%) | `1.941 ms` (4.4%) | `1.416 ms` (3.9%) | `1.557 ms` (3.9%) |
| `medium-uniform-h2o-q4` | `0.635 ms` (2.4%) | `1.072 ms` (1.5%) | `1.039 ms` (5.6%) | `0.535 ms` (2.3%) |
| `medium-uniform-h2o-q5` | `0.834 ms` (2.3%) | `1.155 ms` (14.3%) | `1.152 ms` (3.4%) | `0.530 ms` (5.1%) |
| `wine-red-pipeline` | `0.379 ms` (5.2%) | `1.857 ms` (5.8%) | `1.388 ms` (3.5%) | `19.033 ms` (0.4%) |

## `nist`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `nist-lew-mean` | `0.000 ms` (11.2%) | `0.003 ms` (4.2%) | `0.014 ms` (14.6%) | `0.128 ms` (7.2%) |
| `nist-lew-stddev` | `0.000 ms` (5.9%) | `0.007 ms` (5.6%) | `0.013 ms` (3.3%) | `0.141 ms` (11.3%) |
| `nist-lew-variance` | `0.000 ms` (7.9%) | `0.007 ms` (6.0%) | `0.013 ms` (3.9%) | `0.121 ms` (36.9%) |
| `nist-lottery-mean` | `0.000 ms` (10.5%) | `0.003 ms` (2.3%) | `0.013 ms` (14.6%) | `0.115 ms` (11.5%) |
| `nist-lottery-stddev` | `0.000 ms` (4.4%) | `0.007 ms` (4.1%) | `0.013 ms` (29.3%) | `0.115 ms` (13.3%) |
| `nist-lottery-variance` | `0.000 ms` (5.6%) | `0.007 ms` (6.7%) | `0.014 ms` (23.1%) | `0.129 ms` (16.8%) |
| `nist-mavro-mean` | `0.000 ms` (12.6%) | `0.003 ms` (1.7%) | `0.013 ms` (1.0%) | `0.136 ms` (16.3%) |
| `nist-mavro-stddev` | `0.000 ms` (6.8%) | `0.007 ms` (3.6%) | `0.013 ms` (4.5%) | `0.116 ms` (9.0%) |
| `nist-mavro-variance` | `0.000 ms` (23.6%) | `0.007 ms` (4.5%) | `0.013 ms` (5.3%) | `0.106 ms` (23.6%) |
| `nist-michelso-mean` | `0.000 ms` (0.2%) | `0.003 ms` (5.3%) | `0.014 ms` (11.9%) | `0.126 ms` (10.5%) |
| `nist-michelso-stddev` | `0.000 ms` (7.3%) | `0.007 ms` (3.6%) | `0.012 ms` (4.6%) | `0.116 ms` (14.7%) |
| `nist-michelso-variance` | `0.000 ms` (0.0%) | `0.007 ms` (5.2%) | `0.013 ms` (9.0%) | `0.115 ms` (9.9%) |
| `nist-numacc1-mean` | `0.000 ms` (12.6%) | `0.003 ms` (3.9%) | `0.013 ms` (3.6%) | `0.119 ms` (5.6%) |
| `nist-numacc1-stddev` | `0.000 ms` (0.2%) | `0.007 ms` (5.4%) | `0.014 ms` (14.3%) | `0.119 ms` (14.5%) |
| `nist-numacc1-variance` | `0.000 ms` (9.4%) | `0.006 ms` (4.9%) | `0.013 ms` (5.1%) | `0.127 ms` (5.7%) |
| `nist-numacc2-mean` | `0.000 ms` (15.5%) | `0.004 ms` (5.0%) | `0.013 ms` (4.5%) | `0.116 ms` (4.1%) |
| `nist-numacc2-stddev` | `0.001 ms` (4.3%) | `0.007 ms` (4.3%) | `0.014 ms` (11.4%) | `0.131 ms` (12.4%) |
| `nist-numacc2-variance` | `0.001 ms` (4.3%) | `0.007 ms` (5.2%) | `0.014 ms` (4.6%) | `0.117 ms` (8.6%) |
| `nist-numacc3-mean` | `0.000 ms` (11.1%) | `0.004 ms` (9.4%) | `0.013 ms` (3.4%) | `0.125 ms` (18.9%) |
| `nist-numacc3-stddev` | `0.001 ms` (4.1%) | `0.008 ms` (3.5%) | `0.014 ms` (7.2%) | `0.110 ms` (7.5%) |
| `nist-numacc3-variance` | `0.001 ms` (4.2%) | `0.007 ms` (4.6%) | `0.014 ms` (4.5%) | `0.124 ms` (4.8%) |
| `nist-numacc4-mean` | `0.000 ms` (9.6%) | `0.003 ms` (6.0%) | `0.013 ms` (5.0%) | `0.129 ms` (11.0%) |
| `nist-numacc4-stddev` | `0.001 ms` (6.5%) | `0.008 ms` (4.7%) | `0.014 ms` (16.3%) | `0.119 ms` (6.5%) |
| `nist-numacc4-variance` | `0.001 ms` (5.9%) | `0.007 ms` (4.7%) | `0.014 ms` (7.3%) | `0.139 ms` (18.8%) |
| `nist-pidigits-mean` | `0.000 ms` (21.2%) | `0.004 ms` (3.9%) | `0.014 ms` (6.0%) | `0.117 ms` (9.3%) |
| `nist-pidigits-stddev` | `0.003 ms` (1.3%) | `0.011 ms` (3.5%) | `0.016 ms` (2.4%) | `0.157 ms` (5.3%) |
| `nist-pidigits-variance` | `0.003 ms` (1.4%) | `0.010 ms` (2.9%) | `0.016 ms` (6.5%) | `0.155 ms` (10.9%) |

## `migration`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `large-mean` | `0.081 ms` (1.0%) | `0.121 ms` (5.6%) | — | — |
| `large-stddev` | `0.529 ms` (0.7%) | `0.484 ms` (0.6%) | — | — |
| `large-variance` | `0.533 ms` (1.7%) | `0.489 ms` (2.3%) | — | — |
| `medium-anova` | `0.445 ms` (1.2%) | `0.840 ms` (2.2%) | — | — |
| `medium-csv-stream-filter` | `2.941 ms` (2.3%) | `15.193 ms` (2.8%) | — | — |
| `medium-csv-stream-group` | `3.236 ms` (2.6%) | `27.998 ms` (3.2%) | — | — |
| `medium-csv-stream-read` | `2.505 ms` (4.4%) | `13.385 ms` (2.3%) | — | — |
| `medium-group-sum-mean` | `0.499 ms` (2.5%) | `1.684 ms` (8.0%) | — | — |
| `medium-inner-join` | `2.100 ms` (1.6%) | `0.902 ms` (2.2%) | — | — |
| `medium-onehot` | `37.348 ms` (22.2%) | `15.542 ms` (6.2%) | — | — |
| `medium-paired` | `0.289 ms` (2.7%) | `0.556 ms` (2.0%) | — | — |
| `medium-pearson` | `0.165 ms` (1.2%) | `0.275 ms` (4.2%) | — | — |
| `medium-regression-metrics` | `1.890 ms` (31.4%) | `1.276 ms` (15.8%) | — | — |
| `medium-roc-auc` | `6.763 ms` (2.8%) | `8.363 ms` (9.0%) | — | — |
| `medium-row-sum` | `3.913 ms` (3.3%) | `19.377 ms` (0.3%) | — | — |
| `medium-spearman` | `3.073 ms` (0.8%) | `3.598 ms` (3.0%) | — | — |
| `medium-student` | `0.293 ms` (2.6%) | `0.680 ms` (2.5%) | — | — |
| `medium-tfidf` | `436.349 ms` (16.2%) | `483.536 ms` (6.6%) | — | — |
| `medium-welch` | `0.776 ms` (22.3%) | `3.253 ms` (15.3%) | — | — |
| `mixed-medium-csv-read` | `8.439 ms` (3.1%) | `14.474 ms` (1.5%) | — | — |
| `mixed-medium-csv-stream-filter` | `9.163 ms` (5.5%) | `19.667 ms` (2.4%) | — | — |
| `mixed-medium-csv-stream-group` | `10.445 ms` (2.7%) | `32.654 ms` (1.9%) | — | — |
| `mixed-medium-csv-stream-read` | `8.461 ms` (3.7%) | `17.666 ms` (1.4%) | — | — |
| `mixed-medium-filter` | `0.317 ms` (2.2%) | `0.949 ms` (3.1%) | — | — |
| `mixed-medium-flat-matrix` | `0.112 ms` (8.5%) | `0.683 ms` (5.6%) | — | — |
| `mixed-medium-group-sum-mean` | `2.282 ms` (11.2%) | `2.347 ms` (6.4%) | — | — |
| `mixed-medium-inner-join` | `2.263 ms` (3.8%) | `0.916 ms` (6.6%) | — | — |
| `mixed-medium-minmax-scale` | `2.391 ms` (12.4%) | `2.739 ms` (30.0%) | — | — |
| `mixed-medium-parquet-write` | `7.854 ms` (1.2%) | `7.983 ms` (66.1%) | — | — |
| `mixed-medium-row-sum` | `3.937 ms` (1.8%) | `48.124 ms` (2.4%) | — | — |
| `mixed-medium-sort` | `2.455 ms` (1.6%) | `3.308 ms` (1.7%) | — | — |
| `mixed-medium-standard-scale` | `5.105 ms` (36.4%) | `3.153 ms` (34.0%) | — | — |
| `parquet-medium-read` | `77.143 ms` (16.0%) | `6.526 ms` (3.9%) | — | — |
| `tiny-pool-dice` | `0.003 ms` (5.1%) | `0.009 ms` (43.3%) | — | — |
| `tiny-rag-summary` | `0.002 ms` (41.0%) | `0.042 ms` (4.7%) | — | — |
| `tiny-sqlite-ingest` | `0.170 ms` (22.1%) | `0.777 ms` (29.5%) | — | — |

## `tabular-migration`

| Case | swiftsci | pandas | polars | duckdb |
|---|---:|---:|---:|---:|
| `large-mean` | `0.078 ms` (0.9%) | `0.120 ms` (0.7%) | `0.104 ms` (5.4%) | `0.287 ms` (6.2%) |
| `large-stddev` | `0.524 ms` (0.1%) | `0.482 ms` (0.2%) | `0.454 ms` (1.4%) | `0.709 ms` (3.0%) |
| `large-variance` | `0.523 ms` (0.2%) | `0.479 ms` (0.1%) | `0.459 ms` (0.7%) | `0.747 ms` (7.9%) |
| `medium-group-sum-mean` | `0.524 ms` (5.7%) | `1.658 ms` (1.3%) | `0.688 ms` (5.0%) | `0.407 ms` (11.4%) |
| `medium-inner-join` | `2.090 ms` (1.5%) | `0.882 ms` (2.3%) | `1.900 ms` (7.1%) | `2.203 ms` (2.6%) |
| `medium-pearson` | `0.161 ms` (4.2%) | `0.267 ms` (1.8%) | `0.153 ms` (6.3%) | `0.513 ms` (2.9%) |
| `medium-row-sum` | `3.948 ms` (2.3%) | `19.186 ms` (0.5%) | `24.165 ms` (0.8%) | `17.473 ms` (0.5%) |
| `medium-spearman` | `2.998 ms` (0.7%) | `3.424 ms` (2.7%) | `2.962 ms` (3.4%) | `10.432 ms` (1.2%) |
| `mixed-medium-csv-read` | `8.025 ms` (3.6%) | `14.023 ms` (1.4%) | `1.550 ms` (18.0%) | `36.329 ms` (0.9%) |
| `mixed-medium-filter` | `0.285 ms` (6.7%) | `0.831 ms` (10.8%) | `0.796 ms` (6.6%) | `1.484 ms` (1.6%) |
| `mixed-medium-flat-matrix` | `0.124 ms` (7.5%) | `0.648 ms` (15.7%) | `1.377 ms` (4.9%) | `1.495 ms` (7.1%) |
| `mixed-medium-group-sum-mean` | `1.987 ms` (11.2%) | `2.110 ms` (2.3%) | `0.855 ms` (5.4%) | `1.261 ms` (1.9%) |
| `mixed-medium-inner-join` | `2.056 ms` (2.5%) | `0.893 ms` (2.4%) | `1.741 ms` (3.9%) | `3.016 ms` (1.2%) |
| `mixed-medium-minmax-scale` | `0.791 ms` (1.1%) | `0.833 ms` (17.1%) | `1.547 ms` (4.7%) | `2.679 ms` (8.1%) |
| `mixed-medium-parquet-write` | `7.964 ms` (2.8%) | `7.858 ms` (2.0%) | `1.593 ms` (3.3%) | `4.031 ms` (2.3%) |
| `mixed-medium-row-sum` | `3.890 ms` (2.2%) | `47.051 ms` (3.4%) | `27.199 ms` (4.2%) | `24.484 ms` (1.2%) |
| `mixed-medium-sort` | `2.364 ms` (1.2%) | `3.139 ms` (3.0%) | `1.674 ms` (7.5%) | `7.115 ms` (2.4%) |
| `mixed-medium-standard-scale` | `1.976 ms` (0.2%) | `0.743 ms` (12.5%) | `1.423 ms` (5.2%) | `2.243 ms` (3.1%) |
| `parquet-medium-read` | `23.303 ms` (1.3%) | `1.893 ms` (6.8%) | `1.727 ms` (1.6%) | `2.752 ms` (1.5%) |

## Scientific workloads (all 39)

| Workload | Group | SwiftSci fit / infer | Python fit / infer | Gate | Fit speedup | Infer speedup |
|---|---|---:|---:|---|---|---|
| `ts_hw_syn500_opt` | SwiftForecast | 0.307 / 0.001 ms | 52.148 / 1.503 ms | pass | — | — |
| `ts_hw_syn500_fixed` | SwiftForecast | 0.011 / 0.001 ms | 1.903 / 1.540 ms | pass | SwiftSci 169.79× | — |
| `ts_hw_syn50k_fixed` | SwiftForecast | 1.201 / 0.053 ms | 149.486 / 139.886 ms | pass | SwiftSci 124.52× | SwiftSci 2633.15× |
| `ts_arima_syn500_matched_hr` | SwiftForecast | 0.036 / 0.001 ms | 3.558 / 0.318 ms | pass | SwiftSci 97.59× | SwiftSci 217.81× |
| `ts_arima_syn500_vs_statespace` | SwiftForecast | 0.038 / 0.002 ms | 9.486 / 0.324 ms | pass | — | — |
| `ts_arima_syn50k_vs_statespace` | SwiftForecast | 2.791 / 0.096 ms | 549.335 / 0.428 ms | pass | — | — |
| `ts_arima_dgp_syn50k_matched_hr` | SwiftForecast | 2.562 / 0.080 ms | 221.564 / 0.385 ms | pass | SwiftSci 86.47× | SwiftSci 4.82× |
| `ts_arima_dgp_syn500_matched_hr` | SwiftForecast | 0.038 / 0.001 ms | 4.028 / 0.362 ms | pass | SwiftSci 105.30× | SwiftSci 248.29× |
| `ts_sarima_expect_fail_syn500` | SwiftForecast | — / — ms | 102.467 / 0.400 ms | pass | — | — |
| `ts_sarima_expect_fail_syn50k` | SwiftForecast | — / — ms | 10276.804 / 0.582 ms | pass | — | — |
| `ts_sarima_airpassengers_110_010` | SwiftForecast | 0.009 / 0.002 ms | 5.974 / 0.341 ms | pass | — | — |
| `ts_sarima_airpassengers_011_011` | SwiftForecast | 0.028 / 0.002 ms | 26.918 / 0.417 ms | pass | — | — |
| `ts_sarima_airpassengers_144_g037` | SwiftForecast | 0.010 / 0.001 ms | — / — ms | pass | — | — |
| `ts_auto_arima_valid` | SwiftForecast | 0.245 / 0.002 ms | — / — ms | pass | — | — |
| `ts_auto_arima_zero_variance` | SwiftForecast | 0.008 / 0.002 ms | — / — ms | pass | — | — |
| `ts_auto_arima_poly_sign_check` | SwiftForecast | 0.007 / 0.007 ms | — / — ms | pass | — | — |
| `ts_auto_arima_poly_unstable_check` | SwiftForecast | 0.007 / 0.007 ms | — / — ms | pass | — | — |
| `anomaly_syn144_s04` | SwiftForecast | 0.012 / 0.012 ms | — / — ms | pass | — | — |
| `anomaly_syn500_holdout` | SwiftForecast | 0.057 / 0.057 ms | — / — ms | pass | — | — |
| `anomaly_syn500_trended_diagnostic` | SwiftForecast | 0.039 / 0.039 ms | — / — ms | pass | — | — |
| `ml_ols_regression` | SwiftML | 0.479 / 0.002 ms | 0.314 / 0.039 ms | pass | Python 1.52× | SwiftSci 24.53× |
| `ml_logistic_regression` | SwiftML | 4.461 / 0.012 ms | 0.886 / 0.156 ms | pass | — | — |
| `ml_linear_svc` | SwiftML | 12.589 / 0.005 ms | 0.669 / 0.105 ms | pass | Python 18.80× | SwiftSci 22.60× |
| `ml_decision_tree_regressor` | SwiftML | 1.777 / 0.004 ms | 2.992 / 0.042 ms | pass | SwiftSci 1.68× | SwiftSci 9.79× |
| `ml_decision_tree_classifier` | SwiftML | 3.888 / 0.014 ms | 3.397 / 0.100 ms | pass | Python 1.14× | SwiftSci 7.13× |
| `ml_random_forest_regressor` | SwiftML | 11.606 / 0.251 ms | 117.321 / 1.727 ms | pass | SwiftSci 10.11× | SwiftSci 6.88× |
| `ml_random_forest_classifier` | SwiftML | 17.366 / 1.428 ms | 53.148 / 3.591 ms | pass | SwiftSci 3.06× | SwiftSci 2.51× |
| `ml_gbdt_regressor` | SwiftML | 21.562 / 0.058 ms | 106.051 / 0.212 ms | pass | SwiftSci 4.92× | SwiftSci 3.63× |
| `ml_hist_gbdt_regressor` | SwiftML | 13.177 / 0.205 ms | 19.160 / 0.428 ms | pass | SwiftSci 1.45× | SwiftSci 2.08× |
| `ml_hist_gbdt_classifier` | SwiftML | 15.258 / 0.493 ms | 24.981 / 1.313 ms | pass | SwiftSci 1.64× | SwiftSci 2.66× |
| `cluster_pca` | SwiftCluster | 0.141 / 0.075 ms | 0.254 / 0.051 ms | pass | SwiftSci 1.80× | Python 1.46× |
| `cluster_kmeans` | SwiftCluster | 0.196 / 0.038 ms | 0.520 / 0.069 ms | pass | SwiftSci 2.65× | SwiftSci 1.82× |
| `explain_treeshap_dt_k4` | SwiftExplain | 0.021 / 0.021 ms | 0.060 / 0.060 ms | pass | — | — |
| `explain_treeshap_rf_k8` | SwiftExplain | 0.200 / 0.200 ms | 0.167 / 0.167 ms | pass | — | — |
| `explain_treeshap_dt_k16_mc` | SwiftExplain | 0.202 / 0.202 ms | 0.120 / 0.120 ms | pass | — | — |
| `stats_ddof1_small5` | SwiftStats | 0.000 / 0.000 ms | 0.493 / 0.493 ms | pass | — | — |
| `stats_ddof1_100k` | SwiftStats | 1.172 / 1.172 ms | 4.328 / 4.328 ms | pass | SwiftSci 3.69× | SwiftSci 3.69× |
| `llm_kvcache_ablation_p24_d16` | SwiftLLM | 6.587 / 5.930 ms | — / — ms | pass | — | — |
| `llm_kvcache_ablation_p64_d24` | SwiftLLM | 10.087 / 8.704 ms | — / — ms | pass | — | — |

Scientific: 39/39 workloads, rolling-origin True, expected-error 2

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

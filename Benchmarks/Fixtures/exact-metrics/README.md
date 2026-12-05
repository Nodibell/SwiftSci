# Multiclass one-vs-rest metric contracts

The [metric profile](../../Specs/profiles/metric-conformance.json) checks SwiftSci's 3.16 multiclass ranking metrics, `multiclassROCAUC`, `multiclassAveragePrecision` and `multiclassROCCurve`, against exact rational answers. [build_exact_metric_fixtures.py](../../Tools/build_exact_metric_fixtures.py) generates both cases from [source-spec.json](source-spec.json). Inputs contain no answers.

| Case | Labels | Classes | Purpose |
| --- | --- | --- | --- |
| `ovr-metrics-noncontiguous-absent` | 3, 7, 11 | `[3, 7, 11, 20]` | Explicit non-contiguous class list; class 20 has a probability column but no positives |
| `ovr-metrics-contiguous-default` | 0, 1, 2 | `null` (column index) | Default class mapping |

Scores are multiples of 1/20 and include ties within and across columns. Exact `Fraction` arithmetic computes every value. ROC curves use one point per distinct score, in descending order, after the `(0, 0)` origin. ROC-AUC is the trapezoid over those points. The generator asserts that it equals the Mann-Whitney pair count with ties worth one half. Average precision is the step sum `Σ (Rₙ − Rₙ₋₁) Pₙ` over distinct thresholds. Micro averages pool every `(row, class)` pair.

## Undefined classes

A class with no positives, or no negatives, has no defined ROC-AUC. A class with no positives has no defined average precision. SwiftSci leaves such classes out of macro and weighted averages; the weighted average uses class support. The contract encodes each per-class score as a defined flag (0 or 1) followed by its value, and records 0 as the value of an undefined score.

scikit-learn's `roc_auc_score(average='macro', multi_class='ovr')` returns `nan` for the non-contiguous case, and `average_precision_score(average='macro')` counts the absent class as 0 (0.5646 here). These are intentional semantic differences, not tolerance failures. The NumPy comparison worker follows SwiftSci's definition.

## Output order

Each reference lists its segments under `outputOrder`:

1. `classes`
2. ROC-AUC macro, weighted and micro
3. Average precision macro, weighted and micro
4. Per-class ROC-AUC defined flags, then values
5. Per-class average precision defined flags, then values
6. For each `curve_classes` index: point count, then FPR, TPR and the finite thresholds (the origin threshold is omitted) when the curve exists

The worker requests a curve for the absent class 20, which must return an empty curve (count 0). Tolerances are `1e-12` absolute and relative.

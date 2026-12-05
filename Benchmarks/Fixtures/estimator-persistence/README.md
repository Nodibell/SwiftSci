# Fresh-process estimator persistence contracts

The [estimator persistence profile](../../Specs/profiles/persisted-estimators.json) checks that eight estimators whose save and load APIs were added or extended in 3.16 reproduce their outputs bit for bit in a new process. [build_estimator_persistence_fixtures.py](../../Tools/build_estimator_persistence_fixtures.py) generates one case per estimator from [source-spec.json](source-spec.json).

| Estimator | Task |
| --- | --- |
| `LinearSVC` | binary classification |
| `HistGradientBoostingClassifier` | multiclass classification |
| `HistGradientBoostingRegressor` | regression |
| `CalibratedClassifier` (`LinearSVC` base) | binary classification |
| `MLPClassifier` | multiclass classification |
| `OneVsRestClassifier` | multiclass classification |
| `NaiveBayes` | multiclass classification |
| `ComplementNaiveBayes` | multiclass classification (non-negative counts) |

Each case has 36 training rows and 8 query rows built from integer formulas with three features.

## Persistence identity

These cases test persistence, not model quality. The oracle is the estimator's own in-process output before `save(to:)`. The worker records predictions and, for classifiers, `predictProbability`, saves the model, and starts a child process. The child loads the file with the estimator's `load(from:)` and writes the same outputs as raw `UInt64` bit patterns. The parent counts mismatching bit patterns.

The reference is `[query rows, output width, prediction bit mismatches, probability bit mismatches, success]`, which is `[8, width, 0, 0, 1]`, compared with zero tolerance. The output width is the class count for classifiers and 1 for the regressor. Any changed bit, missing value, non-finite output or failed child fails the case.

The Python comparison worker fits NumPy centroid and least-squares stand-ins, round-trips them through NPZ in a new process and applies the same identity check. It does not reproduce the SwiftSci estimators.

In SwiftSci 3.16.2 the `LinearSVC` and `CalibratedClassifier` cases failed: the CPU solver used a fixed 0.1 step, which diverges on unscaled features and left NaN weights that `save(to:)` rejected. See the `[Unreleased]` CHANGELOG entry.

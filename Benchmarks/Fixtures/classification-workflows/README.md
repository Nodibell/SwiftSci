# Persisted classification pipeline contracts

The [classification profile](../../Specs/profiles/persisted-classification.json) checks a 3.16 `ClassificationPipeline([Imputer(strategy: .mean), StandardScaler()], estimator: DecisionTreeClassifier(maxDepth: 3))` through three routes. [build_classification_workflow_fixtures.py](../../Tools/build_classification_workflow_fixtures.py) generates the inputs and references from [source-spec.json](source-spec.json). The exact reference lives in [classification_workflow_fixtures.py](../../Tools/classification_workflow_fixtures.py).

| Route | Public APIs exercised |
| --- | --- |
| `fit` | Pipeline fit, `predict`, `predictProbability` |
| `artifact` | `PipelineArtifact` save, then load and predict in a fresh process |
| `coreml` | `writeCoreML`, then Core ML compile, load and predict (CPU only) in a fresh process |

Twelve training rows have three features (`dose`, `signal`, `offset`) with missing values in every column and labels 2, 5 and 9. Five held-out rows include missing values. The tree has three splits and four leaves. The held-out rows reach three distinct leaves, including an impure leaf, so probabilities are not one-hot.

## Reference

The reference imputes column means and computes population variances in `Fraction` arithmetic. Scales use 60-digit `Decimal` square roots. It grows a Gini CART on the imputed raw values. Standard scaling is monotone per feature, so it does not change the tree's partitions. It refuses fragile inputs instead of guessing a tie-break:

- the best split must beat the runner-up by at least 1/1000 Gini gain;
- every leaf must have a unique majority;
- every held-out value must be at least 1/20 of a standard deviation from every split threshold, compared exactly through squares.

The Python comparison worker fits the same CART in NumPy and reloads an NPZ file in a new process.

## Output order

Training count, held-out count, width, imputer statistics, scaler means, scaler scales, classes, training-row predictions, held-out labels and held-out probabilities (row-major, sorted classes). The `artifact` and `coreml` routes append the reloaded labels and probabilities. The final value is 1 only after all in-process checks pass and the child process reports a distinct process ID. Tolerances are `1e-10` absolute and relative.

In SwiftSci 3.16.2 the Core ML route failed: decision tree exports wrote one vote for each leaf's majority class, so Core ML reported probability 1 where SwiftSci reports the leaf distribution. See the `[Unreleased]` CHANGELOG entry.

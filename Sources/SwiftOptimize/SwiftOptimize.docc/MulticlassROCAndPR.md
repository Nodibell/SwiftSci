# Multiclass ROC and Precision-Recall Metrics

Score multiclass probability outputs with one-vs-rest ROC and precision-recall curves and averaged AUC values.

## Overview

Binary ROC and PR metrics need one score per sample. For a multiclass classifier, `Metrics` treats each class as
a one-vs-rest problem: samples of that class are positives, all others negatives, and the class's probability
column is the score. The results equal scikit-learn's metrics on `label_binarize` targets.

- `rocCurve(yTrue:probabilities:classIndex:classes:)` and `prCurve(yTrue:probabilities:classIndex:classes:)` return
  the curve for one class.
- `rocAUCPerClass(yTrue:probabilities:classes:)` and `averagePrecisionPerClass(yTrue:probabilities:classes:)`
  return one score per class, `nan` where a class has no positive or no negative samples.
- `rocAUC(yTrue:probabilities:classes:average:)` and `averagePrecision(yTrue:probabilities:classes:average:)`
  combine them with ``MulticlassAveraging``.

### Averaging

| Mode | Combination |
|---|---|
| ``MulticlassAveraging/macro`` | Unweighted mean over classes with a defined score |
| ``MulticlassAveraging/weighted`` | Mean weighted by each class's number of true samples |
| ``MulticlassAveraging/micro`` | One binary problem over every (sample, class) pair |

Macro and weighted averages skip classes whose score is undefined. Malformed inputs return `nan` or an empty curve.

### Example

Column `j` of `probabilities` belongs to `classes[j]`. SwiftML classifiers order their `predictProbability`
columns by the sorted training labels, so pass those labels when they are not `0..<columnCount`:

```swift
import SwiftOptimize

let yTrue = [0, 1, 2, 2, 1, 0]
let probabilities: [[Double]] = [
    [0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7],
    [0.3, 0.3, 0.4], [0.4, 0.5, 0.1], [0.5, 0.3, 0.2],
]
let macroAUC = Metrics.rocAUC(yTrue: yTrue, probabilities: probabilities, average: .macro)
let microAP = Metrics.averagePrecision(yTrue: yTrue, probabilities: probabilities, average: .micro)
let perClass = Metrics.rocAUCPerClass(yTrue: yTrue, probabilities: probabilities)
let curve = Metrics.rocCurve(yTrue: yTrue, probabilities: probabilities, classIndex: 2)
```

## Topics

### Averaging
- ``MulticlassAveraging``

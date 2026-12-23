# End-to-End AutoML Guide

Profile tabular datasets, run leak-free Bayesian or Hyperband hyperparameter search, combine top models with blending or stacking ensembles, export to Core ML, and plug in custom domain adapters.

## Overview

`SwiftOptimize` provides an end-to-end AutoML pipeline built on ``AutoML``, ``AutoMLDataProfile``, ``AutoMLPreprocessingConfiguration``, ``AutoMLEnsemble``, and ``AutoMLCandidateFactory``.

## 1. Tabular Profiling and Bayesian AutoML

Use ``AutoML/profile(dataFrame:targetColumn:featureColumns:)`` to inspect numeric columns, missingness, constant features, inferred task type, and ``TargetLeakageDetector`` warnings before running leak-free cross-validation with `includePreprocessingSearch: true`.

```swift
import Foundation
import SwiftDataFrame
import SwiftML
import SwiftOptimize

// Inspect schema, missingness, constants, and potential target leakage
let profile = try AutoML.profile(dataFrame: df, targetColumn: "label")
let cleanFeatures = profile.featureColumns.filter { column in
    !profile.leakageWarnings.contains { $0.featureName == column }
}

let automl = AutoML(
    timeBudgetSeconds: 30,
    strategy: .bayesian,
    taskType: .auto,
    nFolds: 3,
    budget: SearchBudget(maxTrials: 12, maxConcurrency: 2),
    searchIterations: 4,
    seed: UInt64(42),
    includePreprocessingSearch: true
)

let report = try await automl.fit(
    dataFrame: df,
    targetColumn: "label",
    featureColumns: cleanFeatures,
    checkLeakage: true
)
print("Best model: \(await automl.bestModelName ?? "-")")
print("CV score: \(report.metrics["cv_score"] ?? 0.0)")
```

## 2. Refit, Persist, and Deploy with Core ML

Refit the winning candidate (including any fitted inside-fold preprocessing pipeline) on the full dataset, save it with ``AutoMLFittedModel/save(to:)``, and export it to Apple Core ML (`.mlpackage` or compiled `.mlmodelc`).

<!-- docc-snippet-setup
let automl = AutoML(strategy: .bayesian, taskType: .classification, nFolds: 3, searchIterations: 2, includePreprocessingSearch: true)
_ = try await automl.fit(features: X_train, targets: y_train)
-->
```swift
import CoreML
import Foundation
import SwiftML
import SwiftOptimize

let winner = try await automl.refitBestModel(features: X_train, targets: y_train)

let archiveURL = URL(fileURLWithPath: "/tmp/AutoMLWinner.json")
try await winner.save(to: archiveURL)
let restored = try await AutoMLFittedModel.load(from: archiveURL)

let featureNames = ["f0", "f1"]
let packageURL = URL(fileURLWithPath: "/tmp/AutoMLWinner.mlpackage")
try await restored.writeMLPackage(to: packageURL, featureNames: featureNames, outputName: "prediction")

let compiledURL = URL(fileURLWithPath: "/tmp/AutoMLWinner.mlmodelc")
try await restored.exportCompiledCoreML(to: compiledURL, featureNames: featureNames, outputName: "prediction")
```

## 3. Top-k Ensembles (Blending and Stacking)

Combine the top-$k$ distinct candidates from the leaderboard using either weighted probability/prediction averaging (`.weightedAverage`) or strictly out-of-fold stacking (`.stacking`), then persist and reload the full ensemble via ``AutoMLEnsemble``.

<!-- docc-snippet-setup
let automl = AutoML(strategy: .randomSearch, taskType: .classification, nFolds: 3, searchIterations: 2)
_ = try await automl.fit(features: X_train, targets: y_train)
-->
```swift
import Foundation
import SwiftOptimize

let ensemble = try await automl.buildEnsemble(
    features: X_train,
    targets: y_train,
    topK: 3,
    strategy: .stacking
)

let ensembleURL = URL(fileURLWithPath: "/tmp/AutoMLEnsemble.json")
try await ensemble.save(to: ensembleURL)
let reloadedEnsemble = try await AutoMLEnsemble.load(from: ensembleURL)

let predictions = try await reloadedEnsemble.predict(features: X_test)
let probabilities = try await reloadedEnsemble.predictProbability(features: X_test)
print("Predictions: \(predictions.count), Probabilities: \(probabilities.count)")
```

## 4. Custom Domain Search (`AutoMLCandidateFactory`)

Implement ``AutoMLCandidateFactory`` to search hyperparameters for custom domains (such as time-series forecasting, clustering, or signal processing) using ``AutoML/searchDomain(candidates:strategy:iterations:seed:budget:)``.

```swift
import Foundation
import SwiftOptimize

struct MovingAverageFactory: AutoMLCandidateFactory {
    let name = "MovingAverage"
    let parameterSpace = ParameterSpace([
        ("window", .int(lower: 2, upper: 8, step: 2)),
        ("damping", .double(lower: 0.1, upper: 0.9, gridPoints: 5))
    ])

    func evaluate(point: ParameterPoint, resource: Int?) async throws -> [Double] {
        let window = Double(point.int("window") ?? 4)
        let damping = point.double("damping") ?? 0.5
        let score = 1.0 - abs(window - 4.0) * 0.05 - abs(damping - 0.5) * 0.2
        return [score, score - 0.01]
    }
}

let domainLeaderboard = try await AutoML.searchDomain(
    candidates: [MovingAverageFactory()],
    strategy: .bayesian,
    iterations: 6,
    seed: 42,
    budget: SearchBudget(maxConcurrency: 2)
)
print("Top domain candidate: \(domainLeaderboard.first?.displayName ?? "-")")
```

## Topics

### AutoML Core & Ensembles
- ``AutoML``
- ``AutoMLStrategy``
- ``AutoMLTaskType``
- ``AutoMLFittedModel``
- ``AutoMLEnsemble``
- ``AutoMLEnsembleStrategy``

### Tabular Profiling & Domain Extensions
- ``AutoMLDataProfile``
- ``AutoMLPreprocessingConfiguration``
- ``AutoMLCandidateFactory``
- ``AutoMLDomainLeaderboardEntry``

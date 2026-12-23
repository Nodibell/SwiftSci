# ``SwiftStats``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Vectorized Statistical Computing & Inferential Analytics.

## Overview

`SwiftStats` provides high-performance statistical primitives and hypothesis testing functions powered by Accelerate vDSP hardware acceleration.

### Key Capabilities

- **Vectorized Reductions**: Accelerated mean, variance, standard deviation, skewness, kurtosis, and quantiles.
- **Hypothesis Testing**: One-sample, two-sample (Welch by default, pooled Student with `equalVariances: true`) and paired t-tests, One-Way ANOVA (also on exact decimal strings), chi-square goodness of fit, and Shapiro-Wilk / Kolmogorov-Smirnov normality tests. P-values come from internal Student-t, χ², F and normal distribution functions, which are not public API.
- **Correlation & Drift**: Pearson and Spearman correlation, correlation matrices, Population Stability Index, and Wasserstein distance.
- **Survival Analysis**: Kaplan-Meier survival curve estimation and Cox Proportional Hazards regression.

### Example Usage

```swift
import SwiftStats

let data: [Double] = [12.5, 14.2, 15.8, 11.0, 16.3]
let mean = try Stats.mean(data)

let groupA: [Double] = [12.1, 14.3, 11.8, 13.5, 15.0]
let groupB: [Double] = [9.8, 10.5, 11.2, 10.1, 9.4]
let tTest = try Stats.tTest(sample1: groupA, sample2: groupB)   // Welch's t-test
```

## Topics

### Guides & Tutorials
- <doc:DescriptiveStatistics>
- <doc:HypothesisTesting>

- <doc:ChoosingDotProductAccuracy>
- <doc:DecimalANOVA>

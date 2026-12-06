import Foundation

/// Unit used when labeling angular spokes on `.polar` charts.
public enum ChartPolarAngleUnit: String, Sendable, CaseIterable {
    /// Labels spokes in degrees (`0°`, `30°`, …, `330°`).
    case degrees
    /// Labels spokes in radians (`0`, `π/6`, …, `11π/6`).
    case radians
}

/// Pure-Swift mathematical samplers that generate `ChartSeriesData` from functions,
/// parametric equations, and polar curves without SwiftUI dependencies.
public enum ChartMathSampler {
    /// Uniformly samples a scalar function `y = f(x)` over `range`.
    ///
    /// Non-finite outputs are recorded as `Double.nan` so renderers break the curve cleanly.
    /// When `asymptoteThreshold` is set, consecutive finite jumps exceeding the threshold also
    /// insert a `Double.nan` break to prevent spurious vertical lines across asymptotes.
    /// - Parameters:
    ///   - id: Unique series identifier. Defaults to a generated UUID string.
    ///   - name: Optional display name for legends.
    ///   - hexColor: CSS hex color string. Defaults to `"#0A84FF"`.
    ///   - range: Closed domain interval `[minX, maxX]` to sample.
    ///   - samples: Number of sample points (clamped to `>= 2`). Defaults to `400`.
    ///   - asymptoteThreshold: Optional maximum jump `|y_i - y_{i-1}|` allowed before breaking the curve.
    ///   - function: Scalar function evaluated at each sample `x`.
    /// - Returns: A `ChartSeriesData` containing sampled `(x, y)` arrays.
    public static func sampleFunction(
        id: String = UUID().uuidString,
        name: String? = nil,
        hexColor: String = "#0A84FF",
        in range: ClosedRange<Double>,
        samples: Int = 400,
        asymptoteThreshold: Double? = nil,
        _ function: (Double) -> Double
    ) -> ChartSeriesData {
        let count = Swift.max(2, samples)
        let lo = range.lowerBound
        let hi = range.upperBound
        let span = hi - lo

        var xs: [Double] = []
        var ys: [Double] = []
        xs.reserveCapacity(count)
        ys.reserveCapacity(count)

        var previousFiniteY: Double?

        for idx in 0..<count {
            let t = Double(idx) / Double(count - 1)
            let xv = lo + span * t
            let rawY = function(xv)
            xs.append(xv)

            guard rawY.isFinite else {
                ys.append(.nan)
                previousFiniteY = nil
                continue
            }

            if let threshold = asymptoteThreshold,
               threshold.isFinite,
               threshold > 0,
               let prevY = previousFiniteY,
               abs(rawY - prevY) > threshold {
                ys.append(.nan)
                previousFiniteY = nil
            } else {
                ys.append(rawY)
                previousFiniteY = rawY
            }
        }

        return ChartSeriesData(
            id: id,
            name: name,
            x: xs,
            y: ys,
            hexColor: hexColor
        )
    }

    /// Uniformly samples a 2D parametric curve `(x(t), y(t))` over parameter interval `range`.
    /// - Parameters:
    ///   - id: Unique series identifier. Defaults to a generated UUID string.
    ///   - name: Optional display name for legends.
    ///   - hexColor: CSS hex color string. Defaults to `"#AF52DE"`.
    ///   - range: Closed parameter interval `[tMin, tMax]`.
    ///   - samples: Number of sample points (clamped to `>= 2`). Defaults to `400`.
    ///   - x: Horizontal coordinate function `x(t)`.
    ///   - y: Vertical coordinate function `y(t)`.
    /// - Returns: A `ChartSeriesData` containing sampled `(x, y)` pairs.
    public static func sampleParametric(
        id: String = UUID().uuidString,
        name: String? = nil,
        hexColor: String = "#AF52DE",
        in range: ClosedRange<Double>,
        samples: Int = 400,
        x: (Double) -> Double,
        y: (Double) -> Double
    ) -> ChartSeriesData {
        let count = Swift.max(2, samples)
        let lo = range.lowerBound
        let hi = range.upperBound
        let span = hi - lo

        var xs: [Double] = []
        var ys: [Double] = []
        xs.reserveCapacity(count)
        ys.reserveCapacity(count)

        for idx in 0..<count {
            let frac = Double(idx) / Double(count - 1)
            let t = lo + span * frac
            let xv = x(t)
            let yv = y(t)
            xs.append(xv.isFinite ? xv : .nan)
            ys.append(yv.isFinite ? yv : .nan)
        }

        return ChartSeriesData(
            id: id,
            name: name,
            x: xs,
            y: ys,
            hexColor: hexColor
        )
    }

    /// Uniformly samples a polar curve `r = f(theta)` over `thetaRange` (in radians).
    ///
    /// Stores `theta` in `x` and `r` in `y`.
    /// - Parameters:
    ///   - id: Unique series identifier. Defaults to a generated UUID string.
    ///   - name: Optional display name for legends.
    ///   - hexColor: CSS hex color string. Defaults to `"#FF9500"`.
    ///   - thetaRange: Closed angular interval in radians. Defaults to `0...(2 * .pi)`.
    ///   - samples: Number of sample points (clamped to `>= 2`). Defaults to `400`.
    ///   - radius: Polar radius function `r(theta)`.
    /// - Returns: A `ChartSeriesData` with `x = theta` and `y = r`.
    public static func samplePolar(
        id: String = UUID().uuidString,
        name: String? = nil,
        hexColor: String = "#FF9500",
        in thetaRange: ClosedRange<Double> = 0...(2.0 * .pi),
        samples: Int = 400,
        _ radius: (Double) -> Double
    ) -> ChartSeriesData {
        let count = Swift.max(2, samples)
        let lo = thetaRange.lowerBound
        let hi = thetaRange.upperBound
        let span = hi - lo

        var thetas: [Double] = []
        var radii: [Double] = []
        thetas.reserveCapacity(count)
        radii.reserveCapacity(count)

        for idx in 0..<count {
            let frac = Double(idx) / Double(count - 1)
            let theta = lo + span * frac
            let r = radius(theta)
            thetas.append(theta.isFinite ? theta : .nan)
            radii.append(r.isFinite ? r : .nan)
        }

        return ChartSeriesData(
            id: id,
            name: name,
            x: thetas,
            y: radii,
            hexColor: hexColor
        )
    }
}

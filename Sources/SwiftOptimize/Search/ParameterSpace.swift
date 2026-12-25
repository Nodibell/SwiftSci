import Foundation

// MARK: - SplitMix64 PRNG

/// Deterministic 64-bit SplitMix64 pseudo-random number generator for hyperparameter sampling.
internal struct SplitMix64: RandomNumberGenerator, Sendable {
    private var state: UInt64

    /// Creates a SplitMix64 generator initialized with `seed`.
    init(seed: UInt64) {
        self.state = seed
    }

    /// Returns the next uniformly distributed 64-bit unsigned integer.
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Returns an unbiased pseudo-random integer in `0..<upperBound`.
    mutating func nextInt(upperBound: Int) -> Int {
        precondition(upperBound > 0, "upperBound must be positive")
        let bound = UInt64(upperBound)
        let threshold = (0 &- bound) % bound
        while true {
            let value = next()
            if value >= threshold {
                return Int(value % bound)
            }
        }
    }

    /// Returns a uniformly distributed `Double` in `[0.0, 1.0)`.
    mutating func nextDouble() -> Double {
        Double(next() >> 11) * (1.0 / Double(UInt64(1) << 53))
    }
}

// MARK: - ParameterValue

/// A typed scalar hyperparameter value used in ``ParameterPoint`` and ``ParameterDimension``.
public enum ParameterValue: Sendable, Hashable, Codable, CustomStringConvertible {
    /// An integer parameter value.
    case int(Int)
    /// A floating-point parameter value.
    case double(Double)
    /// A string parameter value (such as a split criterion or activation name).
    case string(String)
    /// A boolean parameter value.
    case bool(Bool)

    /// Returns the underlying integer if this value is `.int`, otherwise `nil`.
    public var intValue: Int? {
        guard case .int(let value) = self else { return nil }
        return value
    }

    /// Returns the underlying floating-point value if this value is `.double`, otherwise `nil`.
    public var doubleValue: Double? {
        guard case .double(let value) = self else { return nil }
        return value
    }

    /// Returns the underlying string if this value is `.string`, otherwise `nil`.
    public var stringValue: String? {
        guard case .string(let value) = self else { return nil }
        return value
    }

    /// Returns the underlying boolean if this value is `.bool`, otherwise `nil`.
    public var boolValue: Bool? {
        guard case .bool(let value) = self else { return nil }
        return value
    }

    /// Human-readable representation of the hyperparameter value.
    public var description: String {
        switch self {
        case .int(let value):
            return String(value)
        case .double(let value):
            return Self.formatDouble(value)
        case .string(let value):
            return value
        case .bool(let value):
            return value ? "true" : "false"
        }
    }

    private static func formatDouble(_ value: Double) -> String {
        if value == 0 { return "0" }
        return String(format: "%.6g", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}

// MARK: - ParameterDimension

/// Specification of a single hyperparameter dimension within a ``ParameterSpace``.
public enum ParameterDimension: Sendable, Equatable, Codable {
    /// Inclusive integer range `[lower, upper]` with grid increment `step`.
    case int(lower: Int, upper: Int, step: Int = 1)
    /// Linearly spaced floating-point range `[lower, upper]` with `gridPoints` grid subdivisions.
    case double(lower: Double, upper: Double, gridPoints: Int = 5)
    /// Logarithmically spaced positive floating-point range `[lower, upper]` with `gridPoints` grid subdivisions.
    case logDouble(lower: Double, upper: Double, gridPoints: Int = 5)
    /// Discrete set of candidate ``ParameterValue`` options.
    case categorical([ParameterValue])

    /// Validates dimension bounds, step size, grid resolution, and non-empty categories.
    /// - Parameter name: Parameter name used in diagnostic error messages.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` if any constraint is violated.
    internal func validate(name: String) throws {
        switch self {
        case .int(let lower, let upper, let step):
            guard lower <= upper else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' int range requires lower (\(lower)) <= upper (\(upper))."
                )
            }
            guard step > 0 else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' int step must be > 0, got \(step)."
                )
            }
        case .double(let lower, let upper, let gridPoints):
            guard lower.isFinite, upper.isFinite else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' double bounds must be finite."
                )
            }
            guard lower <= upper else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' double range requires lower (\(lower)) <= upper (\(upper))."
                )
            }
            guard (upper - lower).isFinite else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' double range span (upper - lower) must be finite."
                )
            }
            guard gridPoints >= 2 else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' gridPoints must be >= 2, got \(gridPoints)."
                )
            }
        case .logDouble(let lower, let upper, let gridPoints):
            guard lower.isFinite, upper.isFinite else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' logDouble bounds must be finite."
                )
            }
            guard lower > 0 else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' logDouble requires lower > 0, got \(lower)."
                )
            }
            guard lower <= upper else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' logDouble range requires lower (\(lower)) <= upper (\(upper))."
                )
            }
            guard gridPoints >= 2 else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' gridPoints must be >= 2, got \(gridPoints)."
                )
            }
        case .categorical(let values):
            guard !values.isEmpty else {
                throw ValidationError.invalidParameter(
                    "Parameter '\(name)' categorical values must not be empty."
                )
            }
        }
    }

    /// Expands this dimension into an ordered array of discrete grid values.
    internal func gridValues() -> [ParameterValue] {
        switch self {
        case .int(let lower, let upper, let step):
            return stride(from: lower, through: upper, by: step).map { .int($0) }
        case .double(let lower, let upper, let gridPoints):
            if lower == upper { return [.double(lower)] }
            return (0..<gridPoints).map { idx in
                if idx == 0 { return .double(lower) }
                if idx == gridPoints - 1 { return .double(upper) }
                let t = Double(idx) / Double(gridPoints - 1)
                return .double(lower + t * (upper - lower))
            }
        case .logDouble(let lower, let upper, let gridPoints):
            if lower == upper { return [.double(lower)] }
            let logLower = log(lower)
            let logUpper = log(upper)
            return (0..<gridPoints).map { idx in
                if idx == 0 { return .double(lower) }
                if idx == gridPoints - 1 { return .double(upper) }
                let t = Double(idx) / Double(gridPoints - 1)
                let sampled = exp(logLower + t * (logUpper - logLower))
                return .double(min(upper, max(lower, sampled)))
            }
        case .categorical(let values):
            return values
        }
    }

    /// Samples a single random value from this dimension using `rng`.
    internal func sample(using rng: inout SplitMix64) -> ParameterValue {
        switch self {
        case .int(let lower, let upper, let step):
            let lowerBits = UInt64(UInt(bitPattern: lower))
            let upperBits = UInt64(UInt(bitPattern: upper))
            let span = upperBits &- lowerBits
            let stepBits = UInt64(step)
            let stepsCount = span / stepBits
            if stepsCount == UInt64.max {
                let offset = rng.next()
                return .int(Int(bitPattern: UInt(truncatingIfNeeded: lowerBits &+ offset &* stepBits)))
            }
            let bound = stepsCount + 1
            let threshold = (0 &- bound) % bound
            var value = rng.next()
            while value < threshold {
                value = rng.next()
            }
            let offset = value % bound
            return .int(Int(bitPattern: UInt(truncatingIfNeeded: lowerBits &+ offset &* stepBits)))
        case .double(let lower, let upper, _):
            if lower == upper { return .double(lower) }
            let u = rng.nextDouble()
            return .double(lower + u * (upper - lower))
        case .logDouble(let lower, let upper, _):
            if lower == upper { return .double(lower) }
            let u = rng.nextDouble()
            let logLower = log(lower)
            let logUpper = log(upper)
            let sampled = exp(logLower + u * (logUpper - logLower))
            return .double(min(upper, max(lower, sampled)))
        case .categorical(let values):
            let index = rng.nextInt(upperBound: values.count)
            return values[index]
        }
    }
}

// MARK: - ParameterPoint

/// A concrete hyperparameter assignment mapping parameter names to typed ``ParameterValue`` instances.
public struct ParameterPoint: Sendable, Hashable, Codable, CustomStringConvertible {
    /// Stored parameter assignments keyed by parameter name.
    public let values: [String: ParameterValue]

    /// Creates a hyperparameter point from a dictionary of named values.
    /// - Parameter values: Mapping from parameter name to ``ParameterValue``.
    public init(values: [String: ParameterValue] = [:]) {
        self.values = values
    }

    /// Accesses the ``ParameterValue`` associated with `name`, or `nil` if absent.
    public subscript(_ name: String) -> ParameterValue? {
        values[name]
    }

    /// Returns the integer value for `name`, or `nil` if missing or not an integer.
    /// - Parameter name: Parameter name.
    /// - Returns: The `Int` value if present and `.int`.
    public func int(_ name: String) -> Int? {
        values[name]?.intValue
    }

    /// Returns the floating-point value for `name`, or `nil` if missing or not a double.
    /// - Parameter name: Parameter name.
    /// - Returns: The `Double` value if present and `.double`.
    public func double(_ name: String) -> Double? {
        values[name]?.doubleValue
    }

    /// Returns the string value for `name`, or `nil` if missing or not a string.
    /// - Parameter name: Parameter name.
    /// - Returns: The `String` value if present and `.string`.
    public func string(_ name: String) -> String? {
        values[name]?.stringValue
    }

    /// Returns the boolean value for `name`, or `nil` if missing or not a boolean.
    /// - Parameter name: Parameter name.
    /// - Returns: The `Bool` value if present and `.bool`.
    public func bool(_ name: String) -> Bool? {
        values[name]?.boolValue
    }

    /// Deterministic sorted representation of the parameter assignments.
    public var description: String {
        if values.isEmpty { return "ParameterPoint()" }
        let formatted = values.keys.sorted()
            .map { "\($0): \(values[$0]!)" }
            .joined(separator: ", ")
        return "ParameterPoint(\(formatted))"
    }

    /// Converts values to string representations suitable for ``AutoMLLeaderboardEntry``.
    internal var stringDictionary: [String: String] {
        var result: [String: String] = [:]
        result.reserveCapacity(values.count)
        for (key, value) in values {
            result[key] = value.description
        }
        return result
    }
}

// MARK: - ParameterSpace

/// An ordered, deterministic hyperparameter search space supporting grid enumeration and seeded random sampling.
///
/// Dimensions are stored in an explicit ordered sequence (lexicographically sorted when initialized from a dictionary)
/// so grid enumeration and PRNG draws are 100% reproducible across processes regardless of `Dictionary` hash seeds.
public struct ParameterSpace: Sendable, Equatable, Codable {
    /// A single named dimension entry inside a ``ParameterSpace``.
    public struct NamedDimension: Sendable, Equatable, Codable {
        /// Parameter name.
        public let name: String
        /// Dimension bounds or discrete choices.
        public let dimension: ParameterDimension

        /// Creates a named dimension entry.
        /// - Parameters:
        ///   - name: Parameter name.
        ///   - dimension: Dimension specification.
        public init(name: String, dimension: ParameterDimension) {
            self.name = name
            self.dimension = dimension
        }
    }

    /// Ordered hyperparameter dimensions defining this search space.
    public let dimensions: [NamedDimension]

    /// Ordered parameter names in this search space.
    public var names: [String] {
        dimensions.map(\.name)
    }

    /// Whether the search space contains zero dimensions.
    public var isEmpty: Bool {
        dimensions.isEmpty
    }

    /// Number of hyperparameter dimensions in this search space.
    public var count: Int {
        dimensions.count
    }

    /// Creates a parameter space from an ordered list of ``NamedDimension`` entries.
    /// - Parameter dimensions: Ordered named dimensions.
    public init(_ dimensions: [NamedDimension] = []) {
        self.dimensions = dimensions
    }

    /// Creates a parameter space from an ordered list of `(name, dimension)` pairs.
    /// - Parameter dimensions: Ordered name-dimension pairs.
    public init(_ dimensions: [(String, ParameterDimension)]) {
        self.dimensions = dimensions.map { NamedDimension(name: $0.0, dimension: $0.1) }
    }

    /// Creates a parameter space from a dictionary of dimensions, sorting parameter names lexicographically
    /// for cross-process determinism.
    /// - Parameter dimensions: Mapping from parameter name to ``ParameterDimension``.
    public init(_ dimensions: [String: ParameterDimension]) {
        self.dimensions = dimensions.keys.sorted().map { key in
            NamedDimension(name: key, dimension: dimensions[key]!)
        }
    }

    /// Returns the dimension registered for `name`, or `nil` if absent.
    public subscript(_ name: String) -> ParameterDimension? {
        dimensions.first(where: { $0.name == name })?.dimension
    }

    /// Validates that all dimension names are non-empty and unique and all dimension constraints hold.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` if any name or dimension constraint is invalid.
    public func validate() throws {
        var seen: Set<String> = []
        seen.reserveCapacity(dimensions.count)
        for entry in dimensions {
            guard !entry.name.isEmpty else {
                throw ValidationError.invalidParameter("Parameter name must not be empty.")
            }
            guard seen.insert(entry.name).inserted else {
                throw ValidationError.invalidParameter("Duplicate parameter name '\(entry.name)' in ParameterSpace.")
            }
            try entry.dimension.validate(name: entry.name)
        }
    }

    /// Generates the deterministic lexicographic Cartesian product of discrete grid values.
    /// - Parameter limit: Optional maximum number of grid points to materialize.
    /// - Returns: Ordered array of ``ParameterPoint`` configurations.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` if the space is invalid or `limit < 0`.
    public func gridPoints(limit: Int? = nil) throws -> [ParameterPoint] {
        try validate()
        if let limit {
            guard limit >= 0 else {
                throw ValidationError.invalidParameter("Grid point limit must be non-negative, got \(limit).")
            }
            if limit == 0 { return [] }
        }
        if dimensions.isEmpty {
            return [ParameterPoint(values: [:])]
        }

        let axes: [(name: String, values: [ParameterValue])] = dimensions.map { entry in
            (entry.name, entry.dimension.gridValues())
        }
        for axis in axes where axis.values.isEmpty {
            return []
        }

        var points: [ParameterPoint] = []
        var current: [String: ParameterValue] = [:]
        current.reserveCapacity(axes.count)

        func build(axisIndex: Int) {
            if let limit, points.count >= limit {
                return
            }
            if axisIndex == axes.count {
                points.append(ParameterPoint(values: current))
                return
            }
            let axis = axes[axisIndex]
            for value in axis.values {
                if let limit, points.count >= limit {
                    return
                }
                current[axis.name] = value
                build(axisIndex: axisIndex + 1)
            }
            current.removeValue(forKey: axis.name)
        }

        build(axisIndex: 0)
        return points
    }

    /// Samples `count` hyperparameter points deterministically using a SplitMix64 PRNG.
    /// - Parameters:
    ///   - count: Number of points to sample (must be non-negative).
    ///   - seed: 64-bit random seed (default: `42`).
    /// - Returns: Array of `count` sampled ``ParameterPoint`` instances.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` if the space is invalid or `count < 0`.
    public func samplePoints(count: Int, seed: UInt64 = 42) throws -> [ParameterPoint] {
        try validate()
        guard count >= 0 else {
            throw ValidationError.invalidParameter("Sample count must be non-negative, got \(count).")
        }
        if count == 0 { return [] }
        if dimensions.isEmpty {
            return Array(repeating: ParameterPoint(values: [:]), count: count)
        }

        var rng = SplitMix64(seed: seed)
        var points: [ParameterPoint] = []
        points.reserveCapacity(count)

        for _ in 0..<count {
            var values: [String: ParameterValue] = [:]
            values.reserveCapacity(dimensions.count)
            for entry in dimensions {
                values[entry.name] = entry.dimension.sample(using: &rng)
            }
            points.append(ParameterPoint(values: values))
        }

        return points
    }
}

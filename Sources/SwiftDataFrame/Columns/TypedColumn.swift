import Foundation

/// A strongly-typed column backed by a contiguous Swift array.
/// `nil` elements represent null / missing values.
public struct TypedColumn<T: SupportedType>: AnyColumn {

    // MARK: – AnyColumn

    /// The name.
    public let name: String
    /// The dtype.
    public let dtype: ColumnDType
    /// The count.
    public var count: Int {
        switch storage {
        case .optional(let values): values.count
        case .dense(let values, _): values.count
        }
    }
    /// The null count.
    public var nullCount: Int { _nullCount }

    // MARK: – Storage

    /// Optional values. Dense storage materializes an array on each request.
    @inlinable
    public var values: [T?] {
        switch storage {
        case .optional(let values): return values
        case .dense(let values, let validity):
            guard let validity else { return values.map(Optional.some) }
            return values.indices.map { row in
                validity[row >> 6] & (UInt64(1) << (row & 63)) == 0 ? nil : values[row]
            }
        }
    }

    @usableFromInline
    internal enum Storage: Sendable {
        case optional([T?])
        case dense([T], validity: [UInt64]?)
    }
    @usableFromInline
    internal let storage: Storage

    private let _nullCount: Int

    // MARK: – Init

    /// Creates a new instance with optional values.
    /// - Parameters:
    ///   - name: The name.
    ///   - values: The values (optional elements).
    public init(name: String, values: [T?]) {
        var nullCount = 0
        for case nil in values {
            nullCount += 1
        }
        self.init(name: name, values: values, nullCount: nullCount)
    }

    @usableFromInline
    internal init(name: String, values: [T?], nullCount: Int) {
        self.init(name: name, storage: .optional(values), nullCount: nullCount)
    }

    private init(name: String, storage: Storage, nullCount: Int) {
        self.name = name
        self.dtype = T.columnDType
        self.storage = storage
        self._nullCount = nullCount
    }

    /// Creates a new instance with non-optional values.
    /// - Parameters:
    ///   - name: The name.
    ///   - values: The values (non-optional elements).
    @inlinable
    public init(name: String, values: [T]) {
        self.init(name: name, values: values.map { $0 as T? }, nullCount: 0)
    }


    // MARK: – Subscript

    /// Accesses the element at the given index.
    /// - Parameters:
    ///   - index: The index.
    public subscript(index: Int) -> T? {
        switch storage {
        case .optional(let values): return values[index]
        case .dense(let values, let validity):
            if let validity, validity[index >> 6] & (UInt64(1) << (index & 63)) == 0 { return nil }
            return values[index]
        }
    }

    // MARK: – AnyColumn conformance

    /// Returns a new column containing elements where the boolean mask is `true`.
    /// - Parameter mask: Array of boolean flags indicating which rows to keep.
    /// - Throws: `SwiftMLError.columnLengthMismatch` if the mask length does not match column count.
    /// - Returns: A new `AnyColumn` filtered by the mask.
    public func filtered(by mask: [Bool]) throws -> any AnyColumn {
        guard mask.count == count else {
            throw SwiftMLError.columnLengthMismatch(
                expected: count, got: mask.count, column: name
            )
        }
        var kept = 0
        for flag in mask where flag { kept += 1 }
        var result: [T?] = []
        result.reserveCapacity(kept)
        var nullCount = 0
        for (val, keep) in zip(values, mask) where keep {
            result.append(val)
            if case nil = val { nullCount += 1 }
        }
        return TypedColumn<T>(name: name, values: result, nullCount: nullCount)
    }

    /// Returns a new column containing only unique elements (preserving order of first appearance).
    public var unique: any AnyColumn {
        return typedUnique
    }

    /// Strongly-typed property returning `TypedColumn<T>` containing only unique elements (preserving order of first appearance).
    /// Returns a new column containing only unique elements (preserving order of first appearance).
    ///
    /// Enforces consistent deduplication: distinct `NaN` payloads deduplicate to the first `NaN`
    /// while remaining distinct from `nil`, and `-0.0` deduplicates with `+0.0`.
    public var typedUnique: TypedColumn<T> {
        var seen: Set<CanonicalUniqueKey> = []
        var seenNull = false
        var uniqueValues: [T?] = []
        uniqueValues.reserveCapacity(count)
        
        for val in values {
            if let v = val {
                if let key = CanonicalUniqueKey.make(v), seen.insert(key).inserted {
                    uniqueValues.append(v)
                }
            } else {
                if !seenNull {
                    seenNull = true
                    uniqueValues.append(nil)
                }
            }
        }
        return TypedColumn<T>(name: name, values: uniqueValues, nullCount: seenNull ? 1 : 0)
    }

    /// Gathers elements at the specified row indices using typed indexed loops.
    /// - Parameter indices: Array of row indices to gather.
    /// - Returns: A new `AnyColumn` containing elements at the requested indices.
    public func gathered(at indices: [Int]) -> any AnyColumn {
        if let doubleCol = self as? TypedColumn<Double> {
            return doubleCol.vGather(at: indices)
        }
        if let int64Col = self as? TypedColumn<Int64> {
            return int64Col.gatheredNumeric(at: indices)
        }
        if let column = self as? TypedColumn<Int> {
            return column.gatheredNumeric(at: indices)
        }
        if let column = self as? TypedColumn<Int32> {
            return column.gatheredNumeric(at: indices)
        }
        if let column = self as? TypedColumn<Float> {
            return column.gatheredNumeric(at: indices)
        }
        if let column = self as? TypedColumn<String> {
            return column.gatheredScalar(at: indices)
        }
        if let column = self as? TypedColumn<Bool> {
            return column.gatheredScalar(at: indices)
        }
        return gatheredScalar(at: indices)
    }

    private func gatheredScalar(at indices: [Int]) -> TypedColumn<T> {
        gatheredNumeric(at: indices)
    }

    /// Gathers elements at the specified row indices using typed indexed loops, placing nil where index is nil.
    public func gatheredWithNulls(at indices: [Int?], newName: String? = nil) -> any AnyColumn {
        if let column = self as? TypedColumn<Double>, column.compactNumericStorage != nil {
            let output = CompactNumericColumn(count: indices.count) { position in
                indices[position].flatMap { column[$0] }
            }
            return TypedColumn<Double>(name: newName ?? name, compactColumn: output)
        }
        let n = indices.count
        var result = Array<T?>(repeating: nil, count: n)
        var gatheredNullCount = 0
        let targetName = newName ?? name
        values.withUnsafeBufferPointer { srcBuf in
            indices.withUnsafeBufferPointer { idxBuf in
                result.withUnsafeMutableBufferPointer { dstBuf in
                    guard let src = srcBuf.baseAddress,
                          let idx = idxBuf.baseAddress,
                          let dst = dstBuf.baseAddress else { return }
                    for k in 0..<n {
                        if let rowIdx = idx[k] {
                            let value = src[rowIdx]
                            dst[k] = value
                            if case nil = value { gatheredNullCount += 1 }
                        } else {
                            dst[k] = nil
                            gatheredNullCount += 1
                        }
                    }
                }
            }
        }
        return TypedColumn<T>(name: targetName, values: result, nullCount: gatheredNullCount)
    }

    /// Fast path for joining key columns: gathers from self where leftIndices is non-nil, or rightColumn where rightIndices is non-nil.
    public func gatheredJoinKey(
        leftIndices: [Int?],
        rightColumn: any AnyColumn,
        rightIndices: [Int?],
        name: String
    ) -> any AnyColumn {
        guard let typedRight = rightColumn as? TypedColumn<T> else {
            var raw: [Any?] = []
            raw.reserveCapacity(leftIndices.count)
            for k in 0..<leftIndices.count {
                if let l = leftIndices[k] {
                    raw.append(self.value(at: l))
                } else if let r = rightIndices[k] {
                    raw.append(rightColumn.value(at: r))
                } else {
                    raw.append(nil)
                }
            }
            return makeColumn(name: name, dtype: self.dtype, rawValues: raw)
        }
        if let left = self as? TypedColumn<Double>, let right = typedRight as? TypedColumn<Double>,
           left.compactNumericStorage != nil || right.compactNumericStorage != nil {
            let output = CompactNumericColumn(count: leftIndices.count) { position in
                if let row = leftIndices[position] { return left[row] }
                if let row = rightIndices[position] { return right[row] }
                return nil
            }
            return TypedColumn<Double>(name: name, compactColumn: output)
        }
        let n = leftIndices.count
        var result = Array<T?>(repeating: nil, count: n)
        var gatheredNullCount = 0
        values.withUnsafeBufferPointer { leftBuf in
            typedRight.values.withUnsafeBufferPointer { rightBuf in
                leftIndices.withUnsafeBufferPointer { lIdxBuf in
                    rightIndices.withUnsafeBufferPointer { rIdxBuf in
                        result.withUnsafeMutableBufferPointer { dstBuf in
                            guard let lSrc = leftBuf.baseAddress,
                                  let rSrc = rightBuf.baseAddress,
                                  let lIdx = lIdxBuf.baseAddress,
                                  let rIdx = rIdxBuf.baseAddress,
                                  let dst = dstBuf.baseAddress else { return }
                            for k in 0..<n {
                                if let l = lIdx[k] {
                                    let val = lSrc[l]
                                    dst[k] = val
                                    if case nil = val { gatheredNullCount += 1 }
                                } else if let r = rIdx[k] {
                                    let val = rSrc[r]
                                    dst[k] = val
                                    if case nil = val { gatheredNullCount += 1 }
                                } else {
                                    dst[k] = nil
                                    gatheredNullCount += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return TypedColumn<T>(name: name, values: result, nullCount: gatheredNullCount)
    }

    /// Evaluates supported conditions on typed column values and returns matching row indices.
    /// - Parameter condition: Filter condition comparison operator and threshold.
    /// - Returns: Array of row indices matching the condition, or `nil` if unsupported.
    public func filteredIndices(matching condition: FilterCondition) -> [Int]? {
        switch condition {
        case .isNull:
            if _nullCount == 0 { return [] }
            if _nullCount == count { return Array(0..<count) }
        case .isNotNull:
            if _nullCount == 0 { return Array(0..<count) }
            if _nullCount == count { return [] }
        default: break
        }
        if let column = self as? TypedColumn<Double> {
            if let compact = column.compactNumericStorage {
                return filterIndicesFloating(values: CompactColumnValues(column: compact),
                                             nullCount: column.nullCount, condition: condition)
            }
            return filterIndicesFloating(values: column.values, nullCount: column.nullCount, condition: condition)
        }
        if let column = self as? TypedColumn<Int64> {
            return filterIndicesInteger(values: column.values, condition: condition)
        }
        if let column = self as? TypedColumn<Float> {
            return filterIndicesFloating(values: column.values, nullCount: column.nullCount, condition: condition)
        }
        if let column = self as? TypedColumn<Int32> {
            return filterIndicesInteger(values: column.values, condition: condition)
        }
        if let column = self as? TypedColumn<Int> {
            return filterIndicesInteger(values: column.values, condition: condition)
        }
        if let column = self as? TypedColumn<String> {
            return filterIndicesString(values: column.values, condition: condition)
        }
        return nil
    }

    /// Accesses raw value at the specified row index as `Any?`.
    /// - Parameter index: Row index to inspect.
    /// - Returns: Value at row index or `nil` if null or out of bounds.
    public func value(at index: Int) -> Any? {
        guard index >= 0 && index < count else { return nil }
        return self[index] as Any?
    }

    /// Converts numeric column values into an array of non-null `Double` values.
    /// - Returns: Array of `Double` values or `nil` if column is non-numeric.
    public func toDoubles() -> [Double]? {
        guard dtype.isNumeric else { return nil }
        return values.compactMap { $0?.doubleValue }
    }

    /// Converts column values into an array of string representations.
    /// - Returns: Array of string values with `"null"` for missing values.
    public func toStrings() -> [String] {
        if let dateCol = self as? TypedColumn<Date> {
            let hasAnyTime = dateCol.values.contains { ($0)?.hasTimeComponent == true }
            return dateCol.values.map { v in
                guard let v else { return "null" }
                return hasAnyTime ? v.formattedDateTimeString : v.formattedDateOrDateTimeString
            }
        }
        return values.map { v in
            guard let v else { return "null" }
            return "\(v)"
        }
    }

    /// Returns a new column instance with a renamed identifier.
    /// - Parameter newName: Target column name.
    /// - Returns: Renamed column instance.
    public func renamed(to newName: String) -> any AnyColumn {
        TypedColumn<T>(name: newName, storage: storage, nullCount: _nullCount)
    }

    /// Computes a stable row permutation sorted by column values, with nulls last.
    /// - Parameter ascending: Sort order direction (`true` for ascending, `false` for descending).
    /// - Returns: Array of row indices sorted by column values.
    public func sortedIndices(ascending: Bool) -> [Int] {
        if nullCount == count { return Array(0..<count) }
        // Specialize common Comparable element types without constraining SupportedType
        // (Bool is Hashable but not Comparable).
        if let column = self as? TypedColumn<Double> {
            if let compact = column.compactNumericStorage {
                return sortIndicesDouble(CompactColumnValues(column: compact),
                                         nullCount: column.nullCount, ascending: ascending)
            }
            return sortIndicesDouble(column.values, nullCount: column.nullCount, ascending: ascending)
        }
        if let column = self as? TypedColumn<Float> {
            return sortIndicesPrimitiveFast(column.values, nullCount: column.nullCount, ascending: ascending)
        }
        if let column = self as? TypedColumn<Int64> {
            return sortIndicesPrimitiveFast(column.values, nullCount: column.nullCount, ascending: ascending)
        }
        if let column = self as? TypedColumn<Int32> {
            return sortIndicesPrimitiveFast(column.values, nullCount: column.nullCount, ascending: ascending)
        }
        if let column = self as? TypedColumn<Int> {
            return sortIndicesPrimitiveFast(column.values, nullCount: column.nullCount, ascending: ascending)
        }
        var indices = Array(0..<count)
        let vals = values
        if let strings = vals as? [String?] {
            sortIndices(&indices, ascending: ascending) { strings[$0] }
            return indices
        }
        if let dates = vals as? [Date?] {
            sortIndices(&indices, ascending: ascending) { dates[$0] }
            return indices
        }
        if let bools = vals as? [Bool?] {
            sortIndices(&indices, ascending: ascending) { i -> Int? in
                bools[i].map { $0 ? 1 : 0 }
            }
            return indices
        }

        // Fallback: numeric promotion then string
        indices.sort { i, j in
            switch (vals[i], vals[j]) {
            case (nil, nil): return false
            case (nil, _):   return false
            case (_, nil):   return true
            case let (l?, r?):
                if let ld = l.doubleValue, let rd = r.doubleValue {
                    return ascending ? ld < rd : ld > rd
                }
                let ls = "\(l)", rs = "\(r)"
                return ascending ? ls < rs : ls > rs
            }
        }
        return indices
    }

    // MARK: – TypedColumn-specific operations

    /// Returns a new column by applying a transform to every element.
    /// - Parameters:
    ///   - transform: Transformation closure or mapping function.
    /// - Returns: A strongly-typed column containing the computed values.
    public func map<U: SupportedType>(_ transform: (T?) -> U?) -> TypedColumn<U> {
        TypedColumn<U>(name: name, values: values.map(transform))
    }

    /// Applies transform only to non-null elements; nil inputs are passed through as nil.
    /// - Parameters:
    ///   - transform: Transformation closure or mapping function.
    /// - Returns: A strongly-typed column containing the computed values.
    public func compactMap<U: SupportedType>(_ transform: (T) -> U?) -> TypedColumn<U> {
        TypedColumn<U>(name: name, values: values.map { $0.flatMap(transform) })
    }
    /// Lagged.
    /// - Returns: A `any AnyColumn` result.
    /// - Parameters:
    ///   - offset: Byte or element offset within the buffer.
    public func lagged(by offset: Int) -> any AnyColumn {
        var newValues = [T?](repeating: nil, count: count)
        if offset > 0 {
            if offset < count {
                for i in offset..<count {
                    newValues[i] = self[i - offset]
                }
            }
        } else if offset < 0 {
            let absOffset = abs(offset)
            if absOffset < count {
                for i in 0..<(count - absOffset) {
                    newValues[i] = self[i + absOffset]
                }
            }
        } else {
            newValues = values
        }
        return TypedColumn<T>(name: name, values: newValues)
    }

    /// Returns a new column with all null values removed.
    /// - Returns: A strongly-typed column containing the computed values.
    public func dropNulls() -> TypedColumn<T> {
        TypedColumn<T>(name: name, values: values.compactMap { $0 }.map { Optional($0) })
    }

    /// Returns a new column where null values are replaced by `value`.
    /// - Parameters:
    ///   - value: Scalar value to assign, check, or replace.
    /// - Returns: A strongly-typed column containing the computed values.
    public func fillNull(with value: T) -> TypedColumn<T> {
        TypedColumn<T>(name: name, values: values.map { $0 ?? value })
    }

    /// Returns non-null values as a plain array.
    public var nonNullValues: [T] { values.compactMap { $0 } }
}

private func sortIndicesDouble<Values: RandomAccessCollection>(
    _ values: Values, nullCount: Int, ascending: Bool
) -> [Int] where Values.Element == Double?, Values.Index == Int {
    let validCount = values.count - nullCount
    // Sparse columns do not amortize a full-row sort key buffer.
    if validCount < 1_024 || validCount < values.count / 20 {
        return sortIndicesPrimitiveFast(values, nullCount: nullCount, ascending: ascending)
    }
    var previous: Double?
    var direction = 0
    var requiresComparisonFallback = false
    // Probe monotonic order before allocating keys.
    let runLimit = max(8, validCount / 64)
    for (index, optional) in values.enumerated() {
        guard let value = optional else { continue }
        if value.isNaN {
            requiresComparisonFallback = true
            break
        }
        if let previous, value != previous {
            let nextDirection = value > previous ? 1 : -1
            if direction != 0 && direction != nextDirection {
                let resume = (nextRow: index + 1, previous: value, direction: nextDirection, runs: 2)
                if let prepared = prepareDoubleSortKeys(values, ascending: ascending,
                                                        resume: resume, runLimit: runLimit) {
                    return sortedDoubleRows(prepared, validCount: validCount)
                }
                requiresComparisonFallback = true
                break
            }
            direction = nextDirection
        }
        previous = value
    }
    if requiresComparisonFallback {
        var indices = Array(0..<values.count)
        sortIndices(&indices, ascending: ascending) { values[$0] }
        return indices
    }
    return monotonicIndicesDouble(values, nullCount: nullCount,
                                  reverse: direction != 0 && (direction > 0) != ascending)
}

private func monotonicIndicesDouble<Values: RandomAccessCollection>(
    _ values: Values, nullCount: Int, reverse: Bool
) -> [Int] where Values.Element == Double?, Values.Index == Int {
    if !reverse && nullCount == 0 { return Array(0..<values.count) }
    let validCount = values.count - nullCount
    return [Int](unsafeUninitializedCapacity: values.count) { buffer, initializedCount in
        var present = 0
        var missing = validCount
        for (index, value) in values.enumerated() {
            if value != nil {
                buffer[present] = index
                present += 1
            } else {
                buffer[missing] = index
                missing += 1
            }
        }
        initializedCount = values.count
        guard reverse else { return }
        var left = 0
        var right = validCount - 1
        while left < right {
            buffer.swapAt(left, right)
            left += 1
            right -= 1
        }
        // Reversing equal groups restores the input order of ties, including signed zero.
        var start = 0
        while start < validCount {
            var end = start + 1
            while end < validCount && values[buffer[start]] == values[buffer[end]] { end += 1 }
            left = start
            right = end - 1
            while left < right {
                buffer.swapAt(left, right)
                left += 1
                right -= 1
            }
            start = end
        }
    }
}

private struct DoubleSortKeys {
    let keys: [UInt64]
    let differingBits: UInt64
    let requiresRadix: Bool
}

private func orderedDoubleKey(_ value: Double, ascending: Bool) -> UInt64? {
    guard !value.isNaN else { return nil }
    let bits = value == 0 ? UInt64(0) : value.bitPattern
    let key = bits >> 63 == 0 ? bits ^ (UInt64(1) << 63) : ~bits
    return ascending ? key : ~key
}

private func prepareDoubleSortKeys<Values: RandomAccessCollection>(
    _ values: Values, ascending: Bool,
    resume: (nextRow: Int, previous: Double, direction: Int, runs: Int)?, runLimit: Int
) -> DoubleSortKeys? where Values.Element == Double?, Values.Index == Int {
    // Non-NaN keys in either direction exclude UInt64.max, reserved for missing rows.
    var keys = [UInt64](repeating: .max, count: values.count)
    var differingBits: UInt64 = 0
    var firstKey: UInt64?
    var requiresRadix = resume == nil
    var previous = resume?.previous ?? 0
    var direction = resume?.direction ?? 0
    var runs = resume?.runs ?? 1
    let nextRow = resume?.nextRow ?? values.count
    for (index, optional) in values.enumerated() {
        guard let value = optional else { continue }
        guard let key = orderedDoubleKey(value, ascending: ascending) else { return nil }
        keys[index] = key
        if let firstKey { differingBits |= key ^ firstKey } else { firstKey = key }
        if !requiresRadix && index >= nextRow {
            if value != previous {
                let nextDirection = value > previous ? 1 : -1
                if direction != nextDirection { runs += 1 }
                direction = nextDirection
                if runs > runLimit { requiresRadix = true }
            }
            previous = value
        }
    }
    return DoubleSortKeys(keys: keys, differingBits: differingBits, requiresRadix: requiresRadix)
}

private func sortedDoubleRows(_ prepared: DoubleSortKeys, validCount: Int) -> [Int] {
    var indices = [Int](unsafeUninitializedCapacity: prepared.keys.count) { buffer, initializedCount in
        var present = 0
        var missing = validCount
        for (index, key) in prepared.keys.enumerated() {
            if key == .max {
                buffer[missing] = index
                missing += 1
            } else {
                buffer[present] = index
                present += 1
            }
        }
        initializedCount = prepared.keys.count
    }
    if prepared.requiresRadix {
        radixDoubleRows(prepared.keys, indices: &indices, validCount: validCount,
                        differingBits: prepared.differingBits)
    } else {
        prepared.keys.withUnsafeBufferPointer { keys in
            indices.withUnsafeMutableBufferPointer { rows in
                var present = UnsafeMutableBufferPointer(rebasing: rows[..<validCount])
                present.sort { keys[$0] < keys[$1] }
            }
        }
    }
    return indices
}

private func radixDoubleRows(_ keys: [UInt64], indices: inout [Int],
                             validCount: Int, differingBits: UInt64) {
    var scratch = [Int](repeating: 0, count: validCount)
    var offsets = [Int](repeating: 0, count: 2_048)
    let count = validCount
    // Source indices originate in values.indices; each histogram partitions exactly count rows.
    // Keep all disjoint buffers borrowed until the final permutation is complete.
    let resultInScratch = keys.withUnsafeBufferPointer { keys in
        indices.withUnsafeMutableBufferPointer { original in
            scratch.withUnsafeMutableBufferPointer { temporary in
                offsets.withUnsafeMutableBufferPointer { offsets in
                    var source = original.baseAddress!
                    var destination = temporary.baseAddress!
                    let buckets = offsets.baseAddress!
                    let keys = keys.baseAddress!
                    var resultInScratch = false
                    for shift in stride(from: 0, to: 64, by: 11) where ((differingBits >> shift) & 2_047) != 0 {
                        buckets.update(repeating: 0, count: 2_048)
                        for position in 0..<count {
                            buckets[Int((keys[source[position]] >> shift) & 2_047)] += 1
                        }
                        var next = 0
                        for bucket in 0..<2_048 {
                            let size = buckets[bucket]
                            buckets[bucket] = next
                            next += size
                        }
                        for position in 0..<count {
                            let index = source[position]
                            let bucket = Int((keys[index] >> shift) & 2_047)
                            destination[buckets[bucket]] = index
                            buckets[bucket] += 1
                        }
                        swap(&source, &destination)
                        resultInScratch.toggle()
                    }
                    return resultInScratch
                }
            }
        }
    }
    if resultInScratch {
        if validCount == indices.count {
            swap(&indices, &scratch)
        } else {
            indices.withUnsafeMutableBufferPointer { rows in
                scratch.withUnsafeBufferPointer { sorted in
                    rows.baseAddress!.update(from: sorted.baseAddress!, count: validCount)
                }
            }
        }
    }
}

/// Sorts cached non-null keys once and appends missing rows in their original order.
private func sortIndicesPrimitiveFast<Values: RandomAccessCollection, T: Comparable>(
    _ vals: Values, nullCount: Int, ascending: Bool
) -> [Int] where Values.Element == T?, Values.Index == Int {
    var tagged: [(index: Int, value: T)] = []
    var missing: [Int] = []
    tagged.reserveCapacity(vals.count - nullCount)
    missing.reserveCapacity(nullCount)
    for (index, value) in vals.enumerated() {
        if let value {
            // NaN does not define a strict ordering. Preserve the existing comparison path.
            if value != value {
                var indices = Array(vals.indices)
                sortIndices(&indices, ascending: ascending) { vals[$0] }
                return indices
            }
            tagged.append((index, value))
        } else {
            missing.append(index)
        }
    }
    // Keep direction inside one comparator for the Swift 6.4 Release workaround.
    tagged.sort { ascending ? $0.value < $1.value : $0.value > $1.value }
    var indices = tagged.map { $0.index }
    indices.append(contentsOf: missing)
    return indices
}

/// Nulls-last index sort over optional Comparable keys.
private func sortIndices<C: Comparable>(_ indices: inout [Int], ascending: Bool, key: (Int) -> C?) {
    // Swift 6.4 -O can miscompile separate ascending/descending generic closures.
    // Keep direction in one closure to avoid that optimization defect.
    indices.sort { i, j in
        switch (key(i), key(j)) {
        case (nil, nil): return false
        case (nil, _):   return false
        case (_, nil):   return true
        case let (l?, r?): return ascending ? l < r : l > r
        }
    }
}

import Foundation
import Accelerate

// MARK: – Double column filter & vDSP vectorised reductions fast path

extension TypedColumn where T == Double {
    internal var compactNumericStorage: CompactNumericColumn? {
        guard case .dense(let values, let validity) = storage else { return nil }
        var result = CompactNumericColumn(values)
        result.validity = validity
        result.nullCount = _nullCount
        return result
    }

    internal init(name: String, compactColumn: CompactNumericColumn) {
        self.init(name: name, storage: .dense(compactColumn.values, validity: compactColumn.validity),
                  nullCount: compactColumn.nullCount)
    }

    /// Computes sample mean using Accelerate vDSP.
    /// - Returns: The computed arithmetic mean value.
    public func mean() -> Double {
        let nonNulls = nonNullValues
        guard !nonNulls.isEmpty else { return 0.0 }
        var result = 0.0
        vDSP_meanvD(nonNulls, 1, &result, vDSP_Length(nonNulls.count))
        return result
    }

    /// Computes origin-shifted, scale-normalized sample variance components to prevent
    /// catastrophic cancellation on large-offset inputs and overflow in intermediate products.
    private func scaledSampleSpreadStats() -> (scale: Double, normalizedVariance: Double)? {
        let nonNulls = nonNullValues
        guard nonNulls.allSatisfy(\.isFinite) else { return nil }
        let count = nonNulls.count
        guard count > 1 else { return (0.0, 0.0) }

        let origin = nonNulls[0]
        var shifted = [Double](repeating: 0.0, count: count)
        var maxAbsShifted = 0.0
        var shiftedOverflowed = false

        for i in 0..<count {
            let d = nonNulls[i] - origin
            if !d.isFinite {
                shiftedOverflowed = true
                break
            }
            shifted[i] = d
            let a = abs(d)
            if a > maxAbsShifted {
                maxAbsShifted = a
            }
        }

        let scale: Double
        let normalized: [Double]
        if !shiftedOverflowed {
            guard maxAbsShifted > 0.0 else { return (0.0, 0.0) }
            scale = maxAbsShifted
            normalized = shifted.map { $0 / scale }
        } else {
            var maxAbsValue = 0.0
            for x in nonNulls {
                let a = abs(x)
                if a > maxAbsValue {
                    maxAbsValue = a
                }
            }
            guard maxAbsValue > 0.0 else { return (0.0, 0.0) }
            scale = maxAbsValue
            let scaledOrigin = origin / scale
            normalized = nonNulls.map { ($0 / scale) - scaledOrigin }
        }

        let length = vDSP_Length(count)
        var meanVal = 0.0
        vDSP_meanvD(normalized, 1, &meanVal, length)

        let deviations = normalized.map { $0 - meanVal }
        var sumSq = 0.0
        vDSP_svesqD(deviations, 1, &sumSq, length)

        let normalizedVariance = max(0.0, sumSq / Double(count - 1))
        return (scale, normalizedVariance)
    }

    /// Computes sample variance with origin shifting and scale normalization to avoid
    /// catastrophic cancellation on large-offset data.
    /// - Returns: The calculated sample variance, or `.nan` if any non-null element is non-finite.
    public func variance() -> Double {
        guard let stats = scaledSampleSpreadStats() else { return .nan }
        guard stats.scale > 0.0 else { return 0.0 }
        return stats.scale * (stats.scale * stats.normalizedVariance)
    }

    /// Computes sample standard deviation directly from the scaled variance so representable
    /// standard deviations remain finite even when the variance itself would overflow.
    /// - Returns: The computed standard deviation, or `.nan` if any non-null element is non-finite.
    public func stdDev() -> Double {
        guard let stats = scaledSampleSpreadStats() else { return .nan }
        guard stats.scale > 0.0 else { return 0.0 }
        return stats.scale * sqrt(stats.normalizedVariance)
    }

    /// Indexed gather for Double columns, preserving missing values.
    /// - Parameters:
    ///   - indices: Array of row or column integer indices.
    /// - Returns: A strongly-typed column containing the computed values.
    public func vGather(at indices: [Int]) -> TypedColumn<Double> {
        if let compact = compactNumericStorage {
            return TypedColumn(name: name, compactColumn: compact.gathered(at: indices))
        }
        let n = indices.count
        guard n > 0 else { return TypedColumn<Double>(name: name, values: []) }

        var result = [Double?](repeating: nil, count: n)
        var gatheredNullCount = 0
        values.withUnsafeBufferPointer { srcBuf in
            indices.withUnsafeBufferPointer { idxBuf in
                result.withUnsafeMutableBufferPointer { dstBuf in
                    guard let src = srcBuf.baseAddress,
                          let idx = idxBuf.baseAddress,
                          let dst = dstBuf.baseAddress else { return }
                    for i in 0..<n {
                        let value = src[idx[i]]
                        dst[i] = value
                        if _nullCount > 0, case nil = value { gatheredNullCount += 1 }
                    }
                }
            }
        }
        return TypedColumn<Double>(name: name, values: result, nullCount: gatheredNullCount)
    }

    /// Builds a row mask for common numeric `FilterCondition`s without type erasure.
    /// Returns `nil` when the condition is not a numeric comparison handled here.
    func mask(matching condition: FilterCondition) -> [Bool]? {
        switch condition {
        case .isNull:
            return values.map { $0 == nil }
        case .isNotNull:
            return values.map { $0 != nil }
        case .greaterThan(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { ($0 ?? .nan) > thr }
        case .lessThan(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { ($0 ?? .nan) < thr }
        case .greaterThanOrEqual(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { ($0 ?? .nan) >= thr }
        case .lessThanOrEqual(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { ($0 ?? .nan) <= thr }
        case .equals(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { $0 == Optional(thr) }
        case .notEquals(let rhs):
            guard let thr = Self.asDouble(rhs) else { return nil }
            return values.map { $0.map { $0 != thr } ?? false }
        case .contains:
            return nil
        }
    }

    private static func asDouble(_ value: Any) -> Double? {
        switch value {
        case let x as Double: return x
        case let x as Float:  return Double(x)
        case let x as Int64:  return Double(x)
        case let x as Int32:  return Double(x)
        case let x as Int:    return Double(x)
        default: return nil
        }
    }
}

/// Canonical hashable representation for column and row deduplication.
/// Normalizes all NaN payloads to a single key and canonicalizes `-0.0` and `+0.0`.
internal enum CanonicalUniqueKey: Hashable {
    case float32(UInt32)
    case float64(UInt64)
    case hashable(AnyHashable)

    static func make(_ value: Any) -> CanonicalUniqueKey? {
        if let d = value as? Double {
            if d.isNaN { return .float64(Double.nan.bitPattern) }
            return .float64(d == 0.0 ? 0 : d.bitPattern)
        }
        if let f = value as? Float {
            if f.isNaN { return .float32(Float.nan.bitPattern) }
            return .float32(f == 0.0 ? 0 : f.bitPattern)
        }
        if let h = value as? AnyHashable {
            return .hashable(h)
        }
        return nil
    }
}

// MARK: – Typed filter indices

struct CompactColumnValues: RandomAccessCollection {
    let column: CompactNumericColumn
    var startIndex: Int { 0 }
    var endIndex: Int { column.values.count }
    subscript(index: Int) -> Double? { column[index] }
}

private func filterIndicesFloating<Values: RandomAccessCollection, T: BinaryFloatingPoint>(
    values: Values, nullCount: Int, condition: FilterCondition
) -> [Int]? where Values.Element == T?, Values.Index == Int {
    switch condition {
    case .isNull: return values.indices.filter { values[$0] == nil }
    case .isNotNull: return selectedIndices(values) { _ in true }
    default: break
    }
    guard let comparison = numericComparison(condition), let threshold = toDouble(comparison.1) else { return nil }
    var operation = comparison.0
    if let integer = toInt64(comparison.1), Int64(exactly: threshold) != integer {
        // No representable Double lies between this rounded threshold and the integer.
        let roundedBelow = Int64(exactly: threshold).map { $0 < integer } ?? false
        switch operation {
        case .equal: return []
        case .notEqual: return selectedIndices(values) { _ in true }
        case .less, .lessEqual: operation = roundedBelow ? .lessEqual : .less
        case .greater, .greaterEqual: operation = roundedBelow ? .greater : .greaterEqual
        }
    }
    // Fusing null checks with native floating comparisons can slow dense selections.
    if nullCount == 0, let nativeThreshold = T(exactly: threshold) {
        switch operation {
        case .equal: return selectedIndices(values) { $0 == nativeThreshold }
        case .notEqual: return selectedIndices(values) { $0 != nativeThreshold }
        case .less: return selectedIndices(values) { $0 < nativeThreshold }
        case .lessEqual: return selectedIndices(values) { $0 <= nativeThreshold }
        case .greater: return selectedIndices(values) { $0 > nativeThreshold }
        case .greaterEqual: return selectedIndices(values) { $0 >= nativeThreshold }
        }
    }
    switch operation {
    case .equal: return selectedIndices(values) { Double($0) == threshold }
    case .notEqual: return selectedIndices(values) { Double($0) != threshold }
    case .less: return selectedIndices(values) { Double($0) < threshold }
    case .lessEqual: return selectedIndices(values) { Double($0) <= threshold }
    case .greater: return selectedIndices(values) { Double($0) > threshold }
    case .greaterEqual: return selectedIndices(values) { Double($0) >= threshold }
    }
}

private enum NumericComparison {
    case equal, notEqual, less, lessEqual, greater, greaterEqual
}

private func numericComparison(_ condition: FilterCondition) -> (NumericComparison, any Sendable)? {
    switch condition {
    case .equals(let value): return (.equal, value)
    case .notEquals(let value): return (.notEqual, value)
    case .lessThan(let value): return (.less, value)
    case .lessThanOrEqual(let value): return (.lessEqual, value)
    case .greaterThan(let value): return (.greater, value)
    case .greaterThanOrEqual(let value): return (.greaterEqual, value)
    default: return nil
    }
}

private func selectedIndices<Values: Collection, T>(
    _ values: Values, where predicate: (T) -> Bool
) -> [Int] where Values.Element == T? {
    var result: [Int] = []
    result.reserveCapacity(values.count / 2)
    for (index, value) in values.enumerated() {
        if let value, predicate(value) { result.append(index) }
    }
    return result
}

private func filterIndicesInteger<T: FixedWidthInteger & SignedInteger>(values: [T?], condition: FilterCondition) -> [Int]? {
    switch condition {
    case .isNull: return values.indices.filter { values[$0] == nil }
    case .isNotNull: return selectedIndices(values) { _ in true }
    default: break
    }
    guard let comparison = numericComparison(condition) else { return nil }
    var operation = comparison.0
    let rhs = comparison.1

    let threshold: Int64
    if let integer = toInt64(rhs) {
        threshold = integer
    } else if let floating = toDouble(rhs) {
        // Classify once. Never round a column integer through Double or trap on a cast.
        guard let floor = Int64(exactly: floating.rounded(.down)) else {
            let matches: Bool
            if floating.isNaN {
                matches = operation == .notEqual
            } else if floating > 0 {
                matches = operation == .less || operation == .lessEqual || operation == .notEqual
            } else {
                matches = operation == .greater || operation == .greaterEqual || operation == .notEqual
            }
            return matches ? selectedIndices(values) { _ in true } : []
        }
        threshold = floor
        if floating != Double(floor) {
            // For fractional r: x < r iff x <= floor(r), x >= r iff x > floor(r).
            switch operation {
            case .equal: return []
            case .notEqual: return selectedIndices(values) { _ in true }
            case .less, .lessEqual: operation = .lessEqual
            case .greater, .greaterEqual: operation = .greater
            }
        }
    } else {
        return nil
    }

    switch operation {
    case .equal: return selectedIndices(values) { Int64($0) == threshold }
    case .notEqual: return selectedIndices(values) { Int64($0) != threshold }
    case .less: return selectedIndices(values) { Int64($0) < threshold }
    case .lessEqual: return selectedIndices(values) { Int64($0) <= threshold }
    case .greater: return selectedIndices(values) { Int64($0) > threshold }
    case .greaterEqual: return selectedIndices(values) { Int64($0) >= threshold }
    }
}

private func filterIndicesString(values: [String?], condition: FilterCondition) -> [Int]? {
    var res = [Int]()
    res.reserveCapacity(values.count / 2)
    switch condition {
    case .isNull:
        for (i, v) in values.enumerated() where v == nil { res.append(i) }
    case .isNotNull:
        for (i, v) in values.enumerated() where v != nil { res.append(i) }
    case .equals(let rhs):
        guard let str = rhs as? String else { return nil }
        for (i, v) in values.enumerated() { if let x = v, x == str { res.append(i) } }
    case .notEquals(let rhs):
        guard let str = rhs as? String else { return nil }
        for (i, v) in values.enumerated() { if let x = v, x != str { res.append(i) } }
    case .contains(let substring):
        for (i, v) in values.enumerated() { if let x = v, x.contains(substring) { res.append(i) } }
    default:
        return nil
    }
    return res
}

private func toDouble(_ v: Any) -> Double? {
    switch v {
    case let x as Double: return x
    case let x as Float:  return Double(x)
    case let x as Int64:  return Double(x)
    case let x as Int32:  return Double(x)
    case let x as Int:    return Double(x)
    default: return nil
    }
}

private func toInt64(_ v: Any) -> Int64? {
    switch v {
    case let x as Int64:  return x
    case let x as Int:    return Int64(x)
    case let x as Int32:  return Int64(x)
    default: return nil
    }
}

// MARK: – Equatable (for testing)
extension TypedColumn: Equatable where T: Equatable {
    /// A public declaration.
    public static func == (lhs: TypedColumn<T>, rhs: TypedColumn<T>) -> Bool {
        lhs.name == rhs.name && lhs.values == rhs.values
    }
}


private extension TypedColumn {
    func gatheredNumeric(at indices: [Int]) -> TypedColumn<T> {
        if _nullCount == 0 {
            return TypedColumn<T>(name: name, values: indices.map { self[$0] }, nullCount: 0)
        }
        var gatheredNullCount = 0
        let result = indices.map { index in
            let value = self[index]
            if case nil = value { gatheredNullCount += 1 }
            return value
        }
        return TypedColumn<T>(name: name, values: result, nullCount: gatheredNullCount)
    }
}

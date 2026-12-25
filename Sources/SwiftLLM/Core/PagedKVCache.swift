#if canImport(MLX)
import Foundation
import MLX
import SwiftDataFrame

/// A dynamic paged Key-Value attention cache allocator for high-throughput batch and stream inference.
///
/// `PagedKVCache` organizes Key-Value tensor storage into fixed-size physical memory pages (blocks),
/// reclaiming freed pages onto a free list to eliminate frequent buffer re-allocations and unbounded
/// memory growth in unified memory.
// SAFETY: All mutable page tables, free-list state, and sequence metadata are synchronized by lock (NSLock).
public final class PagedKVCache: @unchecked Sendable {
    /// Number of token slots per page block.
    public let pageSize: Int
    /// Dimensionality of each attention head.
    public let headDim: Int
    /// Number of attention heads.
    public let numHeads: Int
    /// Number of transformer layers.
    public let numLayers: Int

    private let lock = NSLock()
    private var physicalKeyPages: [[[MLXArray?]]] // [layer][pageIdx][slotIdx]
    private var physicalValuePages: [[[MLXArray?]]] // [layer][pageIdx][slotIdx]
    private var freePageIndices: [Int]
    private var _reusedPageCount: Int
    private var sequenceBlockTables: [Int: [Int]] // sequenceId -> [pageIdx]
    private var sequenceLayerLengths: [Int: [Int]] // sequenceId -> [layer -> length]

    /// Initializes a paged KV-cache allocator.
    ///
    /// - Parameters:
    ///   - pageSize: Number of tokens per page block (default: 16). Must be positive.
    ///   - numHeads: Number of attention heads. Must be positive.
    ///   - headDim: Dimension of each attention head. Must be positive.
    ///   - numLayers: Number of transformer layers. Must be positive.
    /// - Throws: `SwiftMLError.invalidParameter` if any dimension parameter is not positive.
    public init(
        pageSize: Int = 16,
        numHeads: Int = 4,
        headDim: Int = 32,
        numLayers: Int = 1
    ) throws {
        guard pageSize > 0 else {
            throw SwiftMLError.invalidParameter("PagedKVCache pageSize must be positive, got \(pageSize)")
        }
        guard numHeads > 0 else {
            throw SwiftMLError.invalidParameter("PagedKVCache numHeads must be positive, got \(numHeads)")
        }
        guard headDim > 0 else {
            throw SwiftMLError.invalidParameter("PagedKVCache headDim must be positive, got \(headDim)")
        }
        guard numLayers > 0 else {
            throw SwiftMLError.invalidParameter("PagedKVCache numLayers must be positive, got \(numLayers)")
        }
        let (slotElements, slotOverflow) = numHeads.multipliedReportingOverflow(by: headDim)
        guard !slotOverflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "PagedKVCache numHeads (\(numHeads)) * headDim (\(headDim)) overflows Int"
            )
        }
        let (_, pageOverflow) = slotElements.multipliedReportingOverflow(by: pageSize)
        guard !pageOverflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "PagedKVCache page element count (pageSize=\(pageSize), numHeads=\(numHeads), headDim=\(headDim)) overflows Int"
            )
        }

        self.pageSize = pageSize
        self.numHeads = numHeads
        self.headDim = headDim
        self.numLayers = numLayers

        self.physicalKeyPages = Array(repeating: [], count: numLayers)
        self.physicalValuePages = Array(repeating: [], count: numLayers)
        self.freePageIndices = []
        self._reusedPageCount = 0
        self.sequenceBlockTables = [:]
        self.sequenceLayerLengths = [:]
    }

    /// Appends single-step Key and Value tokens for a sequence and layer into the paged memory pool.
    ///
    /// - Parameters:
    ///   - sequenceId: Identifier of the sequence.
    ///   - layer: The layer index in `0..<numLayers`.
    ///   - key: New Key tensor of shape `[1, 1, numHeads, headDim]` or `[numHeads, headDim]`.
    ///   - value: New Value tensor of shape `[1, 1, numHeads, headDim]` or `[numHeads, headDim]`.
    /// - Throws: `SwiftMLError.invalidParameter` if `layer` is outside `0..<numLayers` or if
    ///   `key`/`value` element count does not equal `numHeads * headDim`.
    public func append(sequenceId: Int, layer: Int, key: MLXArray, value: MLXArray) throws {
        guard layer >= 0, layer < numLayers else {
            throw SwiftMLError.invalidParameter("PagedKVCache layer index \(layer) out of bounds for 0..<\(numLayers)")
        }
        let (expectedElements, overflow) = numHeads.multipliedReportingOverflow(by: headDim)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "PagedKVCache numHeads (\(numHeads)) * headDim (\(headDim)) overflows Int"
            )
        }
        guard key.size == expectedElements else {
            throw SwiftMLError.invalidParameter(
                "PagedKVCache key tensor element count \(key.size) does not match expected \(expectedElements) (numHeads=\(numHeads), headDim=\(headDim))"
            )
        }
        guard value.size == expectedElements else {
            throw SwiftMLError.invalidParameter(
                "PagedKVCache value tensor element count \(value.size) does not match expected \(expectedElements) (numHeads=\(numHeads), headDim=\(headDim))"
            )
        }

        lock.withLock {
            var lengths = sequenceLayerLengths[sequenceId] ?? Array(repeating: 0, count: numLayers)
            let currentLen = lengths[layer]
            var blockTable = sequenceBlockTables[sequenceId, default: []]

            let pageIndexInSeq = currentLen / pageSize
            let offsetInPage = currentLen % pageSize

            while pageIndexInSeq >= blockTable.count {
                let newPageIdx = allocatePageLocked()
                blockTable.append(newPageIdx)
            }
            sequenceBlockTables[sequenceId] = blockTable

            let physicalPageIdx = blockTable[pageIndexInSeq]
            let reshapedK = key.reshaped([numHeads, headDim])
            let reshapedV = value.reshaped([numHeads, headDim])

            physicalKeyPages[layer][physicalPageIdx][offsetInPage] = reshapedK
            physicalValuePages[layer][physicalPageIdx][offsetInPage] = reshapedV

            lengths[layer] = currentLen + 1
            sequenceLayerLengths[sequenceId] = lengths
        }
    }

    /// Retrieves concatenated Keys and Values for all past tokens of a sequence at a specified layer.
    ///
    /// - Parameters:
    ///   - sequenceId: Identifier of the sequence.
    ///   - layer: The layer index in `0..<numLayers`.
    /// - Returns: Accumulated (Keys, Values) of shape `[1, seqLen, numHeads, headDim]`.
    /// - Throws: `SwiftMLError.invalidParameter` if `layer` is outside `0..<numLayers`.
    public func getKeysAndValues(sequenceId: Int, layer: Int) throws -> (keys: MLXArray, values: MLXArray) {
        guard layer >= 0, layer < numLayers else {
            throw SwiftMLError.invalidParameter("PagedKVCache layer index \(layer) out of bounds for 0..<\(numLayers)")
        }

        return lock.withLock {
            let totalLen = sequenceLayerLengths[sequenceId]?[layer] ?? 0
            guard totalLen > 0 else {
                let empty = MLX.zeros([1, 0, numHeads, headDim])
                return (empty, empty)
            }

            guard let blockTable = sequenceBlockTables[sequenceId], !blockTable.isEmpty else {
                let empty = MLX.zeros([1, 0, numHeads, headDim])
                return (empty, empty)
            }

            var keySlots: [MLXArray] = []
            var valSlots: [MLXArray] = []
            keySlots.reserveCapacity(totalLen)
            valSlots.reserveCapacity(totalLen)

            var remaining = totalLen
            for physIdx in blockTable {
                let countInThisPage = min(remaining, pageSize)
                for slot in 0..<countInThisPage {
                    keySlots.append(physicalKeyPages[layer][physIdx][slot] ?? MLX.zeros([numHeads, headDim]))
                    valSlots.append(physicalValuePages[layer][physIdx][slot] ?? MLX.zeros([numHeads, headDim]))
                }
                remaining -= countInThisPage
                if remaining <= 0 { break }
            }

            let keys = MLX.stacked(keySlots, axis: 0).expandedDimensions(axis: 0)
            let vals = MLX.stacked(valSlots, axis: 0).expandedDimensions(axis: 0)
            return (keys, vals)
        }
    }

    /// Resets the memory allocation table for a sequence, releasing its tensor references
    /// and returning all owned physical pages to the free list for reuse.
    ///
    /// - Parameter sequenceId: Identifier of the sequence to free.
    public func reset(sequenceId: Int) {
        lock.withLock {
            if let pages = sequenceBlockTables.removeValue(forKey: sequenceId) {
                for pageIdx in pages {
                    for l in 0..<numLayers {
                        physicalKeyPages[l][pageIdx] = []
                        physicalValuePages[l][pageIdx] = []
                    }
                    freePageIndices.append(pageIdx)
                }
            }
            sequenceLayerLengths.removeValue(forKey: sequenceId)
        }
    }

    /// Releases all active sequences, physical page storage, and free-list entries.
    public func clear() {
        lock.withLock {
            for l in 0..<numLayers {
                physicalKeyPages[l].removeAll(keepingCapacity: false)
                physicalValuePages[l].removeAll(keepingCapacity: false)
            }
            freePageIndices.removeAll(keepingCapacity: false)
            sequenceBlockTables.removeAll(keepingCapacity: false)
            sequenceLayerLengths.removeAll(keepingCapacity: false)
        }
    }

    /// Total number of physical page slots in the pool (active plus free).
    ///
    /// Each physical page spans all ``numLayers`` transformer layers.
    public var allocatedPageCount: Int {
        lock.withLock {
            physicalKeyPages[0].count
        }
    }

    /// Number of reclaimed physical pages currently sitting in the free list awaiting reuse.
    public var freePageCount: Int {
        lock.withLock {
            freePageIndices.count
        }
    }

    /// Cumulative number of page allocations satisfied by reusing a reclaimed page from the free list.
    public var reusedPageCount: Int {
        lock.withLock {
            _reusedPageCount
        }
    }

    /// Number of sequences currently tracked in the cache.
    public var activeSequenceCount: Int {
        lock.withLock {
            sequenceBlockTables.count
        }
    }

    /// Total number of physical page blocks allocated across all layers.
    public var totalAllocatedPages: Int {
        lock.withLock {
            physicalKeyPages.reduce(0) { $0 + $1.count }
        }
    }

    /// Allocates a physical page across all layers, popping from the free list before growing the pool.
    /// Must be called while holding `lock`.
    private func allocatePageLocked() -> Int {
        if let reusedIdx = freePageIndices.popLast() {
            for l in 0..<numLayers {
                physicalKeyPages[l][reusedIdx] = Array(repeating: nil, count: pageSize)
                physicalValuePages[l][reusedIdx] = Array(repeating: nil, count: pageSize)
            }
            _reusedPageCount += 1
            return reusedIdx
        }

        let newPageIdx = physicalKeyPages[0].count
        for l in 0..<numLayers {
            physicalKeyPages[l].append(Array(repeating: nil, count: pageSize))
            physicalValuePages[l].append(Array(repeating: nil, count: pageSize))
        }
        return newPageIdx
    }
}
#endif

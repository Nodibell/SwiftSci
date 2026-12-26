import Foundation
import SwiftDataFrame
import SwiftPreprocessing

/// DBSCAN (Density-Based Spatial Clustering of Applications with Noise) clustering on CPU.
public actor DBSCAN {
    /// The eps.
    public let eps: Double
    /// The min samples.
    public let minSamples: Int
    /// The requested device.
    public let requestedDevice: ExecutionDevice
    
    /// The resolved device.
    public private(set) var resolvedDevice: ExecutionDevice?
    /// The labels.
    public private(set) var labels: [Int]?
    
    private struct PersistedState: Codable, Sendable {
        let formatVersion: Int
        let eps: Double
        let minSamples: Int
        let requestedDevice: ExecutionDevice
        let resolvedDevice: ExecutionDevice?
        let labels: [Int]
    }

    private init(persistedState state: PersistedState) throws {
        try ClusterPersistence.validateFormatVersion(state.formatVersion, modelName: "DBSCAN")
        guard state.eps.isFinite, state.eps > 0 else {
            throw ClusterError.invalidParameter("DBSCAN persisted eps must be positive and finite.")
        }
        guard state.minSamples >= 1 else {
            throw ClusterError.invalidParameter("DBSCAN persisted minSamples must be >= 1.")
        }
        guard !state.labels.isEmpty else {
            throw ClusterError.invalidParameter("DBSCAN persisted labels must not be empty.")
        }

        self.eps = state.eps
        self.minSamples = state.minSamples
        self.requestedDevice = state.requestedDevice
        self.resolvedDevice = state.resolvedDevice
        self.labels = state.labels
    }

    /// Creates a new instance.
    /// - Parameters:
    ///   - eps: The eps.
    ///   - minSamples: The min samples.
    ///   - device: The device.
    public init(eps: Double = 0.5, minSamples: Int = 5, device: ExecutionDevice = .cpu) {
        self.eps = eps
        self.minSamples = minSamples
        self.requestedDevice = device
    }
    
    /// Fits the DBSCAN model on the input dataset.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `ClusterError` if sample count is insufficient or cluster parameters are invalid.
    public func fit(features: [[Double]]) async throws {
        guard eps.isFinite, eps > 0 else {
            throw ClusterError.invalidParameter("DBSCAN eps must be positive and finite, got \(eps)")
        }
        guard minSamples >= 1 else {
            throw ClusterError.invalidParameter("DBSCAN minSamples must be >= 1, got \(minSamples)")
        }
        guard !features.isEmpty else {
            throw ClusterError.emptyInput
        }
        
        let numSamples = features.count
        let numFeatures = features[0].count
        guard numFeatures > 0 else {
            throw ClusterError.emptyInput
        }
        for row in features {
            guard row.count == numFeatures else {
                throw ClusterError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
            guard row.allSatisfy(\.isFinite) else {
                throw ClusterError.invalidParameter("DBSCAN features must be finite")
            }
        }
        
        if requestedDevice == .gpu {
            print("Warning: DBSCAN does not support GPU. Falling back to CPU execution.")
        }
        self.resolvedDevice = .cpu
        
        var labelsLocal = [Int](repeating: -1, count: numSamples) // -1 denotes noise/unassigned
        var visited = [Bool](repeating: false, count: numSamples)
        
        // Build KD-Tree for O(N log N) range neighborhood search
        let tree = KDTree(points: features)
        
        var currentClusterId = 0
        
        for i in 0..<numSamples {
            if visited[i] { continue }
            visited[i] = true
            
            let neighbors = tree.queryRadius(point: features[i], radius: eps)
            if neighbors.count < minSamples {
                labelsLocal[i] = -1 // Noise
            } else {
                labelsLocal[i] = currentClusterId
                
                var queue = neighbors
                var queueIdx = 0
                
                // Track items in queue to avoid infinite loops/duplicates
                var inQueue = Set(neighbors)
                
                while queueIdx < queue.count {
                    let currentPt = queue[queueIdx]
                    queueIdx += 1
                    
                    if !visited[currentPt] {
                        visited[currentPt] = true
                        let currentNeighbors = tree.queryRadius(point: features[currentPt], radius: eps)
                        if currentNeighbors.count >= minSamples {
                            for neighbor in currentNeighbors {
                                if !inQueue.contains(neighbor) {
                                    inQueue.insert(neighbor)
                                    queue.append(neighbor)
                                }
                            }
                        }
                    }
                    
                    if labelsLocal[currentPt] == -1 {
                        labelsLocal[currentPt] = currentClusterId
                    }
                }
                
                currentClusterId += 1
            }
        }
        
        self.labels = labelsLocal
    }
    
    /// Fits DBSCAN and returns the labels.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `ClusterError` if sample count is insufficient or cluster parameters are invalid.
    /// - Returns: Array of computed integer labels or indices.
    public func fitTransform(features: [[Double]]) async throws -> [Int] {
        try await fit(features: features)
        return labels ?? []
    }
}

extension DBSCAN: Fittable, Persistable {
    /// Fits DBSCAN on a 2D feature matrix (`Fittable` conformance).
    /// - Parameter input: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `ClusterError` if validation or clustering fails.
    public func fit(_ input: [[Double]]) async throws {
        try await fit(features: input)
    }

    /// Saves the DBSCAN configuration and fitted cluster `labels` to `url`.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ClusterError.fittingRequired` if unfitted, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        guard let labels else {
            throw ClusterError.fittingRequired
        }
        let state = PersistedState(
            formatVersion: ClusterPersistence.currentFormatVersion,
            eps: eps,
            minSamples: minSamples,
            requestedDevice: requestedDevice,
            resolvedDevice: resolvedDevice,
            labels: labels
        )
        try ClusterPersistence.save(state, to: url)
    }

    /// Loads a previously saved `DBSCAN` instance and its fitted cluster labels from `url`.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `DBSCAN` instance with preserved `labels`.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> DBSCAN {
        let state = try ClusterPersistence.load(PersistedState.self, from: url)
        return try DBSCAN(persistedState: state)
    }
}

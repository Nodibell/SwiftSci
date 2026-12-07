import Testing
import Foundation
@testable import SwiftCluster

@Suite("PCA Routing Tests")
struct PCARoutingTests {
    
    init() {
        if let url = Bundle.main.resourceURL?.appendingPathComponent("mlx-swift_Cmlx.bundle"),
           let bundle = Bundle(url: url) {
            _ = bundle.resourceURL
        }
        for bundle in Bundle.allBundles {
            if let url = bundle.resourceURL?.appendingPathComponent("mlx-swift_Cmlx.bundle"),
               let b = Bundle(url: url) {
                _ = b.resourceURL
            }
        }
    }
    
    @Test("PCA routing CPU vs GPU")
    func testPCARouting() async throws {
        let X: [[Double]] = [
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
            [4.0, 8.0],
            [5.0, 10.0]
        ]
        
        let pcaCPU = try PCA(nComponents: 1, device: .cpu)
        try await pcaCPU.fit(X)
        
        let pcaGPU = try PCA(nComponents: 1, device: .gpu)
        try await pcaGPU.fit(X)
        
        let devCPU = await pcaCPU.resolvedDevice
        let devGPU = await pcaGPU.resolvedDevice
        
        #expect(devCPU == .cpu)
        #expect(devGPU == gpuRoute)
        
        let meanCPU = await pcaCPU.mean
        let meanGPU = await pcaGPU.mean
        #expect(meanCPU != nil && meanGPU != nil)
        #expect(abs(meanCPU![0] - meanGPU![0]) < 1e-5)
        #expect(abs(meanCPU![1] - meanGPU![1]) < 1e-5)
        
        let compCPU = await pcaCPU.components
        let compGPU = await pcaGPU.components
        #expect(compCPU != nil && compGPU != nil)
        // Eigenvector sign can flip (arbitrary direction), so check absolute values
        #expect(abs(abs(compCPU![0][0]) - abs(compGPU![0][0])) < 1e-3)
        #expect(abs(abs(compCPU![0][1]) - abs(compGPU![0][1])) < 1e-3)
        
        let projCPU = try await pcaCPU.transform(X)
        let projGPU = try await pcaGPU.transform(X)
        #expect(abs(abs(projCPU[0][0]) - abs(projGPU[0][0])) < 1e-3)
    }

    /// Correlated data with decreasing variances, so the leading components are well separated.
    static func correlated(rows: Int, columns: Int, seed: UInt64) -> [[Double]] {
        var state = seed
        func next() -> Double { state = state &* 6364136223846793005 &+ 1442695040888963407; return Double(state >> 11) / Double(1 << 53) - 0.5 }
        let latent = 4
        let loadings = (0..<latent).map { _ in (0..<columns).map { _ in next() } }
        return (0..<rows).map { _ in
            let z = (0..<latent).map { Double(latent - $0) * 3 * next() }
            return (0..<columns).map { c in (0..<latent).reduce(0.01 * next() + 5) { $0 + z[$1] * loadings[$1][c] } }
        }
    }

    @Test("GPU PCA (covariance eigen-decomposition) matches the CPU fit", .enabled(if: gpuRoute == .gpu, "needs MLX"),
          arguments: [(3_000, 24), (20, 40)])
    func gpuMatchesCPU(rows: Int, columns: Int) async throws {
        let x = Self.correlated(rows: rows, columns: columns, seed: UInt64(rows * 31 + columns))
        let cpu = try PCA(nComponents: 3, device: .cpu), gpu = try PCA(nComponents: 3, device: .gpu)
        try await cpu.fit(x)
        try await gpu.fit(x)
        let cv = try #require(await cpu.explainedVariance), gv = try #require(await gpu.explainedVariance)
        for (a, b) in zip(cv, gv) { #expect(abs(a - b) <= 1e-3 * max(1, a)) }
        let cr = try #require(await cpu.explainedVarianceRatio), gr = try #require(await gpu.explainedVarianceRatio)
        for (a, b) in zip(cr, gr) { #expect(abs(a - b) < 1e-4) }
        let cc = try #require(await cpu.components), gc = try #require(await gpu.components)
        for (a, b) in zip(cc, gc) {
            // Same sign convention (svdFlip), so the vectors agree directly.
            #expect(zip(a, b).allSatisfy { abs($0 - $1) < 2e-3 })
        }
    }
}

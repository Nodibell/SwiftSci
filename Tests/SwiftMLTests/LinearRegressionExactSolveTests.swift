import Foundation
import Testing
import SwiftML

/// Audit A-085: `LinearRegression` solves well-posed problems exactly on every device; GPU gradient descent used to
/// stop short of the solution (prediction error 0.067 on this data, on a Mac and on an iPhone).
@Suite("LinearRegression solves exactly on every device (A-085)")
struct LinearRegressionExactSolveTests {
    static let features = (0..<2000).map { i -> [Double] in let t = Double(i) / 2000; return [t, 1 - t * t] }
    static let targets = features.map { 3 * $0[0] - 2 * $0[1] + 0.5 }

    @Test("Every requested device gives the OLS solution", arguments: [ExecutionDevice.cpu, .gpu, .auto])
    func exactOnEveryDevice(device: ExecutionDevice) async throws {
        let model = LinearRegression(device: device)
        try await model.fit(features: Self.features, targets: Self.targets)
        #expect(await model.solverUsed == .analyticalOLS)
        #expect(await model.resolvedDevice == .cpu)
        #expect(await model.fallbackReason == nil)
        let prediction = try await model.predict(features: [[0.25, 0.5]])
        #expect(abs(prediction[0] - (3 * 0.25 - 2 * 0.5 + 0.5)) < 1e-9)
    }

    @Test("Gradient descent remains the fallback when OLS is impossible")
    func gradientDescentFallback() async throws {
        let model = LinearRegression(device: .gpu)
        try await model.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [5.0, 11.0], learningRate: 0.01, epochs: 100)
        #expect(await model.solverUsed == .gradientDescent)
        #expect(await model.fallbackReason != nil)
        #if canImport(MLX)
        #expect(await model.resolvedDevice == .gpu)
        #else
        #expect(await model.resolvedDevice == .cpu)
        #endif
    }
}

import Testing
import Foundation
@testable import SwiftML

@Suite("LinearSVC Tests")
struct LinearSVCTests {

    @Test("LinearSVC CPU training and separable data classification")
    func testLinearSVCCPU() async throws {
        // Linearly separable data
        let features: [[Double]] = [
            [-2.0, -2.0],
            [-1.5, -1.0],
            [-1.0, -1.5],
            [1.0, 1.5],
            [1.5, 1.0],
            [2.0, 2.0]
        ]
        let targets: [Double] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

        let svc = LinearSVC(C: 1.0, device: .cpu)
        try await svc.fit(features: features, targets: targets, learningRate: 0.1, epochs: 200)

        let preds = try await svc.predict(features: features)
        #expect(preds == [0, 0, 0, 1, 1, 1])

        let dec = try await svc.decisionFunction(features: features)
        #expect(dec.count == 6)
        #expect(dec[0] < 0.0)
        #expect(dec[5] > 0.0)
    }

    @Test("LinearSVC Auto device routing on small shape uses CPU")
    func testLinearSVCAutoSmallShape() async throws {
        let features: [[Double]] = [
            [-1.0, -1.0],
            [1.0, 1.0]
        ]
        let targets: [Double] = [0.0, 1.0]

        let svc = LinearSVC(C: 1.0, device: .auto)
        try await svc.fit(features: features, targets: targets)

        let resolved = await svc.resolvedDevice
        #expect(resolved == .cpu)
    }

    @Test("LinearSVC input validation and error handling")
    func testLinearSVCValidation() async throws {
        let svc = LinearSVC(C: 1.0)
        await #expect(throws: (any Error).self) {
            try await svc.fit(features: [], targets: [])
        }
        await #expect(throws: (any Error).self) {
            try await svc.fit(features: [[1.0, 2.0]], targets: [1.0, 0.0])
        }
    }

    /// Regression: the CPU solver kept a fixed step of 0.1, which diverges once feature magnitudes reach about 10
    /// (curvature ~2·mean(x²)), leaving NaN weights that made `save(to:)` and `CalibratedClassifier` fail.
    @Test("LinearSVC CPU fit stays finite and persists on unscaled features")
    func unscaledFeaturesStayFinite() async throws {
        var features: [[Double]] = []
        var targets: [Double] = []
        for i in 0..<36 {
            let a = Double((i * 7 + 3) % 11), b = Double((i * 5 + 1) % 13), c = Double((i * 3 + 2) % 7)
            features.append([a, b, c])
            targets.append(a + b > 2 * c + 6 ? 1 : 0)
        }
        let svc = LinearSVC(C: 1.0, device: .cpu)
        try await svc.fit(features: features, targets: targets)
        let decision = try await svc.decisionFunction(features: features)
        #expect(decision.allSatisfy { $0.isFinite })
        let predictions = try await svc.predict(features: features)
        var accuracy = 0
        for (prediction, target) in zip(predictions, targets) where Double(prediction) == target { accuracy += 1 }
        #expect(accuracy >= 30, "accuracy \(accuracy)/36")
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("svc-\(UUID()).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await svc.save(to: url)
        let reloaded = try await LinearSVC.load(from: url).decisionFunction(features: features)
        #expect(reloaded == decision)

        let calibrated = CalibratedClassifier(baseEstimator: LinearSVC(C: 1.0, device: .cpu))
        try await calibrated.fit(features: features, targets: targets)
        let probabilities = try await calibrated.predictProbability(features: features)
        #expect(probabilities.joined().allSatisfy { $0.isFinite })
        try await calibrated.save(to: url)
    }

    @Test("LinearSVC CPU step is unchanged when the requested step is already stable")
    func stableStepUnchanged() {
        // Standardized-scale data: curvature ~4, so lr 0.1 (lr·L ≈ 0.4) is kept as is.
        let flat: [Double] = [-1, 1, 1, -1, 0.5, 0.5, -0.5, -0.5]
        let lambda = LinearSVC.largestGramEigenvalue(flat, rows: 4, columns: 2)
        #expect(lambda > 0.9 && lambda < 2.5)
        #expect(0.1 * (2 * lambda) < 2)
        #expect(LinearSVC.largestGramEigenvalue([0, 0], rows: 2, columns: 1) > 0)   // bias column only
    }
}

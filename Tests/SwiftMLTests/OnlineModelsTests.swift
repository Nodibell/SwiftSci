import Foundation
import Testing
@testable import SwiftML
import SwiftDataFrame

@Suite("OnlineModelsTests")
struct OnlineModelsTests {
    private static func approx(_ a: Double, _ b: Double, tol: Double = 1e-12) -> Bool {
        abs(a - b) <= tol
    }

    @Test("RecursiveLeastSquares converges, adapts under forgetting factor, and rolls back on bad input")
    func rlsConvergenceDriftAndRollback() throws {
        var rls = try RecursiveLeastSquares(forgettingFactor: 0.99, regularization: 0.1)
        for i in 0..<80 {
            let x1 = Double(i % 13) - 6.0
            let x2 = sin(Double(i) * 0.4) * 3.0
            let y = 2.5 * x1 - 1.2 * x2 + 4.0
            try rls.update(OnlineRegressionObservation(features: [x1, x2], target: y))
        }
        #expect(rls.observationCount == 80)
        #expect(Self.approx(rls.weights[0], 2.5, tol: 1e-2))
        #expect(Self.approx(rls.weights[1], -1.2, tol: 1e-2))
        #expect(Self.approx(rls.bias, 4.0, tol: 1e-2))
        let pred = try rls.predict([2.0, 1.0])
        #expect(Self.approx(pred, 2.5 * 2.0 - 1.2 * 1.0 + 4.0, tol: 1e-2))

        // Transactional rollback on NaN / Inf / dimension mismatch
        let snapshot = rls
        #expect(throws: SwiftMLError.self) {
            try rls.update(OnlineRegressionObservation(features: [.nan, 1.0], target: 2.0))
        }
        #expect(throws: SwiftMLError.self) {
            try rls.update(OnlineRegressionObservation(features: [1.0, 1.0], target: .infinity))
        }
        #expect(throws: SwiftMLError.dimensionMismatch(expected: 2, got: 3)) {
            try rls.update(OnlineRegressionObservation(features: [1.0, 2.0, 3.0], target: 1.0))
        }
        #expect(rls == snapshot)

        // Faster forgetting adapts more quickly to concept drift than lambda = 1.0
        var slow = try RecursiveLeastSquares(forgettingFactor: 1.0, regularization: 1.0)
        var fast = try RecursiveLeastSquares(forgettingFactor: 0.9, regularization: 1.0)
        for i in 0..<80 {
            let x = Double(i % 7) + 1.0
            let y = i < 50 ? 2.0 * x + 1.0 : -3.0 * x + 5.0
            let obs = OnlineRegressionObservation(features: [x], target: y)
            try slow.update(obs)
            try fast.update(obs)
        }
        let targetAfterDrift = -3.0 * 4.0 + 5.0
        let fastErr = abs(try fast.predict([4.0]) - targetAfterDrift)
        let slowErr = abs(try slow.predict([4.0]) - targetAfterDrift)
        #expect(fastErr < slowErr)
    }

    @Test("RecursiveLeastSquares keeps covariance bounded under collinearity and unexcited features")
    func rlsBoundedCovarianceUnderCollinearityAndUnexcitedFeatures() throws {
        // Reproduces real-world iPhone gameplay regression: 6 collinear features (intercept + 3 one-hot lanes)
        // at forgettingFactor = 0.84, regularization = 0.4 previously blew past covarianceCap = 1e12 at tick 162.
        let lambda = 0.84
        let reg = 0.4
        var rls = try RecursiveLeastSquares(forgettingFactor: lambda, regularization: reg, fitIntercept: false)

        var xs: [[Double]] = []
        var ys: [Double] = []
        for t in 1...1000 {
            let lane = (t / 12) % 3
            let prev = ((t - 1) / 12) % 3
            let prev2 = ((t - 2) / 12) % 3
            let vel = lane != prev ? 0.2 : 0.0
            let x = [
                1.0,
                prev == 0 ? 1.0 : 0.0,
                prev == 1 ? 1.0 : 0.0,
                prev == 2 ? 1.0 : 0.0,
                prev == prev2 ? 1.0 : -1.0,
                vel
            ]
            let y = lane == 0 ? 1.0 : 0.0
            try rls.update(OnlineRegressionObservation(features: x, target: y))
            if t <= 60 {
                xs.append(x)
                ys.append(y)
            }
            if t == 60 {
                // Verify exact equivalence against batch discounted ridge regression on the 60-step prefix.
                let d = 6
                var rMat = [[Double]](repeating: [Double](repeating: 0.0, count: d), count: d)
                var rhs = [Double](repeating: 0.0, count: d)
                for i in 0..<d { rMat[i][i] = reg }
                for k in 0..<xs.count {
                    let wt = pow(lambda, Double(xs.count - 1 - k))
                    for i in 0..<d {
                        rhs[i] += wt * xs[k][i] * ys[k]
                        for j in 0..<d { rMat[i][j] += wt * xs[k][i] * xs[k][j] }
                    }
                }
                // Check normal equations: R * w == rhs
                for i in 0..<d {
                    var lhs = 0.0
                    for j in 0..<d { lhs += rMat[i][j] * rls.weights[j] }
                    #expect(Self.approx(lhs, rhs[i], tol: 1e-10))
                }
            }
        }
        #expect(rls.observationCount == 1000)
        let bound = (1.0 / reg) + 1e-6
        for row in rls.covarianceMatrix {
            for val in row {
                #expect(val.isFinite && abs(val) <= bound)
            }
        }

        // Unexcited zero feature (e.g. player camping still with vel == 0)
        var idle = try RecursiveLeastSquares(forgettingFactor: 0.85, regularization: 1.0, fitIntercept: true)
        for _ in 0..<1000 {
            try idle.update(OnlineRegressionObservation(features: [0.2, 0.0], target: 0.2))
        }
        #expect(idle.observationCount == 1000)
        for row in idle.covarianceMatrix {
            for val in row {
                #expect(val.isFinite && abs(val) <= 1.0 + 1e-6)
            }
        }
    }

    @Test("RecursiveLeastSquares enforces restart equivalence and rejects asymmetric/indefinite covariance")
    func rlsPersistenceAndAdversarialLoad() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-rls-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stream = (0..<40).map { i in
            let x1 = Double(i) * 0.25 - 4.0
            let x2 = cos(Double(i) * 0.3) * 2.0
            return OnlineRegressionObservation(features: [x1, x2], target: 1.5 * x1 + 0.8 * x2 - 2.0)
        }

        var continuous = try RecursiveLeastSquares(forgettingFactor: 0.98)
        try continuous.update(contentsOf: stream)

        var split = try RecursiveLeastSquares(forgettingFactor: 0.98)
        try split.update(contentsOf: stream[0..<18])
        let url = tempDir.appendingPathComponent("rls.json")
        try await split.save(to: url)

        var restored = try await RecursiveLeastSquares.load(from: url)
        try restored.update(contentsOf: stream[18..<40])
        #expect(restored.observationCount == continuous.observationCount)
        #expect(Self.approx(restored.bias, continuous.bias, tol: 1e-12))
        for j in 0..<2 {
            #expect(Self.approx(restored.weights[j], continuous.weights[j], tol: 1e-12))
        }

        // Indefinite matrix with positive diagonals: [[1, 2], [2, 1]] (det = -3 < 0)
        let badSPDURL = tempDir.appendingPathComponent("bad_spd.json")
        let badSPDJSON = """
        {"featureCount":1,"modelKind":"recursive_least_squares_v1","observationCount":3,"payload":{"bias":0.0,"covariance":[1.0,2.0,2.0,1.0],"covarianceCap":1000000000000.0,"covarianceFloor":1e-12,"fitIntercept":true,"forgettingFactor":0.99,"regularization":1.0,"weights":[1.0]},"schemaVersion":1}
        """
        try Data(badSPDJSON.utf8).write(to: badSPDURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await RecursiveLeastSquares.load(from: badSPDURL)
        }

        // Asymmetric covariance matrix
        let badSymURL = tempDir.appendingPathComponent("bad_sym.json")
        let badSymJSON = """
        {"featureCount":1,"modelKind":"recursive_least_squares_v1","observationCount":3,"payload":{"bias":0.0,"covariance":[2.0,0.5,0.0,2.0],"covarianceCap":1000000000000.0,"covarianceFloor":1e-12,"fitIntercept":true,"forgettingFactor":0.99,"regularization":1.0,"weights":[1.0]},"schemaVersion":1}
        """
        try Data(badSymJSON.utf8).write(to: badSymURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await RecursiveLeastSquares.load(from: badSymURL)
        }
    }

    @Test("OnlineLinearModel supports SGD, Huber, Logistic, PA-I/II, extreme logits, and restart equivalence")
    func onlineLinearModelModesAndPersistence() async throws {
        // Branch-safe sigmoid on extreme logits
        #expect(OnlineLinearModel.stableSigmoid(1000.0) == 1.0)
        #expect(OnlineLinearModel.stableSigmoid(-1000.0) == 0.0)

        // Logistic binary classification (> 90%)
        var logModel = try OnlineLinearModel(
            loss: .logistic,
            updateRule: .sgd,
            learningRate: .inverseScaling(eta0: 0.5, power: 0.2),
            l2Regularization: 1e-4
        )
        for i in 0..<240 {
            let x1 = i % 2 == 0 ? 2.0 + Double(i % 5) * 0.1 : -2.0 - Double(i % 5) * 0.1
            let x2 = sin(Double(i) * 0.3)
            let label = i % 2 == 0 ? 1 : 0
            try logModel.update(OnlineClassificationObservation(features: [x1, x2], label: label))
        }
        var correct = 0
        for i in 0..<40 {
            let x1 = i % 2 == 0 ? 2.2 : -2.2
            let label = i % 2 == 0 ? 1 : 0
            if try logModel.predictClass([x1, 0.2]) == label { correct += 1 }
        }
        #expect(Double(correct) / 40.0 >= 0.9)

        // PA-I & PA-II hinge classification
        var pa1 = try OnlineLinearModel(loss: .hinge, updateRule: .passiveAggressiveI(aggressiveness: 1.0))
        var pa2 = try OnlineLinearModel(loss: .hinge, updateRule: .passiveAggressiveII(aggressiveness: 1.0))
        for i in 0..<60 {
            let x = i % 2 == 0 ? 2.5 : -2.5
            let label = i % 2 == 0 ? 1 : 0
            try pa1.update(OnlineClassificationObservation(features: [x], label: label))
            try pa2.update(OnlineClassificationObservation(features: [x], label: label))
        }
        #expect(try pa1.predictClass([2.0]) == 1)
        #expect(try pa1.predictClass([-2.0]) == 0)
        #expect(try pa2.predictClass([2.0]) == 1)
        #expect(try pa2.predictClass([-2.0]) == 0)

        // Huber regression + restart equivalence
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-ol-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let regStream = (0..<50).map { i in
            let x = Double(i % 9) - 4.0
            return OnlineRegressionObservation(features: [x], target: 3.0 * x - 1.0)
        }
        var cont = try OnlineLinearModel(loss: .huber(delta: 1.5), learningRate: .constant(0.05))
        try cont.update(contentsOf: regStream)

        var split = try OnlineLinearModel(loss: .huber(delta: 1.5), learningRate: .constant(0.05))
        try split.update(contentsOf: regStream[0..<20])
        let url = tempDir.appendingPathComponent("ol.json")
        try await split.save(to: url)
        var restored = try await OnlineLinearModel.load(from: url)
        try restored.update(contentsOf: regStream[20..<50])
        #expect(restored == cont)

        // Non-finite rollback
        #expect(throws: SwiftMLError.self) {
            try restored.update(OnlineRegressionObservation(features: [.nan], target: 1.0))
        }
        #expect(restored == cont)
    }

    @Test("HoeffdingTreeClassifier splits, respects bounds, roundtrips, and rejects cyclic FlatTreeNode")
    func hoeffdingTreeSplitAndAdversarialLoad() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-ht-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var stream: [OnlineClassificationObservation] = []
        stream.reserveCapacity(400)
        for i in 0..<400 {
            let cls = i % 2
            let x0 = cls == 0 ? -3.0 + Double(i % 7) * 0.15 : 3.0 + Double(i % 7) * 0.15
            let x1 = sin(Double(i) * 0.5)
            stream.append(OnlineClassificationObservation(features: [x0, x1], label: cls))
        }

        var tree = try HoeffdingTreeClassifier(
            delta: 1e-3,
            tieThreshold: 0.05,
            gracePeriod: 30,
            maxDepth: 4,
            maxNodes: 31,
            criterion: .gini
        )
        try tree.update(contentsOf: stream)
        #expect(tree.nodeCount > 1)
        #expect(tree.nodeCount <= 31)
        #expect(tree.maxObservedDepth <= 4)

        var correct = 0
        for obs in stream.suffix(80) {
            if try tree.predict(obs.features) == obs.label { correct += 1 }
        }
        #expect(Double(correct) / 80.0 >= 0.9)
        let probs = try tree.predictProba([3.2, 0.0])
        #expect(abs(probs.values.reduce(0.0, +) - 1.0) <= 1e-12)

        // Exact restart equivalence
        var split = try HoeffdingTreeClassifier(
            delta: 1e-3, tieThreshold: 0.05, gracePeriod: 30, maxDepth: 4, maxNodes: 31, criterion: .gini
        )
        try split.update(contentsOf: stream[0..<120])
        let url = tempDir.appendingPathComponent("ht.json")
        try await split.save(to: url)
        var restored = try await HoeffdingTreeClassifier.load(from: url)
        try restored.update(contentsOf: stream[120..<400])
        #expect(restored.observationCount == tree.observationCount)
        #expect(restored.nodeCount == tree.nodeCount)
        #expect(try restored.predict([3.1, 0.0]) == tree.predict([3.1, 0.0]))
        #expect(try restored.predict([-3.1, 0.0]) == tree.predict([-3.1, 0.0]))

        // Adversarial cyclic FlatTreeNode (leftChild == 0 <= index 0) rejected by validateFlatTree
        let cyclicURL = tempDir.appendingPathComponent("ht_cyclic.json")
        let cyclicJSON = """
        {"featureCount":2,"modelKind":"hoeffding_tree_classifier_v1","observationCount":1,"payload":{"classes":[0],"criterion":{"rawValue":"gini"},"delta":0.001,"flatNodes":[{"featureIndex":0,"impurityGain":0.5,"isLeaf":false,"leftChild":0,"rightChild":0,"threshold":0.0,"value":0.0}],"gracePeriod":10,"leafIndices":[0],"leaves":[{"classCounts":{"0":1},"depth":0,"featureStats":[{},{}],"samplesSinceLastSplitCheck":1,"totalSamples":1}],"maxDepth":4,"maxNodes":16,"splitCandidates":10,"tieThreshold":0.05},"schemaVersion":1}
        """
        try Data(cyclicJSON.utf8).write(to: cyclicURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await HoeffdingTreeClassifier.load(from: cyclicURL)
        }
    }
}

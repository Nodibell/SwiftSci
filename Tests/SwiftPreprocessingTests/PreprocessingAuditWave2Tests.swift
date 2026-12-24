import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftPreprocessing

@Suite("SwiftPreprocessing Wave 2 Audit Regression Tests (PP-1..PP-4)")
struct PreprocessingAuditWave2Tests {

    @Test("PP-1: StandardScaler rejects NaN/Inf consistently across [[Double]] and PreparedNumericBatch")
    func testPP1StandardScalerNaNHandling() throws {
        var scaler = StandardScaler()
        #expect(throws: SwiftMLError.self) {
            try scaler.fit([[1.0], [.nan], [3.0]])
        }
        #expect(throws: SwiftMLError.self) {
            try scaler.fit([[1.0], [.infinity], [3.0]])
        }
        #expect(throws: SwiftMLError.self) {
            try scaler.fit([[1.0], [-.infinity], [3.0]])
        }

        let badBatch = try PreparedNumericBatch(columnNames: ["x"], columns: [[1.0, .nan, .infinity, -.infinity, 3.0]])
        var batchScaler = StandardScaler()
        #expect(throws: SwiftMLError.self) {
            try batchScaler.fit(badBatch)
        }

        try scaler.fit([[1.0], [2.0], [3.0]])
        try batchScaler.fit(try PreparedNumericBatch(columnNames: ["x"], columns: [[1.0, 2.0, 3.0]]))
        #expect(throws: SwiftMLError.self) {
            _ = try scaler.transform([[.nan]])
        }
        #expect(throws: SwiftMLError.self) {
            _ = try batchScaler.transform(badBatch)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try batchScaler.transform(consuming: badBatch)
        }
    }

    @Test("PP-2: RobustScaler validates quantileRange and handles NaN rows without crashing sort")
    func testPP2RobustScalerValidationAndNaN() throws {
        var bad = RobustScaler(quantileRange: (-10.0, 110.0))
        #expect(throws: SwiftMLError.self) {
            try bad.fit([[1.0], [2.0], [3.0]])
        }

        var good = RobustScaler()
        try good.fit([[1.0], [.nan], [3.0], [5.0]])
        let scaled = try good.transform([[3.0]])
        #expect(scaled[0][0].isFinite)
        #expect(abs(scaled[0][0] - 0.0) < 1e-12)
    }

    @Test("PP-3: withRollingMean and withRollingStd reject non-positive window sizes")
    func testPP3RollingWindowValidation() throws {
        let df = try DataFrame(columns: [TypedColumn<Double>(name: "x", values: [1.0, 2.0, 3.0])])
        #expect(throws: SwiftMLError.self) {
            _ = try df.withRollingMean(column: "x", window: 0)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try df.withRollingStd(column: "x", window: -3)
        }
    }

    @Test("PP-4: Seeded stratified trainTestSplit and ImbalancedLearning resamplers are deterministic and handle UInt64.max")
    func testPP4DeterministicSeededResampling() throws {
        let df = try DataFrame(columns: [
            TypedColumn<Double>(name: "x", values: [1, 2, 3, 4, 5, 6, 7, 8]),
            TypedColumn<String>(name: "y", values: ["a", "a", "a", "a", "b", "b", "b", "b"]),
        ])
        let s1 = try df.trainTestSplit(testSize: 0.25, stratifyColumn: "y", seed: 123)
        let s2 = try df.trainTestSplit(testSize: 0.25, stratifyColumn: "y", seed: 123)
        #expect(s1.train.rowCount == s2.train.rowCount)
        #expect(s1.test.rowCount == s2.test.rowCount)

        let features: [[Double]] = [[0, 0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [10, 10], [10.1, 10.1]]
        let targets: [Double] = [0, 0, 0, 0, 1, 1]
        let smote = SMOTE(kNeighbors: 1, seed: UInt64.max)
        let r1 = try smote.fitResample(features: features, targets: targets)
        let r2 = try smote.fitResample(features: features, targets: targets)
        #expect(r1.features == r2.features)
        #expect(r1.targets == r2.targets)

        let under = RandomUndersampler(seed: UInt64.max)
        let u1 = try under.fitResample(features: features, targets: targets)
        let u2 = try under.fitResample(features: features, targets: targets)
        #expect(u1.features == u2.features)
    }

    @Test("TrainTestSplit edge cases: totalCount == 1 and single-sample stratified classes")
    func testTrainTestSplitEdgeCases() throws {
        // totalCount == 1: all-or-nothing based on testSize >= 0.5
        let singleTrain = try trainTestSplit([[1.0]], [0.0], testSize: 0.25, seed: 7)
        #expect(singleTrain.trainFeatures.count == 1 && singleTrain.testFeatures.isEmpty)

        let singleTest = try trainTestSplit([[1.0]], [0.0], testSize: 0.5, seed: 7)
        #expect(singleTest.trainFeatures.isEmpty && singleTest.testFeatures.count == 1)

        // Single-sample stratified classes: preserves non-empty train and test when totalCount >= 2
        let stratSplit = try trainTestSplit(
            [[1.0], [2.0], [3.0], [4.0]],
            [0.0, 0.0, 0.0, 1.0],
            testSize: 0.25,
            stratify: [0.0, 0.0, 0.0, 1.0],
            seed: 42
        )
        #expect(!stratSplit.trainFeatures.isEmpty && !stratSplit.testFeatures.isEmpty)
        #expect(stratSplit.trainFeatures.count + stratSplit.testFeatures.count == 4)

        // DataFrame single-row and single-sample-class stratified split
        let oneRowDF = try DataFrame(columns: [TypedColumn<Double>(name: "x", values: [1.0])])
        let dfSplitTrain = try oneRowDF.trainTestSplit(testSize: 0.25, seed: 7)
        #expect(dfSplitTrain.train.rowCount == 1 && dfSplitTrain.test.rowCount == 0)
        let dfSplitTest = try oneRowDF.trainTestSplit(testSize: 0.5, seed: 7)
        #expect(dfSplitTest.train.rowCount == 0 && dfSplitTest.test.rowCount == 1)
    }
}

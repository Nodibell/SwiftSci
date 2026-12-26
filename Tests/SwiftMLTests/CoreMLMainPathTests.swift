#if canImport(CoreML)
import CoreML
#endif
import Foundation
import Testing
@testable import SwiftML

@Suite("Core ML Main Path Export & Compilation Parity Tests")
struct CoreMLMainPathTests {

    #if canImport(CoreML)
    private func compileModelData(_ data: Data) async throws -> (model: MLModel, compiledURL: URL) {
        let fm = FileManager.default
        let tempURL = fm.temporaryDirectory.appendingPathComponent("SwiftSciMainPath-\(UUID().uuidString).mlmodel")
        defer { try? fm.removeItem(at: tempURL) }
        try data.write(to: tempURL)
        let compiledURL = try await MLModel.compileModel(at: tempURL)
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiledURL, configuration: config)
        return (model, compiledURL)
    }

    private func makeFeatureProvider(names: [String], values: [Double]) throws -> MLDictionaryFeatureProvider {
        let dict = Dictionary(uniqueKeysWithValues: zip(names, values.map { NSNumber(value: $0) }))
        return try MLDictionaryFeatureProvider(dictionary: dict)
    }

    // MARK: - LinearSVC

    @Test("LinearSVC Core ML export matches SwiftSci predictions and probabilities")
    func testLinearSVCCoreMLParity() async throws {
        let unfitted = LinearSVC()
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await unfitted.exportCoreML(featureNames: ["f0", "f1"])
        }

        let X: [[Double]] = [
            [-2.5, -1.0], [-2.0, -0.5], [-1.5, -1.2], [-1.0, -0.3],
            [2.0, 1.5], [2.5, 1.0], [1.8, 2.2], [3.0, 0.8]
        ]
        let y: [Double] = [0, 0, 0, 0, 1, 1, 1, 1]

        let svc = LinearSVC(C: 1.0, device: .cpu)
        try await svc.fit(features: X, targets: y, learningRate: 0.1, epochs: 400)

        let featureNames = ["x0", "x1"]
        await #expect(throws: SwiftMLError.self) {
            _ = try await svc.exportCoreML(featureNames: ["only_one"])
        }

        let data = try await svc.exportCoreML(featureNames: featureNames, outputName: "label")
        let (mlModel, compiledURL) = try await compileModelData(data)
        defer { try? FileManager.default.removeItem(at: compiledURL) }

        let testX: [[Double]] = [
            [-3.0, -2.0], [-1.2, -0.4], [-0.8, -1.5],
            [0.9, 1.2], [2.2, 1.8], [4.0, 2.5]
        ]
        let expectedLabels = try await svc.predict(features: testX)
        let expectedProbs = try await svc.predictProbability(features: testX)

        for (i, row) in testX.enumerated() {
            let output = try await mlModel.prediction(from: try makeFeatureProvider(names: featureNames, values: row))
            let predictedLabel = output.featureValue(for: "label")?.int64Value
            #expect(predictedLabel == Int64(expectedLabels[i]), "Label mismatch at row \(i)")

            let probDict = output.featureValue(for: "classProbability")?.dictionaryValue ?? [:]
            let p0 = probDict[NSNumber(value: Int64(0))]?.doubleValue ?? .nan
            let p1 = probDict[NSNumber(value: Int64(1))]?.doubleValue ?? .nan
            #expect(abs(p0 - expectedProbs[i][0]) < 1e-6, "P(0) mismatch at row \(i)")
            #expect(abs(p1 - expectedProbs[i][1]) < 1e-6, "P(1) mismatch at row \(i)")
        }
    }

    // MARK: - HistGradientBoostingRegressor

    @Test("HistGradientBoostingRegressor Core ML export matches SwiftSci predictions")
    func testHistGradientBoostingRegressorCoreMLParity() async throws {
        let unfitted = try HistGradientBoostingRegressor(nEstimators: 10, maxDepth: 3, minSamplesLeaf: 1)
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await unfitted.exportCoreML(featureNames: ["f0", "f1"])
        }

        var trainX: [[Double]] = []
        var trainY: [Double] = []
        for i in 0..<60 {
            let a = Double(i % 10) * 0.7 - 3.0
            let b = Double(i / 10) * 1.1 - 2.5
            trainX.append([a, b])
            trainY.append(2.5 * a - 1.3 * b + 0.4 * a * b + 5.0)
        }

        let reg = try HistGradientBoostingRegressor(
            nEstimators: 25,
            learningRate: 0.15,
            maxDepth: 4,
            maxBins: 16,
            minSamplesLeaf: 2,
            l2Regularization: 0.5
        )
        try await reg.fit(features: trainX, targets: trainY)

        let featureNames = ["feat_a", "feat_b"]
        let data = try await reg.exportCoreML(featureNames: featureNames, outputName: "prediction")
        let (mlModel, compiledURL) = try await compileModelData(data)
        defer { try? FileManager.default.removeItem(at: compiledURL) }

        let testX: [[Double]] = [
            [-2.75, -2.1], [-1.1, 0.3], [0.25, -0.8], [1.85, 1.4], [3.1, 2.7]
        ]
        let expected = try await reg.predict(features: testX)

        for (i, row) in testX.enumerated() {
            let output = try await mlModel.prediction(from: try makeFeatureProvider(names: featureNames, values: row))
            let predicted = output.featureValue(for: "prediction")?.doubleValue ?? .nan
            #expect(abs(predicted - expected[i]) < 1e-6, "Regression mismatch at row \(i): got \(predicted), expected \(expected[i])")
        }
    }

    // MARK: - HistGradientBoostingClassifier (Binary & Multiclass)

    @Test("HistGradientBoostingClassifier binary Core ML export matches SwiftSci labels and probabilities")
    func testHistGradientBoostingClassifierBinaryCoreMLParity() async throws {
        let unfitted = try HistGradientBoostingClassifier(nEstimators: 10, maxDepth: 3, minSamplesLeaf: 1)
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await unfitted.exportCoreML(featureNames: ["f0", "f1"])
        }

        var trainX: [[Double]] = []
        var trainY: [Double] = []
        for i in 0..<60 {
            let x0 = Double(i % 12) * 0.5 - 2.8
            let x1 = Double(i / 12) * 0.9 - 1.8
            trainX.append([x0, x1])
            trainY.append((x0 + 0.5 * x1) >= 0 ? 7.0 : 2.0)
        }

        let clf = try HistGradientBoostingClassifier(
            nEstimators: 20,
            learningRate: 0.15,
            maxDepth: 3,
            maxBins: 16,
            minSamplesLeaf: 2,
            l2Regularization: 1.0
        )
        try await clf.fit(features: trainX, targets: trainY)

        let featureNames = ["x0", "x1"]
        let data = try await clf.exportCoreML(featureNames: featureNames, outputName: "label")
        let (mlModel, compiledURL) = try await compileModelData(data)
        defer { try? FileManager.default.removeItem(at: compiledURL) }

        let testX: [[Double]] = [
            [-2.4, -1.5], [-1.3, 0.2], [0.1, -0.5], [1.4, 0.9], [2.6, 1.7]
        ]
        let expectedLabels = try await clf.predict(features: testX)
        let expectedProbs = try await clf.predictProbability(features: testX)

        for (i, row) in testX.enumerated() {
            let output = try await mlModel.prediction(from: try makeFeatureProvider(names: featureNames, values: row))
            let predictedLabel = output.featureValue(for: "label")?.int64Value
            #expect(predictedLabel == Int64(expectedLabels[i]), "Binary label mismatch at row \(i)")

            let probDict = output.featureValue(for: "classProbability")?.dictionaryValue ?? [:]
            let pClass2 = probDict[NSNumber(value: Int64(2))]?.doubleValue ?? .nan
            let pClass7 = probDict[NSNumber(value: Int64(7))]?.doubleValue ?? .nan
            #expect(abs(pClass2 - expectedProbs[i][0]) < 1e-6, "P(2) mismatch at row \(i)")
            #expect(abs(pClass7 - expectedProbs[i][1]) < 1e-6, "P(7) mismatch at row \(i)")
        }
    }

    @Test("HistGradientBoostingClassifier multiclass Core ML export matches SwiftSci labels and probabilities")
    func testHistGradientBoostingClassifierMulticlassCoreMLParity() async throws {
        var trainX: [[Double]] = []
        var trainY: [Double] = []
        let classLabels = [1, 4, 9]
        for i in 0..<75 {
            let c = i % 3
            let angle = Double(c) * 2.1 + Double(i % 7) * 0.08
            let x0 = Double(c) * 3.2 + cos(angle) * 0.4
            let x1 = Double(c) * -2.1 + sin(angle) * 0.4
            trainX.append([x0, x1])
            trainY.append(Double(classLabels[c]))
        }

        let clf = try HistGradientBoostingClassifier(
            nEstimators: 15,
            learningRate: 0.2,
            maxDepth: 3,
            maxBins: 16,
            minSamplesLeaf: 2,
            l2Regularization: 1.0
        )
        try await clf.fit(features: trainX, targets: trainY)

        let featureNames = ["f0", "f1"]
        let data = try await clf.exportCoreML(featureNames: featureNames, outputName: "label")
        let (mlModel, compiledURL) = try await compileModelData(data)
        defer { try? FileManager.default.removeItem(at: compiledURL) }

        let testX: [[Double]] = [
            [0.15, 0.12],
            [3.25, -1.95],
            [6.35, -4.15],
            [1.65, -1.05],
            [4.85, -3.05]
        ]
        let expectedLabels = try await clf.predict(features: testX)
        let expectedProbs = try await clf.predictProbability(features: testX)

        for (i, row) in testX.enumerated() {
            let output = try await mlModel.prediction(from: try makeFeatureProvider(names: featureNames, values: row))
            let predictedLabel = output.featureValue(for: "label")?.int64Value
            #expect(predictedLabel == Int64(expectedLabels[i]), "Multiclass label mismatch at row \(i)")

            let probDict = output.featureValue(for: "classProbability")?.dictionaryValue ?? [:]
            for (classIdx, labelValue) in classLabels.enumerated() {
                let p = probDict[NSNumber(value: Int64(labelValue))]?.doubleValue ?? .nan
                #expect(abs(p - expectedProbs[i][classIdx]) < 1e-6, "P(\(labelValue)) mismatch at row \(i)")
            }
        }
    }

    // MARK: - One-step exportCompiledCoreML

    @Test("exportCompiledCoreML exports, compiles to .mlmodelc, loads directly, and matches predictions")
    func testExportCompiledCoreMLEndToEnd() async throws {
        let trainX: [[Double]] = [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 6.0], [6.0, 5.0]]
        let trainY: [Double] = [7.0, 6.0, 15.0, 14.0, 23.0, 22.0]

        let reg = LinearRegression(device: .cpu)
        try await reg.fit(features: trainX, targets: trainY)

        let fm = FileManager.default
        let destURL = fm.temporaryDirectory.appendingPathComponent("SwiftSciCompiled-\(UUID().uuidString).mlmodelc", isDirectory: true)
        defer { try? fm.removeItem(at: destURL) }

        let returnedURL = try await reg.exportCompiledCoreML(
            to: destURL,
            featureNames: ["a", "b"],
            outputName: "prediction",
            author: "SwiftSci Tests",
            description: "Compiled regression verification"
        )
        #expect(returnedURL == destURL)
        #expect(fm.fileExists(atPath: destURL.path))

        // Overwriting an existing .mlmodelc must succeed cleanly
        let returnedURL2 = try await reg.exportCompiledCoreML(
            to: destURL,
            featureNames: ["a", "b"],
            outputName: "prediction"
        )
        #expect(returnedURL2 == destURL)

        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let mlModel = try MLModel(contentsOf: destURL, configuration: config)

        let query = [[2.5, 3.5], [7.0, 2.0]]
        let expected = try await reg.predict(features: query)
        for (i, row) in query.enumerated() {
            let output = try await mlModel.prediction(from: try makeFeatureProvider(names: ["a", "b"], values: row))
            let actual = output.featureValue(for: "prediction")?.doubleValue ?? .nan
            #expect(abs(actual - expected[i]) < 1e-4, "Compiled prediction mismatch at row \(i)")
        }
    }

    // MARK: - Pipelines with LinearSVC & HistGradientBoosting

    @Test("ClassificationPipeline with LinearSVC and RegressionPipeline with HistGradientBoostingRegressor export to Core ML")
    func testPipelinesWithNewConformances() async throws {
        let clfX: [[Double]] = [[-3.0, -1.0], [-2.0, -2.0], [-1.5, -0.5], [1.5, 0.5], [2.0, 2.0], [3.0, 1.0]]
        let clfY: [Double] = [0, 0, 0, 1, 1, 1]
        let clfPipe = ClassificationPipeline(transformers: [StandardScaler()], estimator: LinearSVC(C: 1.0, device: .cpu))
        try await clfPipe.fit(features: clfX, targets: clfY)

        let clfData = try await clfPipe.exportCoreML(featureNames: ["x", "y"], outputName: "label")
        let (clfModel, clfCompiled) = try await compileModelData(clfData)
        defer { try? FileManager.default.removeItem(at: clfCompiled) }

        let clfQuery: [[Double]] = [[-2.2, -1.3], [2.4, 1.6]]
        let expectedClf = try await clfPipe.predict(features: clfQuery)
        for (i, row) in clfQuery.enumerated() {
            let out = try await clfModel.prediction(from: try makeFeatureProvider(names: ["x", "y"], values: row))
            #expect(out.featureValue(for: "label")?.int64Value == Int64(expectedClf[i]))
        }

        let regX = (0..<40).map { [Double($0) * 0.2, Double($0 % 5) * 0.3] }
        let regY = regX.map { 3.0 * $0[0] - 1.5 * $0[1] + 2.0 }
        let hgbReg = try HistGradientBoostingRegressor(nEstimators: 15, learningRate: 0.2, maxDepth: 3, maxBins: 16, minSamplesLeaf: 2)
        let regPipe = RegressionPipeline(transformers: [StandardScaler()], estimator: hgbReg)
        try await regPipe.fit(features: regX, targets: regY)

        let regData = try await regPipe.exportCoreML(featureNames: ["x", "y"], outputName: "target")
        let (regModel, regCompiled) = try await compileModelData(regData)
        defer { try? FileManager.default.removeItem(at: regCompiled) }

        let regQuery: [[Double]] = [[1.05, 0.45], [5.15, 0.85]]
        let expectedReg = try await regPipe.predict(features: regQuery)
        for (i, row) in regQuery.enumerated() {
            let out = try await regModel.prediction(from: try makeFeatureProvider(names: ["x", "y"], values: row))
            let actual = out.featureValue(for: "target")?.doubleValue ?? .nan
            #expect(abs(actual - expectedReg[i]) < 1e-5)
        }
    }
    #endif
}

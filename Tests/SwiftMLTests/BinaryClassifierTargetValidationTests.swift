import Testing
@testable import SwiftML
import SwiftDataFrame

/// 3.16: binary-only linear classifiers reject multiclass targets instead of fitting a wrong model.
@Suite("Binary classifiers reject multiclass targets")
struct BinaryClassifierTargetValidationTests {
    let features: [[Double]] = (0..<12).map { [Double($0), Double($0 % 3)] }

    @Test("LogisticRegression rejects targets outside [0, 1]", arguments: [
        [0.0, 1, 2], [1.0, 3, 7], [-1.0, 1],
    ])
    func logisticRejects(_ labels: [Double]) async {
        let targets = (0..<12).map { labels[$0 % labels.count] }
        await #expect(throws: SwiftMLError.self) {
            try await LogisticRegression().fit(features: features, targets: targets)
        }
    }

    @Test("LogisticRegression accepts 0/1 labels and soft targets")
    func logisticAccepts() async throws {
        let model = LogisticRegression()
        try await model.fit(features: features, targets: (0..<12).map { $0 < 6 ? 0 : 1 })
        try await model.fit(features: features, targets: (0..<12).map { Double($0) / 11 })
        #expect(try await model.predictProbability(features: features).count == 12)
    }

    @Test("LinearSVC rejects more than two distinct targets")
    func svcRejects() async {
        let targets = (0..<12).map { Double($0 % 3) }
        await #expect(throws: SwiftMLError.self) {
            try await LinearSVC().fit(features: features, targets: targets)
        }
    }

    @Test("LinearSVC accepts 0/1 and -1/+1 labels")
    func svcAccepts() async throws {
        try await LinearSVC().fit(features: features, targets: (0..<12).map { $0 < 6 ? 0 : 1 })
        try await LinearSVC().fit(features: features, targets: (0..<12).map { $0 < 6 ? -1 : 1 })
    }

    @Test("OneVsRestClassifier still fits multiclass targets")
    func oneVsRestStillWorks() async throws {
        let model = OneVsRestClassifier(numClasses: 3)
        try await model.fit(features: features, targets: (0..<12).map { Double($0 % 3) })
        #expect(try await model.predictProbability(features: features).first?.count == 3)
    }
}

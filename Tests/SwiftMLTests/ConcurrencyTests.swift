import Testing
import Foundation
@testable import SwiftML

@Suite("Concurrency and Memory Management Tests")
struct ConcurrencyTests {
    
    @Test("Concurrent actor execution does not race")
    func testConcurrentActorExecution() async throws {
        let model = LinearRegression()
        
        let features: [[Double]] = [
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0]
        ]
        let targets: [Double] = [5.0, 10.0, 15.0]
        
        // Spawn 10 concurrent tasks training the same actor model
        await withThrowingTaskGroup(of: Void.self) { group in
            for _ in 0..<10 {
                group.addTask {
                    try await model.fit(features: features, targets: targets, learningRate: 0.01, epochs: 10)
                    _ = try await model.predict(features: [[1.0, 2.0]])
                }
            }
        }
        
        let weights = await model.getWeights()
        #expect(weights != nil)
    }
}

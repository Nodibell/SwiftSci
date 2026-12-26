import Testing
import SwiftDataFrame
import SwiftPreprocessing

@Suite("Matrix scaler nonfinite rejection")
struct MatrixScalerNonfiniteTests {
    @Test func rejectsNonFiniteValuesInFitAndTransformAcrossAllOverloads() throws {
        var scaler = StandardScaler()
        for badTraining in [
            [[Double.nan, 1.0], [2.0, 3.0]],
            [[Double.infinity, 1.0], [2.0, 3.0]],
            [[-Double.infinity, 1.0], [2.0, 3.0]],
        ] {
            #expect(throws: SwiftMLError.self) {
                try scaler.fit(badTraining)
            }
        }

        try scaler.fit([[1.0, 2.0], [3.0, 4.0]])
        for badInput in [
            [[Double.nan, 2.0]],
            [[Double.infinity, 2.0]],
            [[-Double.infinity, 2.0]],
        ] {
            #expect(throws: SwiftMLError.self) {
                _ = try scaler.transform(badInput)
            }
            for order in [NumericMatrixOrder.rowMajor, .columnMajor] {
                let input = try preprocessingMatrix(badInput, width: 2, order: order)
                #expect(throws: SwiftMLError.self) {
                    _ = try scaler.transform(input)
                }
                #expect(throws: SwiftMLError.self) {
                    _ = try scaler.transform(consuming: input)
                }
            }
        }
    }
}

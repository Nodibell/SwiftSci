import Testing
import Foundation
@testable import SwiftPreprocessing

@Suite("LabelEncoder Tests")
struct LabelEncoderTests {
    
    @Test("LabelEncoder basic encoding and decoding")
    func testLabelEncoderBasic() throws {
        var encoder = LabelEncoder()
        let categories = ["paris", "paris", "tokyo", "amsterdam"]
        
        encoder.fit(categories)
        #expect(encoder.classes == ["amsterdam", "paris", "tokyo"])
        
        let encoded = try encoder.transform(["tokyo", "paris", "amsterdam", "paris"])
        #expect(encoded == [2, 1, 0, 1])
        
        let decoded = try encoder.inverseTransform([2, 1, 0, 1])
        #expect(decoded == ["tokyo", "paris", "amsterdam", "paris"])
    }
    
    @Test("LabelEncoder unknown category throws error")
    func testUnknownCategory() throws {
        var encoder = LabelEncoder()
        encoder.fit(["apple", "banana"])
        
        #expect(throws: PreprocessingError.self) {
            try encoder.transform(["orange"])
        }
        
        #expect(throws: PreprocessingError.self) {
            try encoder.inverseTransform([2])
        }
    }
    
    @Test("LabelEncoder fitNotCalled error")
    func testFitNotCalled() throws {
        let encoder = LabelEncoder()
        
        #expect(throws: PreprocessingError.self) {
            try encoder.transform(["apple"])
        }
        
        #expect(throws: PreprocessingError.self) {
            try encoder.inverseTransform([0])
        }
    }

    @Test("LabelEncoder has value semantics when copied and refitted")
    func testLabelEncoderValueSemantics() throws {
        var original = LabelEncoder()
        original.fit(["alpha", "beta"])

        var copy = original
        copy.fit(["gamma", "delta", "epsilon"])

        #expect(original.classes == ["alpha", "beta"])
        #expect(try original.transform(["alpha", "beta"]) == [0, 1])
        #expect(copy.classes == ["delta", "epsilon", "gamma"])
        #expect(try copy.transform(["gamma", "delta"]) == [2, 0])
    }
}

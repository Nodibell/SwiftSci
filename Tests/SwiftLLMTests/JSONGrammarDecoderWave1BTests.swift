import Foundation
import Testing
@testable import SwiftLLM

@Suite("JSONGrammarDecoder Wave 1B Audit Regression Tests (AI-SYS-04)")
struct JSONGrammarDecoderWave1BTests {

    @Test("AI-SYS-04: Handles escaped quotes, multi-token literals, nested arrays, and rejects invalid tokens")
    func testStackBasedJSONLexicalStateMachine() {
        let decoder = JSONGrammarDecoder()

        // Invalid token containing '{' after garbage must be rejected at root
        #expect(decoder.isValidToken("abc{") == false)
        #expect(decoder.isValidToken("{") == true)
        decoder.advance(with: "{")

        // Escaped quote inside key and string value must NOT prematurely close string
        #expect(decoder.isValidToken("\"k\\\"1\"") == true)
        decoder.advance(with: "\"k\\\"1\"")
        #expect(decoder.state == .expectColon)
        decoder.advance(with: ":")
        decoder.advance(with: "\"val\\\"still_in_string\"")
        #expect(decoder.state == .expectCommaOrClose)

        // Multi-token boolean/null literals: "t" + "rue", "f" + "alse", "n" + "ull"
        decoder.advance(with: ",\"ok\":")
        #expect(decoder.isValidToken("t") == true)
        decoder.advance(with: "t")
        #expect(decoder.isValidToken("rue") == true)
        #expect(decoder.isValidToken("xyz") == false)
        decoder.advance(with: "rue")
        #expect(decoder.state == .expectCommaOrClose)

        // Nested arrays with objects, false, null, numbers
        decoder.advance(with: ",\"arr\":[1,")
        #expect(decoder.isValidToken("f") == true)
        decoder.advance(with: "f")
        #expect(decoder.isValidToken("alse") == true)
        decoder.advance(with: "alse")
        decoder.advance(with: ",")
        #expect(decoder.isValidToken("n") == true)
        decoder.advance(with: "n")
        #expect(decoder.isValidToken("ull") == true)
        decoder.advance(with: "ull")
        decoder.advance(with: ",{\"nested\":-3.14e+2}]}")

        #expect(decoder.state == .completed)
        #expect(decoder.isValidToken("}") == false)
        #expect(decoder.isValidToken(" ") == true)

        // Verify accumulated output is strictly valid JSON
        let data = Data(decoder.accumulatedText.utf8)
        #expect((try? JSONSerialization.jsonObject(with: data)) != nil)
    }
}

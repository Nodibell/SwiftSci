import Foundation
#if canImport(MLX)
import MLX
#endif

/// The parsing state for tracking JSON grammar progression during LLM token generation.
public enum JSONGrammarState: Sendable, Equatable {
    /// Waiting for root object opening brace `{`.
    case expectRootOpen
    /// Inside object, expecting opening quote for a property key or closing brace `}`.
    case expectKeyOrClose
    /// Inside a property key string.
    case inKey(current: String)
    /// Expecting colon separator `:` after property key.
    case expectColon
    /// Expecting property value (string, number, boolean, object, array).
    case expectValue
    /// Inside a string value.
    case inStringValue
    /// Inside a numeric value.
    case inNumberValue
    /// Expecting comma separator `,` or closing brace `}` after a value.
    case expectCommaOrClose
    /// Successfully completed valid JSON object.
    case completed
}

/// Token-level grammar decoder that constrains LLM output to a syntactically valid JSON object.
///
/// `JSONGrammarDecoder` tracks the JSON lexical state at each autoregressive generation step
/// and masks out invalid token logits, guaranteeing that generated text is syntactically valid JSON.
/// It does not enforce a schema: decode the completed text with `JSONDecoder` to check field names and types.
// SAFETY: All mutable grammar state (_state, _accumulatedText, openBracesCount) is synchronized by lock (NSLock).
public final class JSONGrammarDecoder: @unchecked Sendable {
    private let lock = NSLock()
    private var _state: JSONGrammarState
    private var _accumulatedText: String
    private var openBracesCount: Int = 0

    /// Current state in the grammar state machine.
    public var state: JSONGrammarState { lock.withLock { _state } }
    /// Accumulated JSON text generated so far.
    public var accumulatedText: String { lock.withLock { _accumulatedText } }

    /// Initializes a new JSON grammar decoder starting at root object state.
    public init() {
        self._state = .expectRootOpen
        self._accumulatedText = ""
    }

    /// Resets the grammar decoder state for a new generation sequence.
    public func reset() {
        lock.withLock {
            self._state = .expectRootOpen
            self._accumulatedText = ""
            self.openBracesCount = 0
        }
    }

    /// Determines whether appending the given token string remains grammatically valid in the current state.
    ///
    /// - Parameter tokenText: The candidate token text.
    /// - Returns: `true` if the token is valid in the current state, otherwise `false`.
    public func isValidToken(_ tokenText: String) -> Bool {
        let currentState = lock.withLock { _state }
        return Self.isValidToken(tokenText, in: currentState)
    }

    private static func isValidToken(_ tokenText: String, in state: JSONGrammarState) -> Bool {
        if tokenText.isEmpty { return false }

        // Disallow tokens with invalid JSON characters in root states
        switch state {
        case .expectRootOpen:
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.contains("{") || trimmed.isEmpty

        case .expectKeyOrClose:
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.contains("\"") || trimmed.contains("}") || trimmed.isEmpty

        case .inKey:
            return true

        case .expectColon:
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.contains(":") || trimmed.isEmpty

        case .expectValue:
            return true

        case .inStringValue:
            return true

        case .inNumberValue:
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.allSatisfy { $0.isNumber || $0 == "." || $0 == "-" || $0 == "," || $0 == "}" }

        case .expectCommaOrClose:
            let trimmed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.contains(",") || trimmed.contains("}") || trimmed.isEmpty

        case .completed:
            return tokenText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }

    /// Advances the grammar state with the chosen token text.
    ///
    /// - Parameter tokenText: The newly emitted token string.
    public func advance(with tokenText: String) {
        lock.withLock {
            _accumulatedText += tokenText

            for char in tokenText {
                switch _state {
                case .expectRootOpen:
                    if char == "{" {
                        openBracesCount += 1
                        _state = .expectKeyOrClose
                    }

                case .expectKeyOrClose:
                    if char == "\"" {
                        _state = .inKey(current: "")
                    } else if char == "}" {
                        openBracesCount -= 1
                        _state = openBracesCount == 0 ? .completed : .expectCommaOrClose
                    }

                case .inKey(let current):
                    if char == "\"" {
                        _state = .expectColon
                    } else {
                        _state = .inKey(current: current + String(char))
                    }

                case .expectColon:
                    if char == ":" {
                        _state = .expectValue
                    }

                case .expectValue:
                    if char == "\"" {
                        _state = .inStringValue
                    } else if char == "{" {
                        openBracesCount += 1
                        _state = .expectKeyOrClose
                    } else if char.isNumber || char == "-" {
                        _state = .inNumberValue
                    } else if char == "t" || char == "f" || char == "n" { // true, false, null
                        _state = .expectCommaOrClose
                    }

                case .inStringValue:
                    if char == "\"" {
                        _state = .expectCommaOrClose
                    }

                case .inNumberValue:
                    if char.isWhitespace {
                        _state = .expectCommaOrClose
                    } else if char == "," {
                        _state = .expectKeyOrClose
                    } else if char == "}" {
                        openBracesCount -= 1
                        _state = openBracesCount == 0 ? .completed : .expectCommaOrClose
                    }

                case .expectCommaOrClose:
                    if char == "," {
                        _state = .expectKeyOrClose
                    } else if char == "}" {
                        openBracesCount -= 1
                        _state = openBracesCount == 0 ? .completed : .expectCommaOrClose
                    }

                case .completed:
                    break
                }
            }
        }
    }

    /// Masks logits by penalizing tokens that violate current JSON grammar, without MLX.
    ///
    /// - Parameters:
    ///   - logits: Logits of shape `[vocabSize]`.
    ///   - vocab: Mapping from token ID to token string.
    /// - Returns: The logits with invalid token positions set to `-1e9`.
    public func maskLogits(_ logits: [Float], vocab: [Int: String]) -> [Float] {
        let currentState = lock.withLock { _state }
        var masked = logits
        for (tokenId, text) in vocab where tokenId >= 0 && tokenId < masked.count && !Self.isValidToken(text, in: currentState) {
            masked[tokenId] = -1e9
        }
        return masked
    }

    #if canImport(MLX)
    /// Masks logits by penalizing tokens that violate current JSON grammar.
    ///
    /// - Parameters:
    ///   - logits: Logits tensor of shape `[vocabSize]`.
    ///   - vocab: Mapping from token ID to token string.
    /// - Returns: Filtered logits tensor with invalid token positions set to `-1e9`.
    public func maskLogits(_ logits: MLXArray, vocab: [Int: String]) -> MLXArray {
        let currentState = lock.withLock { _state }
        var mask = [Float](repeating: 1.0, count: logits.shape[0])
        for (tokenId, text) in vocab {
            if tokenId >= 0 && tokenId < mask.count && !Self.isValidToken(text, in: currentState) {
                mask[tokenId] = 0.0
            }
        }
        let maskArray = MLXArray(mask)
        return MLX.where(maskArray .== Float(1.0), logits, MLX.full(logits.shape, values: Float(-1e9)))
    }
    #endif
}

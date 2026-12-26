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
// SAFETY: All mutable grammar state (_lexical, _accumulatedText) is synchronized by lock (NSLock).
public final class JSONGrammarDecoder: @unchecked Sendable {
    private enum Container: Sendable, Equatable {
        case object
        case array
    }

    private enum EscapeState: Sendable, Equatable {
        case none
        case backslash
        case unicode(remainingHex: Int)
    }

    private enum LexicalPhase: Sendable, Equatable {
        case expectRootOpen
        case expectKeyOrClose
        case expectKey
        case inKey(current: String, escape: EscapeState)
        case expectColon
        case expectValue
        case expectValueOrArrayClose
        case inStringValue(escape: EscapeState)
        case inNumberValue(
            afterMinus: Bool,
            leadingZero: Bool,
            hasDot: Bool,
            afterDot: Bool,
            hasExp: Bool,
            afterExp: Bool
        )
        case inLiteral(expected: String, matchedCount: Int)
        case expectCommaOrClose
        case completed
    }

    private struct LexicalState: Sendable {
        var phase: LexicalPhase = .expectRootOpen
        var stack: [Container] = []

        var publicState: JSONGrammarState {
            switch phase {
            case .expectRootOpen:
                return .expectRootOpen
            case .expectKeyOrClose, .expectKey:
                return .expectKeyOrClose
            case .inKey(let current, _):
                return .inKey(current: current)
            case .expectColon:
                return .expectColon
            case .expectValue, .expectValueOrArrayClose, .inLiteral:
                return .expectValue
            case .inStringValue:
                return .inStringValue
            case .inNumberValue:
                return .inNumberValue
            case .expectCommaOrClose:
                return .expectCommaOrClose
            case .completed:
                return .completed
            }
        }

        private static func isJSONWhitespace(_ char: Character) -> Bool {
            char == " " || char == "\t" || char == "\n" || char == "\r"
        }

        private static func isValidStringChar(_ char: Character) -> Bool {
            // Reject unescaped ASCII control characters (< 0x20) per RFC 8259.
            for scalar in char.unicodeScalars {
                if scalar.value < 0x20 { return false }
            }
            return true
        }

        private mutating func closeContainer(_ expected: Container) -> Bool {
            guard stack.last == expected else { return false }
            _ = stack.popLast()
            phase = stack.isEmpty ? .completed : .expectCommaOrClose
            return true
        }

        private static func isHexDigit(_ char: Character) -> Bool {
            (char >= "0" && char <= "9") || (char >= "a" && char <= "f") || (char >= "A" && char <= "F")
        }

        private static func isSimpleEscape(_ char: Character) -> Bool {
            switch char {
            case "\"", "\\", "/", "b", "f", "n", "r", "t":
                return true
            default:
                return false
            }
        }

        private mutating func startValue(_ char: Character) -> Bool {
            if char == "\"" {
                phase = .inStringValue(escape: .none)
                return true
            }
            if char == "{" {
                stack.append(.object)
                phase = .expectKeyOrClose
                return true
            }
            if char == "[" {
                stack.append(.array)
                phase = .expectValueOrArrayClose
                return true
            }
            if char == "-" {
                phase = .inNumberValue(afterMinus: true, leadingZero: false, hasDot: false, afterDot: false, hasExp: false, afterExp: false)
                return true
            }
            if char == "0" {
                phase = .inNumberValue(afterMinus: false, leadingZero: true, hasDot: false, afterDot: false, hasExp: false, afterExp: false)
                return true
            }
            if char >= "1" && char <= "9" {
                phase = .inNumberValue(afterMinus: false, leadingZero: false, hasDot: false, afterDot: false, hasExp: false, afterExp: false)
                return true
            }
            if char == "t" {
                phase = .inLiteral(expected: "true", matchedCount: 1)
                return true
            }
            if char == "f" {
                phase = .inLiteral(expected: "false", matchedCount: 1)
                return true
            }
            if char == "n" {
                phase = .inLiteral(expected: "null", matchedCount: 1)
                return true
            }
            return false
        }

        mutating func step(_ char: Character) -> Bool {
            switch phase {
            case .expectRootOpen:
                if Self.isJSONWhitespace(char) { return true }
                if char == "{" {
                    stack.append(.object)
                    phase = .expectKeyOrClose
                    return true
                }
                return false

            case .expectKeyOrClose:
                if Self.isJSONWhitespace(char) { return true }
                if char == "\"" {
                    phase = .inKey(current: "", escape: .none)
                    return true
                }
                if char == "}" {
                    return closeContainer(.object)
                }
                return false

            case .expectKey:
                if Self.isJSONWhitespace(char) { return true }
                if char == "\"" {
                    phase = .inKey(current: "", escape: .none)
                    return true
                }
                return false

            case .inKey(let current, let escape):
                guard Self.isValidStringChar(char) else { return false }
                switch escape {
                case .backslash:
                    if char == "u" {
                        phase = .inKey(current: current + "u", escape: .unicode(remainingHex: 4))
                        return true
                    }
                    guard Self.isSimpleEscape(char) else { return false }
                    phase = .inKey(current: current + String(char), escape: .none)
                    return true
                case .unicode(let remaining):
                    guard Self.isHexDigit(char) else { return false }
                    let next = remaining - 1
                    phase = .inKey(current: current + String(char), escape: next == 0 ? .none : .unicode(remainingHex: next))
                    return true
                case .none:
                    if char == "\\" {
                        phase = .inKey(current: current + "\\", escape: .backslash)
                        return true
                    }
                    if char == "\"" {
                        phase = .expectColon
                        return true
                    }
                    phase = .inKey(current: current + String(char), escape: .none)
                    return true
                }

            case .expectColon:
                if Self.isJSONWhitespace(char) { return true }
                if char == ":" {
                    phase = .expectValue
                    return true
                }
                return false

            case .expectValue:
                if Self.isJSONWhitespace(char) { return true }
                return startValue(char)

            case .expectValueOrArrayClose:
                if Self.isJSONWhitespace(char) { return true }
                if char == "]" {
                    return closeContainer(.array)
                }
                return startValue(char)

            case .inStringValue(let escape):
                guard Self.isValidStringChar(char) else { return false }
                switch escape {
                case .backslash:
                    if char == "u" {
                        phase = .inStringValue(escape: .unicode(remainingHex: 4))
                        return true
                    }
                    guard Self.isSimpleEscape(char) else { return false }
                    phase = .inStringValue(escape: .none)
                    return true
                case .unicode(let remaining):
                    guard Self.isHexDigit(char) else { return false }
                    let next = remaining - 1
                    phase = .inStringValue(escape: next == 0 ? .none : .unicode(remainingHex: next))
                    return true
                case .none:
                    if char == "\\" {
                        phase = .inStringValue(escape: .backslash)
                        return true
                    }
                    if char == "\"" {
                        phase = stack.isEmpty ? .completed : .expectCommaOrClose
                        return true
                    }
                    return true
                }

            case .inNumberValue(let afterMinus, let leadingZero, let hasDot, let afterDot, let hasExp, let afterExp):
                if char >= "0" && char <= "9" {
                    // Reject leading zeros before another integer digit (e.g. "01", "-01").
                    if leadingZero && !hasDot && !hasExp {
                        return false
                    }
                    if afterMinus && !hasExp {
                        phase = .inNumberValue(
                            afterMinus: false,
                            leadingZero: char == "0",
                            hasDot: hasDot,
                            afterDot: afterDot,
                            hasExp: hasExp,
                            afterExp: false
                        )
                        return true
                    }
                    phase = .inNumberValue(
                        afterMinus: false,
                        leadingZero: false,
                        hasDot: hasDot,
                        afterDot: false,
                        hasExp: hasExp,
                        afterExp: false
                    )
                    return true
                }
                if char == "." && !afterMinus && !hasDot && !hasExp {
                    phase = .inNumberValue(afterMinus: false, leadingZero: false, hasDot: true, afterDot: true, hasExp: false, afterExp: false)
                    return true
                }
                if (char == "e" || char == "E") && !afterMinus && !afterDot && !hasExp {
                    phase = .inNumberValue(afterMinus: false, leadingZero: false, hasDot: hasDot, afterDot: false, hasExp: true, afterExp: true)
                    return true
                }
                if (char == "+" || char == "-") && afterExp {
                    phase = .inNumberValue(afterMinus: true, leadingZero: false, hasDot: hasDot, afterDot: false, hasExp: true, afterExp: false)
                    return true
                }
                // Terminating a number requires at least one digit after minus, decimal point, or exponent.
                guard !afterMinus && !afterDot && !afterExp else { return false }
                if Self.isJSONWhitespace(char) {
                    phase = stack.isEmpty ? .completed : .expectCommaOrClose
                    return true
                }
                if char == "," {
                    guard let top = stack.last else { return false }
                    phase = top == .object ? .expectKey : .expectValue
                    return true
                }
                if char == "}" {
                    return closeContainer(.object)
                }
                if char == "]" {
                    return closeContainer(.array)
                }
                return false

            case .inLiteral(let expected, let matchedCount):
                let idx = expected.index(expected.startIndex, offsetBy: matchedCount)
                guard char == expected[idx] else { return false }
                let nextCount = matchedCount + 1
                if nextCount == expected.count {
                    phase = stack.isEmpty ? .completed : .expectCommaOrClose
                } else {
                    phase = .inLiteral(expected: expected, matchedCount: nextCount)
                }
                return true

            case .expectCommaOrClose:
                if Self.isJSONWhitespace(char) { return true }
                if char == "," {
                    guard let top = stack.last else { return false }
                    phase = top == .object ? .expectKey : .expectValue
                    return true
                }
                if char == "}" {
                    return closeContainer(.object)
                }
                if char == "]" {
                    return closeContainer(.array)
                }
                return false

            case .completed:
                return Self.isJSONWhitespace(char)
            }
        }

        func canAccept(_ tokenText: String) -> Bool {
            guard !tokenText.isEmpty else { return false }
            var copy = self
            for char in tokenText {
                if !copy.step(char) {
                    return false
                }
            }
            return true
        }
    }

    private let lock = NSLock()
    private var _lexical = LexicalState()
    private var _accumulatedText: String = ""

    /// Current state in the grammar state machine.
    public var state: JSONGrammarState { lock.withLock { _lexical.publicState } }
    /// Accumulated JSON text generated so far.
    public var accumulatedText: String { lock.withLock { _accumulatedText } }

    /// Initializes a new JSON grammar decoder starting at root object state.
    public init() {}

    /// Resets the grammar decoder state for a new generation sequence.
    public func reset() {
        lock.withLock {
            self._lexical = LexicalState()
            self._accumulatedText = ""
        }
    }

    /// Determines whether appending the given token string remains grammatically valid in the current state.
    ///
    /// - Parameter tokenText: The candidate token text.
    /// - Returns: `true` if the token is valid in the current state, otherwise `false`.
    public func isValidToken(_ tokenText: String) -> Bool {
        let snapshot = lock.withLock { _lexical }
        return snapshot.canAccept(tokenText)
    }

    /// Advances the grammar state with the chosen token text.
    ///
    /// - Parameter tokenText: The newly emitted token string.
    public func advance(with tokenText: String) {
        lock.withLock {
            _accumulatedText += tokenText
            for char in tokenText {
                _ = _lexical.step(char)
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
        let snapshot = lock.withLock { _lexical }
        var masked = logits
        for (tokenId, text) in vocab where tokenId >= 0 && tokenId < masked.count && !snapshot.canAccept(text) {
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
        let snapshot = lock.withLock { _lexical }
        var mask = [Float](repeating: 1.0, count: logits.shape[0])
        for (tokenId, text) in vocab {
            if tokenId >= 0 && tokenId < mask.count && !snapshot.canAccept(text) {
                mask[tokenId] = 0.0
            }
        }
        let maskArray = MLXArray(mask)
        return MLX.where(maskArray .== Float(1.0), logits, MLX.full(logits.shape, values: Float(-1e9)))
    }
    #endif
}

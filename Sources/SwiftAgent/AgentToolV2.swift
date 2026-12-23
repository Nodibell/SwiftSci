import Foundation
import SwiftDataFrame

/// A property descriptor for an agent tool's structured JSON Schema parameters.
public struct AgentParameterProperty: Sendable, Codable, Equatable {
    /// The primitive JSON type (e.g. `"string"`, `"number"`, `"integer"`, `"boolean"`, `"array"`).
    public let type: String
    /// Human-readable explanation of the parameter's expected meaning and format.
    public let description: String
    /// Optional allowed enumeration values for string parameters.
    public let `enum`: [String]?
    /// Primitive type of elements if `type` is `"array"`.
    public let itemsType: String?

    /// Creates a new parameter property descriptor.
    ///
    /// - Parameters:
    ///   - type: JSON type string.
    ///   - description: Human-readable documentation for the model.
    ///   - enum: Optional array of valid literal values.
    ///   - itemsType: Element type when type is array.
    public init(
        type: String,
        description: String,
        enum: [String]? = nil,
        itemsType: String? = nil
    ) {
        self.type = type
        self.description = description
        self.enum = `enum`
        self.itemsType = itemsType
    }
}

/// Structured JSON Schema parameter specification for model function calling.
public struct AgentParameterSchema: Sendable, Codable, Equatable {
    /// The top-level schema type (typically `"object"`).
    public let type: String
    /// Key-value dictionary mapping parameter names to their properties.
    public let properties: [String: AgentParameterProperty]
    /// List of parameter names that must be provided in the tool call.
    public let required: [String]

    /// Creates a parameter schema for an agent tool.
    ///
    /// - Parameters:
    ///   - properties: Parameter definitions map.
    ///   - required: Names of mandatory parameters.
    public init(properties: [String: AgentParameterProperty], required: [String] = []) {
        self.type = "object"
        self.properties = properties
        self.required = required
    }

    /// An empty parameter schema requiring no arguments.
    public static var empty: AgentParameterSchema {
        AgentParameterSchema(properties: [:], required: [])
    }
}

/// Errors occurring during tool argument schema validation.
public enum SchemaValidationError: Error, LocalizedError, Sendable, Equatable {
    case missingRequired(String)
    case invalidEnumValue(param: String, value: String, allowed: [String])
    case invalidJSON(String)
    case utf8ConversionFailed

    /// Localized human-readable error message.
    public var errorDescription: String? {
        switch self {
        case .missingRequired(let req):
            return "Missing required parameter '\(req)'"
        case .invalidEnumValue(let param, let value, let allowed):
            return "Invalid value '\(value)' for parameter '\(param)'. Allowed: [\(allowed.joined(separator: ", "))]"
        case .invalidJSON(let str):
            return "Malformed JSON syntax in tool arguments: '\(str)'"
        case .utf8ConversionFailed:
            return "Malformed input: cannot convert to UTF-8"
        }
    }
}

extension AgentParameterSchema {
    /// Validates raw input arguments against this schema.
    /// - Parameter arguments: Key-value dictionary of arguments.
    /// - Returns: Validation result indicating success or descriptive error.
    public func validate(arguments: [String: String]) -> Result<Void, SchemaValidationError> {
        for req in required {
            guard let val = arguments[req], !val.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return .failure(.missingRequired(req))
            }
        }

        for (key, val) in arguments {
            if let prop = properties[key], let allowedEnums = prop.enum {
                if !allowedEnums.contains(val) {
                    return .failure(.invalidEnumValue(param: key, value: val, allowed: allowedEnums))
                }
            }
        }

        return .success(())
    }

    /// Safely parses and validates JSON string into structured arguments.
    /// - Parameter jsonString: Raw JSON string from model response.
    /// - Returns: Parsed dictionary or validation error.
    public func parseAndValidate(jsonString: String) -> Result<[String: String], SchemaValidationError> {
        let trimmed = jsonString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let data = trimmed.data(using: .utf8) else {
            return .failure(.utf8ConversionFailed)
        }

        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return .failure(.invalidJSON(trimmed))
        }

        var stringArgs: [String: String] = [:]
        for (k, v) in json {
            if let str = v as? String {
                stringArgs[k] = str
            } else if CFGetTypeID(v as CFTypeRef) == CFBooleanGetTypeID() {
                stringArgs[k] = (v as? Bool == true) ? "true" : "false"
            } else if let num = v as? NSNumber {
                stringArgs[k] = "\(num)"
            } else {
                stringArgs[k] = "\(v)"
            }
        }

        switch validate(arguments: stringArgs) {
        case .success:
            return .success(stringArgs)
        case .failure(let err):
            return .failure(err)
        }
    }

    /// Formats parameter schema documentation for model prompts.
    public func formattedDocumentation() -> String {
        guard !properties.isEmpty else { return "None (accepts arbitrary text or empty object)." }
        var lines: [String] = []
        for (name, prop) in properties.sorted(by: { $0.key < $1.key }) {
            let isReq = required.contains(name) ? "required" : "optional"
            var desc = "    - `\(name)` (\(prop.type), \(isReq)): \(prop.description)"
            if let enums = prop.enum, !enums.isEmpty {
                desc += " (Allowed values: [\(enums.map { "'\($0)'" }.joined(separator: ", "))])"
            }
            lines.append(desc)
        }
        return lines.joined(separator: "\n")
    }

    /// Smartly parses and validates tool input, handling markdown fences, JSON, key-value syntax, or positional arguments.
    public func smartParseAndValidate(input: String) -> Result<[String: String], SchemaValidationError> {
        var clean = input.trimmingCharacters(in: .whitespacesAndNewlines)
        
        // Strip markdown code fences if wrapped in ```json ... ``` or ``` ... ```
        if clean.hasPrefix("```") {
            let lines = clean.components(separatedBy: .newlines)
            let filtered = lines.filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("```") }
            clean = filtered.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }

        // Attempt 1: Standard JSON parsing
        if clean.hasPrefix("{") {
            return parseAndValidate(jsonString: clean)
        }

        // Attempt 2: Key-value parsing (e.g. "action=summary, columnA=price" or "action: summary, columnA: price")
        var kvArgs: [String: String] = [:]
        let pairs = clean.components(separatedBy: CharacterSet(charactersIn: ",\n;"))
        var parsedPairs = 0
        for pair in pairs {
            let parts: [String]
            if pair.contains("=") {
                parts = pair.components(separatedBy: "=")
            } else if pair.contains(":") {
                parts = pair.components(separatedBy: ":")
            } else {
                continue
            }
            if parts.count >= 2 {
                let k = parts[0].trimmingCharacters(in: CharacterSet(charactersIn: "`'\" ").union(.whitespacesAndNewlines))
                let v = parts.dropFirst().joined(separator: ":").trimmingCharacters(in: CharacterSet(charactersIn: "`'\" ").union(.whitespacesAndNewlines))
                if let exactKey = properties.keys.first(where: { $0.lowercased() == k.lowercased() }) {
                    kvArgs[exactKey] = v
                    parsedPairs += 1
                }
            }
        }

        if parsedPairs > 0, case .success = validate(arguments: kvArgs) {
            return .success(kvArgs)
        }

        // Attempt 3: Positional single argument mapping
        if !clean.isEmpty {
            if required.count == 1, let reqKey = required.first {
                var singleArgs: [String: String] = [reqKey: clean]
                if let actionProp = properties["action"], let enums = actionProp.enum, enums.contains("summary") && reqKey != "action" {
                    singleArgs["action"] = "summary"
                }
                if case .success = validate(arguments: singleArgs) {
                    return .success(singleArgs)
                }
            }
        }

        // Fall back to standard JSON parsing error
        return parseAndValidate(jsonString: clean)
    }
}

/// Rich structured output produced by an autonomous agent tool invocation.
public struct AgentToolOutput: Sendable, Equatable {
    /// Human-readable textual representation or summary of the tool execution.
    public let text: String
    /// MIME type describing the format of the output (e.g. `"text/plain"`, `"application/json"`, `"image/svg+xml"`).
    public let mimeType: String
    /// Optional raw binary artifact payload produced by the tool (e.g. SVG image, Parquet bytes).
    public let data: Data?
    /// Execution wall-clock duration in milliseconds.
    public let durationMs: Double
    /// Additional contextual key-value metadata.
    public let metadata: [String: String]

    /// Initializes a new tool output payload.
    ///
    /// - Parameters:
    ///   - text: Textual result or summary.
    ///   - mimeType: Content MIME type (default: `"text/plain"`).
    ///   - data: Optional binary payload.
    ///   - durationMs: Wall-clock latency in milliseconds.
    ///   - metadata: Key-value context pairs.
    public init(
        text: String,
        mimeType: String = "text/plain",
        data: Data? = nil,
        durationMs: Double = 0.0,
        metadata: [String: String] = [:]
    ) {
        self.text = text
        self.mimeType = mimeType
        self.data = data
        self.durationMs = durationMs
        self.metadata = metadata
    }
}

/// An enhanced agent tool that accepts key-value argument dictionaries and yields rich `AgentToolOutput`.
public protocol StructuredAgentTool: AgentTool {
    /// The structured JSON Schema specification of parameters expected by this tool.
    var parameterSchema: AgentParameterSchema { get }

    /// Indicates whether executing this tool requires explicit human approval before running.
    var requiresApproval: Bool { get }

    /// Executes the tool using structured key-value arguments.
    ///
    /// - Parameter arguments: Parsed dictionary of arguments supplied by the model.
    /// - Returns: Rich structured execution output.
    /// - Throws: `AgentError` if validation or execution fails.
    func executeStructured(arguments: [String: String]) async throws -> AgentToolOutput
}

public extension StructuredAgentTool {
    /// Default fallback execution parsing a single text command.
    func execute(input: String) async throws -> String {
        let primaryKey = parameterSchema.required.first ?? parameterSchema.properties.keys.first ?? "input"
        var args: [String: String] = [primaryKey: input]
        args["input"] = input
        let out = try await executeStructured(arguments: args)
        return out.text
    }

    /// Default approval requirement is false.
    var requiresApproval: Bool { false }
}

public extension AgentTool {
    /// Default empty parameter schema for legacy tools.
    var parameterSchema: AgentParameterSchema {
        AgentParameterSchema(
            properties: [
                "input": AgentParameterProperty(type: "string", description: "Input parameter string for \(name).")
            ],
            required: ["input"]
        )
    }

    /// Default approval requirement for legacy tools.
    var requiresApproval: Bool { false }

    /// Executes tool with structured arguments by extracting the default input parameter.
    func executeStructured(arguments: [String: String]) async throws -> AgentToolOutput {
        let startTime = CFAbsoluteTimeGetCurrent()
        let inp = arguments["input"] ?? arguments["command"] ?? arguments.values.first ?? ""
        let res = try await execute(input: inp)
        let elapsed = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return AgentToolOutput(text: res, durationMs: elapsed)
    }

    /// Generates function declaration dictionary matching OpenAI/Anthropic/Apple function calling format.
    func toFunctionDeclaration() -> [String: String] {
        var propertiesDict: [String: Any] = [:]
        for (propName, prop) in parameterSchema.properties {
            var propObj: [String: Any] = [
                "type": prop.type,
                "description": prop.description
            ]
            if let enums = prop.enum {
                propObj["enum"] = enums
            }
            propertiesDict[propName] = propObj
        }
        let schemaObj: [String: Any] = [
            "type": "object",
            "properties": propertiesDict,
            "required": parameterSchema.required
        ]
        let schemaString: String
        if let data = try? JSONSerialization.data(withJSONObject: schemaObj, options: [.sortedKeys]),
           let encoded = String(data: data, encoding: .utf8) {
            schemaString = encoded
        } else {
            schemaString = "{\"properties\":{},\"required\":[],\"type\":\"object\"}"
        }

        return [
            "name": name,
            "description": description,
            "parameters": schemaString
        ]
    }
}

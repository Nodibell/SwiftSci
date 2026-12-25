import SwiftLLM
import SwiftNLP
import Foundation
import SwiftDataFrame

/// A tool callable by an autonomous ReAct agent.
public protocol AgentTool: Sendable {
    /// The unique identifier name of the tool.
    var name: String { get }
    /// A human-readable description explaining what the tool does and expected input format.
    var description: String { get }
    /// Executes the tool logic with the given string input and returns the observation string.
    func execute(input: String) async throws -> String
    /// The structured parameter schema for function calling.
    var parameterSchema: AgentParameterSchema { get }
    /// Whether execution requires user confirmation.
    var requiresApproval: Bool { get }
    /// Executes tool with structured key-value arguments.
    func executeStructured(arguments: [String: String]) async throws -> AgentToolOutput
    /// Generates function declaration dictionary matching LLM tool calling schema.
    func toFunctionDeclaration() -> [String: String]
}

/// A custom tool wrapping a Swift async closure.
public struct CustomAgentTool: AgentTool, Sendable {
    /// The unique identifier name of the tool.
    public let name: String
    /// A human-readable description explaining what the tool does.
    public let description: String
    private let handler: @Sendable (String) async throws -> String

    /// Creates a new closure-based agent tool.
    ///
    /// - Parameters:
    ///   - name: Unique tool name.
    ///   - description: Description of tool functionality.
    ///   - handler: Async execution block.
    public init(name: String, description: String, handler: @escaping @Sendable (String) async throws -> String) {
        self.name = name
        self.description = description
        self.handler = handler
    }

    /// Executes the custom tool handler.
    /// - Parameters:
    ///   - input: Input source array or buffer.
    /// - Throws: `AgentError` or `SwiftMLError` if tool execution, AST evaluation, or reasoning fails.
    /// - Returns: Generated or formatted text string.
    public func execute(input: String) async throws -> String {
        try await handler(input)
    }
}

/// An agent tool for executing sandboxed DataFrame query and transformation expressions.
public struct DataFrameAgentTool: AgentTool, Sendable {
    /// The unique identifier name of the tool.
    public let name: String = "DataFrameQuery"
    /// A human-readable description explaining what the tool does and expected input format.
    public let description: String = "Executes transformation commands on the active DataFrame (e.g., 'filter: age > 25', 'groupBy: department, mean, salary', 'head: 5')."
    
    private let evaluator: SwiftAgentEvaluator
    private let dataframe: DataFrame

    /// Initializes a DataFrame query agent tool.
    ///
    /// - Parameters:
    ///   - dataframe: Target DataFrame instance.
    ///   - evaluator: Sandbox evaluator (default: new instance).
    public init(dataframe: DataFrame, evaluator: SwiftAgentEvaluator = SwiftAgentEvaluator()) {
        self.dataframe = dataframe
        self.evaluator = evaluator
    }

    /// Evaluates the DataFrame command and returns a string summary of the resulting DataFrame.
    /// - Parameters:
    ///   - input: Input source array or buffer.
    /// - Throws: `AgentError` or `SwiftMLError` if tool execution, AST evaluation, or reasoning fails.
    /// - Returns: Generated or formatted text string.
    public func execute(input: String) async throws -> String {
        let result = try await evaluator.evaluate(command: input, on: dataframe)
        var out = "Result (\(result.rowCount) rows):\n"
        for col in result.columnNames {
            guard let anyCol = result[column: col] else { continue }
            let sampleValues = (0..<Swift.min(3, result.rowCount)).map { r in
                if let val = anyCol.value(at: r) {
                    return "\(val)"
                } else {
                    return "nil"
                }
            }
            out += "- \(col): [\(sampleValues.joined(separator: ", "))\(result.rowCount > 3 ? ", ..." : "")]\n"
        }
        return out
    }
}

/// A single step in an autonomous ReAct reasoning trajectory.
public struct AgentStep: Sendable, Equatable {
    /// The agent's reasoning step.
    public let thought: String
    /// The selected tool name to invoke, if any.
    public let action: String?
    /// The input string provided to the tool.
    public let actionInput: String?
    /// The result observed from tool execution.
    public let observation: String?
    /// Exact producer metadata for an accepted rich-model response, or nil for text-only completions.
    public let completionInfo: GenerationCompletionInfo?

    /// Creates an AgentStep.
    public init(thought: String, action: String? = nil, actionInput: String? = nil, observation: String? = nil) {
        self.init(thought: thought, action: action, actionInput: actionInput, observation: observation, completionInfo: nil)
    }

    /// Creates a step with the originating model's completion record.
    /// - Parameters:
    ///   - thought: The agent's reasoning text.
    ///   - action: Selected tool name, if any.
    ///   - actionInput: Input supplied to the tool.
    ///   - observation: Tool result or final answer.
    ///   - completionInfo: Producer metadata, or nil when the producer supplies only text.
    public init(thought: String, action: String? = nil, actionInput: String? = nil, observation: String? = nil, completionInfo: GenerationCompletionInfo?) {
        self.thought = thought
        self.action = action
        self.actionInput = actionInput
        self.observation = observation
        self.completionInfo = completionInfo
    }
}

/// Autonomous ReAct (Reasoning + Acting) Agent executing multi-step decision loops over tool pipelines.
///
/// `ReActAgent` orchestrates dynamic Tool usage by prompting an LLM or reasoning engine to iteratively
/// generate `Thought -> Action -> Action Input -> Observation` sequences until reaching a `Final Answer`.
public actor ReActAgent {
    private struct Response: Sendable {
        let text: String
        let completionInfo: GenerationCompletionInfo?
    }

    /// Mapping of registered tool names to tool instances.
    public private(set) var tools: [String: any AgentTool]
    /// Maximum allowed reasoning steps before termination.
    public let maxSteps: Int
    /// Timeout threshold in seconds for each individual tool execution.
    public let toolTimeoutSeconds: Double
    /// Optional episodic or semantic memory store for contextual continuity across turns.
    public let memory: (any AgentMemory)?
    /// Optional async handler consulted before executing tools with `requiresApproval == true`.
    /// When `nil`, tools requiring approval fail closed (denied).
    private var approvalHandler: (@Sendable (ApprovalRequest) async -> Bool)?

    /// Initializes a ReAct Agent with available tools.
    ///
    /// - Parameters:
    ///   - tools: List of initial tools available to the agent.
    ///   - maxSteps: Maximum step limit to prevent infinite loops (default: 10).
    ///   - toolTimeoutSeconds: Maximum execution time allowed per tool call in seconds (default: 30.0).
    ///   - memory: Optional episodic or semantic memory store.
    ///   - approvalHandler: Optional async approval callback for tools with `requiresApproval == true`. Defaults to `nil` (fail closed).
    public init(
        tools: [any AgentTool] = [],
        maxSteps: Int = 10,
        toolTimeoutSeconds: Double = 30.0,
        memory: (any AgentMemory)? = nil,
        approvalHandler: (@Sendable (ApprovalRequest) async -> Bool)? = nil
    ) {
        var toolMap: [String: any AgentTool] = [:]
        for tool in tools {
            toolMap[tool.name] = tool
        }
        self.tools = toolMap
        self.maxSteps = maxSteps
        self.toolTimeoutSeconds = toolTimeoutSeconds
        self.memory = memory
        self.approvalHandler = approvalHandler
    }

    /// Updates the approval handler consulted for tools with `requiresApproval == true`.
    ///
    /// - Parameter handler: Async approval callback, or `nil` to fail closed.
    public func setApprovalHandler(_ handler: (@Sendable (ApprovalRequest) async -> Bool)?) {
        self.approvalHandler = handler
    }

    /// Registers a new tool with the agent.
    ///
    /// - Parameter tool: Tool instance to add.
    public func registerTool(_ tool: any AgentTool) {
        tools[tool.name] = tool
    }

    private struct ParsedResponseDetails: Sendable {
        let step: (thought: String, action: String?, actionInput: String?, finalAnswer: String?)
        let actionPrecedesFinalAnswer: Bool
    }

    private enum ThinkingTag: CaseIterable {
        case gemma4Channel
        case xmlThink

        var openTag: String {
            switch self {
            case .gemma4Channel: "<|channel>thought"
            case .xmlThink: "<think>"
            }
        }

        var closeTag: String {
            switch self {
            case .gemma4Channel: "<channel|>"
            case .xmlThink: "</think>"
            }
        }
    }

    private func extractThinkingBlocks(from response: String) -> (cleaned: String, thoughtParts: [String]) {
        var cleaned = ""
        var thoughtParts: [String] = []
        var cursor = response.startIndex

        while cursor < response.endIndex {
            var earliestRange: Range<String.Index>? = nil
            var matchedTag: ThinkingTag? = nil
            for tag in ThinkingTag.allCases {
                if let range = response.range(of: tag.openTag, range: cursor..<response.endIndex) {
                    if earliestRange == nil || range.lowerBound < earliestRange!.lowerBound {
                        earliestRange = range
                        matchedTag = tag
                    }
                }
            }

            guard let openRange = earliestRange, let tag = matchedTag else {
                cleaned += response[cursor...]
                break
            }

            cleaned += response[cursor..<openRange.lowerBound]
            let interiorStart = openRange.upperBound
            if let closeRange = response.range(of: tag.closeTag, range: interiorStart..<response.endIndex) {
                let interior = String(response[interiorStart..<closeRange.lowerBound])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !interior.isEmpty {
                    thoughtParts.append(interior)
                }
                cursor = closeRange.upperBound
            } else {
                let interior = String(response[interiorStart...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !interior.isEmpty {
                    thoughtParts.append(interior)
                }
                break
            }
        }

        return (cleaned: cleaned, thoughtParts: thoughtParts)
    }

    private func parseResponseDetails(_ response: String) -> ParsedResponseDetails {
        let extracted = extractThinkingBlocks(from: response)
        var action: String? = nil
        var actionInput: String? = nil
        var finalAnswer: String? = nil

        let lines = extracted.cleaned.components(separatedBy: .newlines)

        enum Section {
            case none, thought, action, actionInput, finalAnswer
        }
        var currentSection = Section.none
        var firstActionOrFinal: Section? = nil
        var thoughtLines: [String] = []
        var actionInputLines: [String] = []
        var finalAnswerLines: [String] = []

        func isObservationLine(_ line: String) -> Bool {
            var clean = line.trimmingCharacters(in: .whitespaces)
            while clean.hasPrefix("*") || clean.hasPrefix("_") || clean.hasPrefix("#") {
                clean = String(clean.dropFirst()).trimmingCharacters(in: .whitespaces)
            }
            return clean.lowercased().hasPrefix("observation:")
        }

        func normalizeTag(_ line: String) -> (Section, String)? {
            var clean = line.trimmingCharacters(in: .whitespaces)
            // Strip leading list numbers / bullets e.g. "1. ", "- "
            if let regex = try? NSRegularExpression(pattern: "^(?:\\d+\\.|[-*•])\\s*") {
                let range = NSRange(location: 0, length: clean.utf16.count)
                clean = regex.stringByReplacingMatches(in: clean, options: [], range: range, withTemplate: "")
            }
            // Strip leading markdown headers e.g. "### "
            while clean.hasPrefix("#") {
                clean = String(clean.dropFirst()).trimmingCharacters(in: .whitespaces)
            }
            // Strip leading markdown bolding e.g. "**Thought:**" -> "Thought:**"
            while clean.hasPrefix("*") || clean.hasPrefix("_") {
                clean = String(clean.dropFirst()).trimmingCharacters(in: .whitespaces)
            }

            let lower = clean.lowercased()
            if lower.hasPrefix("thought") {
                if let colonIdx = clean.firstIndex(of: ":") {
                    let rest = String(clean[clean.index(after: colonIdx)...]).trimmingCharacters(in: CharacterSet(charactersIn: "*_ `").union(.whitespaces))
                    return (.thought, rest)
                }
            } else if lower.hasPrefix("final answer") {
                if let colonIdx = clean.firstIndex(of: ":") {
                    let rest = String(clean[clean.index(after: colonIdx)...]).trimmingCharacters(in: CharacterSet(charactersIn: "*_ `").union(.whitespaces))
                    return (.finalAnswer, rest)
                }
            } else if lower.hasPrefix("action input") {
                if let colonIdx = clean.firstIndex(of: ":") {
                    let rest = String(clean[clean.index(after: colonIdx)...]).trimmingCharacters(in: CharacterSet(charactersIn: "*_ `").union(.whitespaces))
                    return (.actionInput, rest)
                }
            } else if lower.hasPrefix("action") {
                if let colonIdx = clean.firstIndex(of: ":") {
                    let rest = String(clean[clean.index(after: colonIdx)...]).trimmingCharacters(in: CharacterSet(charactersIn: "*_ `\"'").union(.whitespaces))
                    return (.action, rest)
                }
            }
            return nil
        }

        for line in lines {
            if currentSection == .actionInput && isObservationLine(line) {
                currentSection = .none
                continue
            }
            if let (section, content) = normalizeTag(line) {
                currentSection = section
                if firstActionOrFinal == nil && (section == .action || section == .finalAnswer) {
                    firstActionOrFinal = section
                }
                switch section {
                case .thought:
                    if !content.isEmpty { thoughtLines.append(content) }
                case .action:
                    action = content.trimmingCharacters(in: CharacterSet(charactersIn: "`'\" ").union(.whitespacesAndNewlines))
                case .actionInput:
                    if !content.isEmpty { actionInputLines.append(content) }
                case .finalAnswer:
                    if !content.isEmpty { finalAnswerLines.append(content) }
                case .none:
                    break
                }
            } else {
                switch currentSection {
                case .thought:
                    thoughtLines.append(line)
                case .actionInput:
                    actionInputLines.append(line)
                case .finalAnswer:
                    finalAnswerLines.append(line)
                case .action, .none:
                    break
                }
            }
        }

        var allThoughtParts = extracted.thoughtParts
        let parsedThought = thoughtLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        if !parsedThought.isEmpty {
            allThoughtParts.append(parsedThought)
        }
        let thought = allThoughtParts.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)

        if !actionInputLines.isEmpty {
            var rawInput = actionInputLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if rawInput.hasPrefix("```") {
                let subLines = rawInput.components(separatedBy: .newlines)
                let filtered = subLines.filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("```") }
                rawInput = filtered.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            }
            actionInput = rawInput
        }
        if !finalAnswerLines.isEmpty {
            finalAnswer = finalAnswerLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }

        let trimmedCleaned = extracted.cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        if finalAnswer == nil && action == nil && !trimmedCleaned.isEmpty {
            // Fallback: entire cleaned post-thought response is final answer
            finalAnswer = trimmedCleaned
        }

        return ParsedResponseDetails(
            step: (thought: thought, action: action, actionInput: actionInput, finalAnswer: finalAnswer),
            actionPrecedesFinalAnswer: firstActionOrFinal == .action
        )
    }

    /// Parses a raw LLM text response into Thought, Action, Action Input, or Final Answer components.
    ///
    /// - Parameter response: Raw output from LLM.
    /// - Returns: Extracted step tuple.
    public func parseResponse(_ response: String) -> (thought: String, action: String?, actionInput: String?, finalAnswer: String?) {
        parseResponseDetails(response).step
    }

    /// Executes the autonomous ReAct reasoning loop.
    ///
    /// - Parameters:
    ///   - query: The target user question or goal.
    ///   - llm: Async block producing model completions given a prompt.
    /// - Returns: Final answer and complete trajectory trace of agent steps.
    /// - Throws: `CancellationError` when the caller is cancelled, or `AgentError` when reasoning fails.
    public func run(
        query: String,
        llm: @escaping @Sendable (String) async throws -> String
    ) async throws -> (finalAnswer: String, trace: [AgentStep]) {
        try await run(query: query, completion: { prompt in
            Response(text: try await llm(prompt), completionInfo: nil)
        })
    }

    private func run(
        query: String,
        chatTemplate: ChatTemplate? = nil,
        maxPromptCharacters: Int? = nil,
        completion: @escaping @Sendable (String) async throws -> Response
    ) async throws -> (finalAnswer: String, trace: [AgentStep]) {
        try Task.checkCancellation()
        let stream = self.stream(
            query: query,
            chatTemplate: chatTemplate,
            maxPromptCharacters: maxPromptCharacters,
            completion: completion
        )
        var finalAnswer: String = ""
        var trajectory: [AgentStep] = []

        for await event in stream {
            try Task.checkCancellation()
            switch event {
            case .completed(let ans, let trace):
                finalAnswer = ans
                trajectory = trace
            case .error(let err):
                throw err
            default:
                break
            }
        }

        try Task.checkCancellation()
        return (finalAnswer: finalAnswer, trace: trajectory)
    }

    /// Streams real-time reasoning thoughts, tool execution states, and answer deltas.
    ///
    /// Cancelling an awaiting consumer requests producer cancellation. A pre-cancelled
    /// caller receives a finished stream. Model and tool code must cooperate with
    /// cancellation; already-started side effects cannot be undone.
    ///
    /// - Parameters:
    ///   - query: Analytical prompt or question.
    ///   - llm: Completion block generating LLM output.
    /// - Returns: An asynchronous stream of `AgentStreamEvent` values.
    public func stream(
        query: String,
        llm: @escaping @Sendable (String) async throws -> String
    ) -> AsyncStream<AgentStreamEvent> {
        stream(query: query, chatTemplate: nil, completion: { prompt in
            Response(text: try await llm(prompt), completionInfo: nil)
        })
    }

    private func buildPrompt(
        query: String,
        pastContext: String,
        trace: [AgentStep],
        template: ChatTemplate?,
        maxPromptCharacters: Int? = nil
    ) -> String {
        var toolsBlock = "Available Tools:\n"
        for (_, tool) in tools.sorted(by: { $0.key < $1.key }) {
            toolsBlock += "- Tool: \(tool.name)\n"
            toolsBlock += "  Description: \(tool.description)\n"
            let doc = tool.parameterSchema.formattedDocumentation()
            if !doc.isEmpty && doc != "None (accepts arbitrary text or empty object)." {
                toolsBlock += "  Parameters:\n\(doc)\n"
            }
        }
        let formatBlock = "Format instructions:\nThought: [reasoning]\nAction: [tool name]\nAction Input: [input]\nOr:\nThought: [reasoning]\nFinal Answer: [result]\n\n"

        func render(steps: [AgentStep]) -> String {
            var historyBlock = ""
            if !steps.isEmpty {
                historyBlock += "Previous History:\n"
                for step in steps {
                    historyBlock += "Thought: \(step.thought)\n"
                    if let act = step.action, let inp = step.actionInput {
                        historyBlock += "Action: \(act)\nAction Input: \(inp)\n"
                    }
                    if let obs = step.observation {
                        historyBlock += "Observation: \(obs)\n"
                    }
                }
            }

            if let template {
                var systemContent = "You are an autonomous AI analyst answering the user's question.\n\n"
                if !pastContext.isEmpty {
                    systemContent += pastContext
                }
                systemContent += toolsBlock + "\n" + formatBlock.trimmingCharacters(in: .newlines)

                var userContent = query
                if !historyBlock.isEmpty {
                    userContent += "\n\n" + historyBlock.trimmingCharacters(in: .newlines)
                }
                return template.render(
                    messages: [
                        .system(systemContent),
                        .user(userContent)
                    ],
                    addGenerationPrompt: true
                )
            }

            var prompt = "You are an autonomous AI analyst answering the following question: '\(query)'.\n\n"
            if !pastContext.isEmpty {
                prompt += pastContext
            }
            prompt += toolsBlock
            prompt += "\n" + formatBlock
            prompt += historyBlock
            return prompt
        }

        var trimmedTrace = trace
        var rendered = render(steps: trimmedTrace)
        guard let limit = maxPromptCharacters, limit > 0, rendered.count > limit else {
            return rendered
        }

        while rendered.count > limit, trimmedTrace.count > 1 {
            trimmedTrace.removeFirst()
            rendered = render(steps: trimmedTrace)
        }

        if rendered.count > limit, let last = trimmedTrace.last, let obs = last.observation, !obs.isEmpty {
            let overhead = rendered.count - obs.count
            let suffix = "... [truncated]"
            let allowedObs = max(0, limit - overhead - suffix.count)
            let clippedObs = allowedObs > 0 ? String(obs.prefix(allowedObs)) + suffix : String(suffix.prefix(max(0, limit - overhead)))
            let clippedStep = AgentStep(
                thought: last.thought,
                action: last.action,
                actionInput: last.actionInput,
                observation: clippedObs,
                completionInfo: last.completionInfo
            )
            rendered = render(steps: [clippedStep])
        }
        return rendered
    }

    private func stream(
        query: String,
        chatTemplate: ChatTemplate? = nil,
        maxPromptCharacters: Int? = nil,
        completion: @escaping @Sendable (String) async throws -> Response
    ) -> AsyncStream<AgentStreamEvent> {
        guard !Task.isCancelled else { return AsyncStream { $0.finish() } }
        return AsyncStream { continuation in
            let producer = Task {
                do {
                    try Task.checkCancellation()
                    // Record user input to memory if available
                    if let mem = memory {
                        do {
                            try await mem.record(content: query, role: "user", metadata: [:])
                        } catch let error as CancellationError where Task.isCancelled {
                            throw error
                        } catch {
                            continuation.yield(.warning("Memory record (user) failed: \(error.localizedDescription)"))
                        }
                    }

                    var trace: [AgentStep] = []
                    var invocationCounts: [String: Int] = [:]
                    var pastContext = ""

                    if let mem = memory {
                        do {
                            let retrieved = try await mem.retrieveContext(query: query, limit: 5)
                            if !retrieved.isEmpty {
                                pastContext = "Relevant Long-Term Memory:\n"
                                for r in retrieved {
                                    pastContext += "- [\(r.role)]: \(r.content)\n"
                                }
                                pastContext += "\n"
                            }
                        } catch let error as CancellationError where Task.isCancelled {
                            throw error
                        } catch {
                            continuation.yield(.warning("Memory retrieval failed: \(error.localizedDescription)"))
                        }
                    }

                    for _ in 0..<maxSteps {
                        try Task.checkCancellation()
                        let prompt = buildPrompt(
                            query: query,
                            pastContext: pastContext,
                            trace: trace,
                            template: chatTemplate,
                            maxPromptCharacters: maxPromptCharacters
                        )

                        let response = try await completion(prompt)
                        try Task.checkCancellation()
                        let details = parseResponseDetails(response.text)
                        let parsed = details.step
                        let preferAction = details.actionPrecedesFinalAnswer && parsed.action != nil

                        if !parsed.thought.isEmpty {
                            continuation.yield(.thoughtDelta(parsed.thought + "\n"))
                        }

                        if !preferAction, let answer = parsed.finalAnswer {
                            continuation.yield(.answerDelta(answer))
                            let step = AgentStep(thought: parsed.thought, observation: answer, completionInfo: response.completionInfo)
                            trace.append(step)
                            if let mem = memory {
                                do {
                                    try await mem.record(content: answer, role: "assistant", metadata: [:])
                                } catch let error as CancellationError where Task.isCancelled {
                                    throw error
                                } catch {
                                    continuation.yield(.warning("Memory record (assistant) failed: \(error.localizedDescription)"))
                                }
                            }
                            try Task.checkCancellation()
                            continuation.yield(.completed(finalAnswer: answer, trajectory: trace))
                            continuation.finish()
                            return
                        }

                        guard let actName = parsed.action, let actTool = findTool(named: actName) else {
                            let unknown = parsed.action ?? "nil"
                            let available = tools.keys.sorted().joined(separator: ", ")
                            let cleanUnknown = unknown.lowercased().replacingOccurrences(of: "_", with: "").replacingOccurrences(of: "-", with: "")
                            var hint = ""
                            if let closest = tools.keys.first(where: {
                                let c = $0.lowercased().replacingOccurrences(of: "_", with: "").replacingOccurrences(of: "-", with: "")
                                return c.contains(cleanUnknown) || cleanUnknown.contains(c)
                            }) {
                                hint = " Did you mean '\(closest)'?"
                            }
                            let errorMsg = "Error: Tool '\(unknown)' not recognized.\(hint) Available tools: [\(available)]."
                            let fallbackStep = AgentStep(thought: parsed.thought, action: parsed.action, actionInput: parsed.actionInput, observation: errorMsg, completionInfo: response.completionInfo)
                            trace.append(fallbackStep)
                            continue
                        }

                        let input = parsed.actionInput ?? ""
                        let toolCallKey = "\(actTool.name)::\(input)"
                        let repeatedCount = (invocationCounts[toolCallKey] ?? 0) + 1
                        invocationCounts[toolCallKey] = repeatedCount

                        try Task.checkCancellation()
                        let callId = UUID().uuidString
                        continuation.yield(.toolCallScheduled(callId: callId, tool: actTool.name, arguments: ["input": input]))

                        if actTool.requiresApproval {
                            let req = ApprovalRequest(id: callId, toolName: actTool.name, arguments: ["input": input], explanation: "Tool execution requires confirmation.")
                            continuation.yield(.approvalRequested(req))
                            let approved: Bool
                            if let handler = approvalHandler {
                                approved = await handler(req)
                            } else {
                                // Fail closed when a tool requires approval and no handler is configured.
                                approved = false
                            }
                            try Task.checkCancellation()
                            if !approved {
                                let denialObs = "Error: Execution of tool '\(actTool.name)' was denied (approval required)."
                                let out = AgentToolOutput(text: denialObs, durationMs: 0.0)
                                continuation.yield(.toolExecutionCompleted(callId: callId, tool: actTool.name, output: out, durationMs: 0.0))
                                let step = AgentStep(thought: parsed.thought, action: actTool.name, actionInput: input, observation: denialObs, completionInfo: response.completionInfo)
                                trace.append(step)
                                continue
                            }
                        }

                        continuation.yield(.toolExecutionStarted(callId: callId, tool: actTool.name))
                        let startTime = CFAbsoluteTimeGetCurrent()
                        var obs: String
                        do {
                            let trimmedInput = input.trimmingCharacters(in: .whitespacesAndNewlines)
                            if repeatedCount >= 3 {
                                obs = "Sentry Warning: Loop detected. You invoked tool '\(actTool.name)' with identical arguments \(repeatedCount) times. Please provide your Final Answer or choose a different strategy."
                            } else if trimmedInput.hasPrefix("{") || (!actTool.parameterSchema.properties.isEmpty && (trimmedInput.contains("=") || trimmedInput.contains(":"))) {
                                switch actTool.parameterSchema.smartParseAndValidate(input: input) {
                                case .success(let args):
                                    let out = try await executeWithTimeout(timeoutSeconds: toolTimeoutSeconds, toolName: actTool.name) {
                                        try await actTool.executeStructured(arguments: args)
                                    }
                                    obs = out.text
                                case .failure(let schemaErr):
                                    obs = "Error: Malformed tool call: \(schemaErr.localizedDescription). Please correct the parameters and retry."
                                }
                            } else if !actTool.parameterSchema.properties.isEmpty {
                                // Attempt smart parsing for non-JSON input on structured tools
                                switch actTool.parameterSchema.smartParseAndValidate(input: input) {
                                case .success(let args):
                                    let out = try await executeWithTimeout(timeoutSeconds: toolTimeoutSeconds, toolName: actTool.name) {
                                        try await actTool.executeStructured(arguments: args)
                                    }
                                    obs = out.text
                                case .failure:
                                    obs = try await executeWithTimeout(tool: actTool, input: input, timeoutSeconds: toolTimeoutSeconds)
                                }
                            } else {
                                obs = try await executeWithTimeout(tool: actTool, input: input, timeoutSeconds: toolTimeoutSeconds)
                            }
                        } catch {
                            try Task.checkCancellation()
                            obs = "Error: \(error.localizedDescription)"
                        }
                        try Task.checkCancellation()
                        let duration = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
                        let out = AgentToolOutput(text: obs, durationMs: duration)
                        continuation.yield(.toolExecutionCompleted(callId: callId, tool: actTool.name, output: out, durationMs: duration))

                        let step = AgentStep(thought: parsed.thought, action: actTool.name, actionInput: input, observation: obs, completionInfo: response.completionInfo)
                        trace.append(step)
                    }

                    try Task.checkCancellation()
                    let fallbackAnswer = trace.last?.observation ?? "Max steps reached without conclusive answer."
                    continuation.yield(.completed(finalAnswer: fallbackAnswer, trajectory: trace))
                    continuation.finish()
                } catch is CancellationError where Task.isCancelled {
                    continuation.finish()
                } catch let err as AgentError {
                    continuation.yield(.error(err))
                    continuation.finish()
                } catch {
                    continuation.yield(.error(.executionFailed(error.localizedDescription)))
                    continuation.finish()
                }
            }
            continuation.onTermination = { _ in producer.cancel() }
        }
    }

    /// Executes an arbitrary async block with strict structured concurrency timeout protection.
    private func executeWithTimeout<T: Sendable>(
        timeoutSeconds: Double,
        toolName: String,
        operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        guard timeoutSeconds > 0 else {
            return try await operation()
        }

        return try await withThrowingTaskGroup(of: T.self) { group in
            group.addTask {
                try Task.checkCancellation()
                return try await operation()
            }

            group.addTask {
                let nanos = UInt64(timeoutSeconds * 1_000_000_000)
                try await Task.sleep(nanoseconds: nanos)
                throw AgentError.toolTimeout(tool: toolName, seconds: timeoutSeconds)
            }

            let result = try await group.next()!
            group.cancelAll()
            return result
        }
    }

    /// Executes an agent tool with strict structured concurrency timeout protection.
    private func executeWithTimeout(tool: any AgentTool, input: String, timeoutSeconds: Double) async throws -> String {
        try await executeWithTimeout(timeoutSeconds: timeoutSeconds, toolName: tool.name) {
            try await tool.execute(input: input)
        }
    }

    /// Resolves tool by exact or fuzzy name matching (case/punctuation-insensitive).
    /// - Parameters:
    ///   - name: The exact or fuzzy name of the tool to locate.
    /// - Returns: The matching `AgentTool` instance, or `nil` if not found.
    public func findTool(named name: String) -> (any AgentTool)? {
        let trimmed = name.trimmingCharacters(in: CharacterSet(charactersIn: "`'\" ").union(.whitespacesAndNewlines))
        if let direct = tools[trimmed] { return direct }
        let clean = trimmed.lowercased()
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: "-", with: "")
            .replacingOccurrences(of: " ", with: "")
        for (tName, tool) in tools {
            let tClean = tName.lowercased()
                .replacingOccurrences(of: "_", with: "")
                .replacingOccurrences(of: "-", with: "")
                .replacingOccurrences(of: " ", with: "")
            if tClean == clean || tClean.contains(clean) || clean.contains(tClean) {
                return tool
            }
        }
        return nil
    }

    /// Executes the ReAct reasoning cycle directly using a native `LLMModel` (e.g. `TransformerDecoder`).
    ///
    /// Models conforming to `CompletionReportingLLMModel` must finish normally with one
    /// final `.stop` record before their text is parsed or tools execute. Length,
    /// cancelled, malformed and throwing completions fail the run. Text-only models
    /// retain their existing behavior and have nil step metadata.
    /// Cancelling the caller requests producer cancellation and throws without waiting
    /// for noncooperative model or tool work to drain.
    ///
    /// - Parameters:
    ///   - query: Analytical question or directive to execute.
    ///   - model: A local LLMModel instance executing natively on Apple Silicon.
    ///   - options: Inference options (temperature, topP, maxTokens).
    ///   - chatTemplate: Optional chat template override. When `nil`, `TransformerDecoder` models
    ///     use their architecture's default chat template, while other `LLMModel` implementations
    ///     preserve plain-string prompting.
    /// - Returns: Tuple with final answer and complete reasoning step trace.
    /// - Throws: `CancellationError` when the caller is cancelled, or `AgentError` when reasoning fails.
    public func run(
        query: String,
        model: any LLMModel,
        options: LLMOptions = LLMOptions(temperature: 0.2, maxTokens: 1024),
        chatTemplate: ChatTemplate? = nil
    ) async throws -> (finalAnswer: String, trace: [AgentStep]) {
        let resolved = Self.resolveTemplateAndOptions(model: model, options: options, chatTemplate: chatTemplate)
        let maxChars = Self.maxPromptCharacters(for: model, options: resolved.options)
        return try await run(
            query: query,
            chatTemplate: resolved.template,
            maxPromptCharacters: maxChars,
            completion: { prompt in
                try await Self.generateResponse(prompt: prompt, model: model, options: resolved.options)
            }
        )
    }

    /// Streams real-time reasoning thoughts, tool execution states, and answer deltas using a native `LLMModel`.
    ///
    /// Cancelling an awaiting consumer requests producer cancellation. A pre-cancelled
    /// caller receives a finished stream. Models conforming to `CompletionReportingLLMModel`
    /// must finish normally with one final `.stop` record before their text is parsed or tools execute.
    ///
    /// - Parameters:
    ///   - query: Analytical question or directive to execute.
    ///   - model: A local LLMModel instance executing natively on Apple Silicon.
    ///   - options: Inference options (temperature, topP, maxTokens).
    ///   - chatTemplate: Optional chat template override. When `nil`, `TransformerDecoder` models
    ///     use their architecture's default chat template, while other `LLMModel` implementations
    ///     preserve plain-string prompting.
    /// - Returns: An asynchronous stream of `AgentStreamEvent` values.
    public func stream(
        query: String,
        model: any LLMModel,
        options: LLMOptions = LLMOptions(temperature: 0.2, maxTokens: 1024),
        chatTemplate: ChatTemplate? = nil
    ) -> AsyncStream<AgentStreamEvent> {
        let resolved = Self.resolveTemplateAndOptions(model: model, options: options, chatTemplate: chatTemplate)
        let maxChars = Self.maxPromptCharacters(for: model, options: resolved.options)
        return stream(
            query: query,
            chatTemplate: resolved.template,
            maxPromptCharacters: maxChars,
            completion: { prompt in
                try await Self.generateResponse(prompt: prompt, model: model, options: resolved.options)
            }
        )
    }

    private nonisolated static func resolveTemplateAndOptions(
        model: any LLMModel,
        options: LLMOptions,
        chatTemplate: ChatTemplate?
    ) -> (template: ChatTemplate?, options: LLMOptions) {
        let effectiveTemplate: ChatTemplate?
        #if canImport(MLX)
        effectiveTemplate = chatTemplate ?? (model as? TransformerDecoder)?.config.architecture.defaultChatTemplate()
        #else
        effectiveTemplate = chatTemplate
        #endif

        var effectiveOptions = options
        if let template = effectiveTemplate {
            for stop in template.defaultStopSequences where !effectiveOptions.stopSequences.contains(stop) {
                effectiveOptions.stopSequences.append(stop)
            }
        }
        for stop in ["\nObservation:", "\nObservation :"] where !effectiveOptions.stopSequences.contains(stop) {
            effectiveOptions.stopSequences.append(stop)
        }
        return (effectiveTemplate, effectiveOptions)
    }

    private nonisolated static func maxPromptCharacters(
        for model: any LLMModel,
        options: LLMOptions
    ) -> Int? {
        guard let bounded = model as? any ContextWindowReportingLLMModel, bounded.contextSize > 0 else {
            return nil
        }
        let reservedResponseTokens = min(max(0, options.maxTokens), bounded.contextSize / 2)
        let promptTokenBudget = max(256, bounded.contextSize - reservedResponseTokens)
        return promptTokenBudget * 3
    }

    private nonisolated static func generateResponse(
        prompt: String,
        model: any LLMModel,
        options: LLMOptions
    ) async throws -> Response {
        try Task.checkCancellation()
        guard let detailed = model as? any CompletionReportingLLMModel else {
            let stream = try await model.generate(prompt: prompt, options: options)
            var generated = ""
            for await token in stream {
                generated += token
            }
            try Task.checkCancellation()
            return Response(text: generated, completionInfo: nil)
        }

        var text = ""
        var info: GenerationCompletionInfo?
        for try await event in detailed.generateDetails(prompt: prompt, options: options) {
            switch event {
            case .chunk(let chunk):
                guard info == nil else {
                    throw AgentError.executionFailed("Model completion contains text after final metadata.")
                }
                text += chunk
            case .info(let completion):
                guard info == nil else {
                    throw AgentError.executionFailed("Model completion contains multiple metadata records.")
                }
                info = completion
            }
        }
        try Task.checkCancellation()
        guard let info else {
            throw AgentError.executionFailed("Model completion is missing final metadata.")
        }
        switch info.stopReason {
        case .stop:
            return Response(text: text, completionInfo: info)
        case .length(.maxTokens):
            throw AgentError.executionFailed("Model completion reached the output token limit before a stop.")
        case .length(.contextWindow):
            throw AgentError.executionFailed("Model completion reached the context limit before a stop.")
        case .cancelled:
            throw AgentError.executionFailed("Model completion was cancelled.")
        }
    }

}

import Foundation
import SwiftDataFrame

#if canImport(Observation)
import Observation
#endif

/// Classification of message roles within an interactive agent dialogue session.
public enum AgentDialogueRole: String, Sendable, Codable, Equatable {
    /// Input prompt provided by the human user.
    case user
    /// Reasoning thought generated internally by the agent.
    case thought
    /// Invocation or observed output from an agent tool.
    case tool
    /// Final formulated answer presented to the user.
    case assistant
    /// System alert or error notice.
    case system
}

/// A structured message displayed in reactive SwiftUI chat interfaces like `AgentDialogueView`.
public struct AgentDialogueMessage: Sendable, Identifiable, Equatable {
    /// Unique message identifier.
    public let id: UUID
    /// Functional dialogue role.
    public let role: AgentDialogueRole
    /// Textual payload of the message.
    public var content: String
    /// Associated tool identifier if this message represents tool activity.
    public let toolName: String?
    /// Wall-clock latency of the tool invocation in milliseconds, if applicable.
    public let toolDurationMs: Double?
    /// Creation timestamp.
    public let timestamp: Date

    /// Initializes a dialogue message.
    ///
    /// - Parameters:
    ///   - id: Unique message UUID. Default is generated.
    ///   - role: Role classification.
    ///   - content: Text payload.
    ///   - toolName: Tool name if applicable.
    ///   - toolDurationMs: Execution latency if applicable.
    ///   - timestamp: Message timestamp.
    public init(
        id: UUID = UUID(),
        role: AgentDialogueRole,
        content: String,
        toolName: String? = nil,
        toolDurationMs: Double? = nil,
        timestamp: Date = Date()
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.toolName = toolName
        self.toolDurationMs = toolDurationMs
        self.timestamp = timestamp
    }
}

#if canImport(Observation)
/// A reactive `@Observable` controller providing 60 FPS state bindings for SwiftUI chat and dialogue views.
@Observable
@MainActor
public final class AgentDialogueController {
    /// Chronological list of dialogue messages in the active session.
    public var messages: [AgentDialogueMessage] = []

    /// Flag indicating whether the agent is currently reasoning or executing a tool.
    public var isThinking: Bool = false

    /// Currently running tool name, or `nil` if idle.
    public var activeToolName: String? = nil

    /// Pending human-in-the-loop approval ticket requiring user confirmation.
    public var pendingApproval: ApprovalRequest? = nil

    /// Current session error message, if any.
    public var errorMessage: String? = nil

    private var approvalContinuation: CheckedContinuation<Bool, Never>?
    private var activeSendTask: Task<Void, Never>?
    private var sessionGeneration: UInt64 = 0

    /// Initializes an empty dialogue controller.
    public init() {}

    /// Creates an approval handler closure suitable for `ReActAgent` that surfaces requests via
    /// ``pendingApproval`` and suspends until ``respondToApproval(requestID:approved:)`` or
    /// ``respondToApproval(approved:)`` is called.
    ///
    /// Both `pendingApproval` and its continuation are registered atomically on the main actor so
    /// immediate responses never race ahead of continuation registration (`AG-01`).
    ///
    /// - Returns: A `@Sendable` async approval handler bound to this controller.
    public func makeApprovalHandler() -> (@Sendable (ApprovalRequest) async -> Bool) {
        return { [weak self] request in
            return await withCheckedContinuation { continuation in
                Task { @MainActor [weak self] in
                    guard let self else {
                        continuation.resume(returning: false)
                        return
                    }
                    // Fail closed any previously superseded request.
                    if let existing = self.approvalContinuation {
                        self.approvalContinuation = nil
                        existing.resume(returning: false)
                    }
                    // Atomically register continuation before/with publishing pendingApproval.
                    self.approvalContinuation = continuation
                    self.pendingApproval = request
                }
            }
        }
    }

    /// Resolves the pending human-in-the-loop approval request only if its ID matches `requestID`.
    ///
    /// Stale responses targeting an older or already-resolved request ID are ignored (`AG-02`).
    ///
    /// - Parameters:
    ///   - requestID: Identifier of the ``ApprovalRequest`` being answered.
    ///   - approved: `true` to allow the pending tool call, or `false` to deny it.
    public func respondToApproval(requestID: String, approved: Bool) {
        guard pendingApproval?.id == requestID else { return }
        pendingApproval = nil
        if let continuation = approvalContinuation {
            approvalContinuation = nil
            continuation.resume(returning: approved)
        }
    }

    /// Resolves the currently pending human-in-the-loop approval request.
    ///
    /// Prefer ``respondToApproval(requestID:approved:)`` to guard against stale UI responses.
    ///
    /// - Parameter approved: `true` to allow the pending tool call, or `false` to deny it.
    public func respondToApproval(approved: Bool) {
        guard let currentID = pendingApproval?.id else {
            if let continuation = approvalContinuation {
                approvalContinuation = nil
                continuation.resume(returning: false)
            }
            return
        }
        respondToApproval(requestID: currentID, approved: approved)
    }

    /// Appends a new user message and processes it through the autonomous agent streaming pipeline.
    ///
    /// - Parameters:
    ///   - userQuery: The input prompt entered by the user.
    ///   - agent: The target `ReActAgent` instance.
    ///   - llm: Completion block generating language model tokens.
    public func send(
        userQuery: String,
        agent: ReActAgent,
        llm: @escaping @Sendable (String) async throws -> String
    ) async {
        let trimmed = userQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let generation = sessionGeneration
        errorMessage = nil
        messages.append(AgentDialogueMessage(role: .user, content: trimmed))
        isThinking = true
        activeToolName = nil

        let task = Task { @MainActor [weak self] in
            let stream = await agent.stream(query: trimmed, llm: llm)

            for await event in stream {
                guard let self, self.sessionGeneration == generation, !Task.isCancelled else {
                    return
                }
                switch event {
                case .thoughtDelta(let delta):
                    if let lastIdx = self.messages.indices.last, self.messages[lastIdx].role == .thought {
                        self.messages[lastIdx].content += delta
                    } else {
                        self.messages.append(AgentDialogueMessage(role: .thought, content: delta))
                    }

                case .toolCallScheduled(_, let tool, _):
                    self.activeToolName = tool

                case .toolExecutionStarted(_, let tool):
                    self.activeToolName = tool

                case .toolExecutionCompleted(_, let tool, let output, let durationMs):
                    self.activeToolName = nil
                    self.messages.append(
                        AgentDialogueMessage(
                            role: .tool,
                            content: output.text,
                            toolName: tool,
                            toolDurationMs: durationMs
                        )
                    )

                case .answerDelta(let delta):
                    self.activeToolName = nil
                    if let lastIdx = self.messages.indices.last, self.messages[lastIdx].role == .assistant {
                        self.messages[lastIdx].content += delta
                    } else {
                        self.messages.append(AgentDialogueMessage(role: .assistant, content: delta))
                    }

                case .approvalRequested(let req):
                    self.pendingApproval = req

                case .completed(let finalAnswer, _):
                    self.isThinking = false
                    self.activeToolName = nil
                    if !self.messages.contains(where: { $0.role == .assistant && $0.content == finalAnswer }) {
                        self.messages.append(AgentDialogueMessage(role: .assistant, content: finalAnswer))
                    }

                case .warning(let message):
                    self.messages.append(AgentDialogueMessage(role: .system, content: "Warning: \(message)"))

                case .error(let err):
                    self.isThinking = false
                    self.activeToolName = nil
                    self.errorMessage = err.localizedDescription
                    self.messages.append(AgentDialogueMessage(role: .system, content: "Error: \(err.localizedDescription)"))
                }
            }

            if let self, self.sessionGeneration == generation {
                self.isThinking = false
                self.activeToolName = nil
            }
        }
        activeSendTask = task
        await task.value
        if sessionGeneration == generation {
            activeSendTask = nil
        }
    }

    /// Cancels any active streaming send task, clears all messages, and resets dialogue state.
    public func clear() {
        sessionGeneration &+= 1
        activeSendTask?.cancel()
        activeSendTask = nil
        messages.removeAll()
        isThinking = false
        activeToolName = nil
        respondToApproval(approved: false)
        errorMessage = nil
    }
}
#endif

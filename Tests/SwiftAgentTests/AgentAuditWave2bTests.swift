import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftAgent

#if canImport(Observation)
@Suite("SwiftAgent Wave 2b Audit Regression Tests (AG-01, AG-02, clear/sessionID)", .timeLimit(.minutes(1)))
struct AgentAuditWave2bTests {

    @MainActor
    private static func waitUntil(
        timeout: Duration = .seconds(5),
        condition: @MainActor () -> Bool
    ) async -> Bool {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: timeout)
        while !condition() {
            if clock.now >= deadline { return false }
            try? await Task.sleep(for: .milliseconds(5))
        }
        return true
    }

    @Test("AG-01: Immediate respondToApproval when pendingApproval appears resolves continuation cleanly")
    @MainActor
    func testAG01AtomicApprovalRegistration() async {
        let controller = AgentDialogueController()
        defer { controller.clear() }
        let handler = controller.makeApprovalHandler()
        let req = ApprovalRequest(toolName: "danger_tool", arguments: ["k": "1"], explanation: "high impact")

        let approvalTask = Task {
            await handler(req)
        }

        let appeared = await Self.waitUntil { controller.pendingApproval?.id == req.id }
        #expect(appeared, "pendingApproval did not appear before timeout")
        guard appeared else {
            controller.clear()
            return
        }
        controller.respondToApproval(requestID: req.id, approved: true)
        let decision = await approvalTask.value
        #expect(decision == true)
        #expect(controller.pendingApproval == nil)
    }

    @Test("AG-02: Stale respondToApproval(requestID:approved:) does not resume a newer approval request")
    @MainActor
    func testAG02RequestIDBoundApproval() async {
        let controller = AgentDialogueController()
        defer { controller.clear() }
        let handler = controller.makeApprovalHandler()
        let reqA = ApprovalRequest(toolName: "tool_a", arguments: [:], explanation: "first")
        let reqB = ApprovalRequest(toolName: "tool_b", arguments: [:], explanation: "second")

        let taskA = Task { await handler(reqA) }
        let appearedA = await Self.waitUntil { controller.pendingApproval?.id == reqA.id }
        #expect(appearedA, "reqA did not appear before timeout")
        guard appearedA else { return }

        // Supersede A with B; A must fail closed (false).
        let taskB = Task { await handler(reqB) }
        let appearedB = await Self.waitUntil { controller.pendingApproval?.id == reqB.id }
        #expect(appearedB, "reqB did not appear before timeout")
        guard appearedB else { return }
        #expect(await taskA.value == false)

        // Responding with stale ID A must be ignored and leave B pending.
        controller.respondToApproval(requestID: reqA.id, approved: true)
        #expect(controller.pendingApproval?.id == reqB.id)

        // Responding with B's ID resolves B.
        controller.respondToApproval(requestID: reqB.id, approved: true)
        #expect(await taskB.value == true)
        #expect(controller.pendingApproval == nil)
    }

    @Test("Round 3 2.1: clear() cancels active send() and prevents stale events from repopulating messages")
    @MainActor
    func testClearCancelsSendAndDropsStaleEvents() async {
        let controller = AgentDialogueController()
        defer { controller.clear() }
        let agent = ReActAgent(tools: [], maxSteps: 2)

        let sendTask = Task { @MainActor in
            await controller.send(userQuery: "hello", agent: agent) { _ in
                try? await Task.sleep(for: .milliseconds(50))
                return "Thought: thinking\nFinal Answer: stale answer"
            }
        }

        _ = await Self.waitUntil { controller.isThinking }
        controller.clear()
        await sendTask.value

        #expect(controller.messages.isEmpty)
        #expect(!controller.isThinking)
        #expect(controller.activeToolName == nil)
        #expect(controller.errorMessage == nil)
    }
}
#endif

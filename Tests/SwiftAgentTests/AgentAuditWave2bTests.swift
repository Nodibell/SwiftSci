import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftAgent

#if canImport(Observation)
@Suite("SwiftAgent Wave 2b Audit Regression Tests (AG-01, AG-02, clear/sessionID)")
struct AgentAuditWave2bTests {

    @Test("AG-01: Immediate respondToApproval when pendingApproval appears resolves continuation cleanly")
    @MainActor
    func testAG01AtomicApprovalRegistration() async {
        let controller = AgentDialogueController()
        let handler = controller.makeApprovalHandler()
        let req = ApprovalRequest(toolName: "danger_tool", arguments: ["k": "1"], explanation: "high impact")

        let approvalTask = Task {
            await handler(req)
        }

        // Spin briefly until pendingApproval is published; continuation MUST already be registered.
        for _ in 0..<200 {
            if controller.pendingApproval?.id == req.id { break }
            await Task.yield()
        }
        #expect(controller.pendingApproval?.id == req.id)
        controller.respondToApproval(requestID: req.id, approved: true)
        let decision = await approvalTask.value
        #expect(decision == true)
        #expect(controller.pendingApproval == nil)
    }

    @Test("AG-02: Stale respondToApproval(requestID:approved:) does not resume a newer approval request")
    @MainActor
    func testAG02RequestIDBoundApproval() async {
        let controller = AgentDialogueController()
        let handler = controller.makeApprovalHandler()
        let reqA = ApprovalRequest(toolName: "tool_a", arguments: [:], explanation: "first")
        let reqB = ApprovalRequest(toolName: "tool_b", arguments: [:], explanation: "second")

        let taskA = Task { await handler(reqA) }
        for _ in 0..<200 {
            if controller.pendingApproval?.id == reqA.id { break }
            await Task.yield()
        }
        #expect(controller.pendingApproval?.id == reqA.id)

        // Supersede A with B; A must fail closed (false).
        let taskB = Task { await handler(reqB) }
        for _ in 0..<200 {
            if controller.pendingApproval?.id == reqB.id { break }
            await Task.yield()
        }
        #expect(controller.pendingApproval?.id == reqB.id)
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
        let agent = ReActAgent(tools: [], maxSteps: 2)

        let sendTask = Task { @MainActor in
            await controller.send(userQuery: "hello", agent: agent) { _ in
                try? await Task.sleep(for: .milliseconds(50))
                return "Thought: thinking\nFinal Answer: stale answer"
            }
        }

        for _ in 0..<100 {
            if controller.isThinking { break }
            await Task.yield()
        }
        controller.clear()
        await sendTask.value

        #expect(controller.messages.isEmpty)
        #expect(!controller.isThinking)
        #expect(controller.activeToolName == nil)
        #expect(controller.errorMessage == nil)
    }
}
#endif

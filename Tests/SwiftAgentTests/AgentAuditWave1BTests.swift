import Foundation
import Testing
@testable import SwiftAgent

@Suite("SwiftAgent Wave 1B Audit Regression Tests (AI-SYS-01, 08, 11)")
struct AgentAuditWave1BTests {

    private actor ExecutionCounter {
        var count = 0
        func increment() { count += 1 }
    }

    private struct ApprovalSpyTool: AgentTool {
        let name: String = "SensitiveAction"
        let description: String = "Performs a sensitive \"quoted\"\naction with \\backslash\\."
        let requiresApproval: Bool = true
        let counter: ExecutionCounter

        var parameterSchema: AgentParameterSchema {
            AgentParameterSchema(
                properties: [
                    "target": AgentParameterProperty(
                        type: "string",
                        description: "Path with \"quotes\", \\slashes\\, and\nnewlines",
                        enum: ["prod\"a", "stage\\b"]
                    )
                ],
                required: ["target"]
            )
        }

        func execute(input: String) async throws -> String {
            await counter.increment()
            return "executed:\(input)"
        }
    }

    @Test("AI-SYS-01: ReActAgent fails closed on requiresApproval tools when handler is nil or denies, and executes when approved")
    func testReActAgentApprovalGating() async throws {
        let script = [
            "Thought: Need to run sensitive action.\nAction: SensitiveAction\nAction Input: payload",
            "Thought: Done.\nFinal Answer: Finished."
        ]

        // 1. Default nil handler -> fails closed (0 executions)
        do {
            let counter = ExecutionCounter()
            let tool = ApprovalSpyTool(counter: counter)
            let agent = ReActAgent(tools: [tool], maxSteps: 3)
            let stepIdx = ExecutionCounter()
            _ = try await agent.run(query: "go") { _ in
                let idx = await stepIdx.count
                await stepIdx.increment()
                return script[min(idx, script.count - 1)]
            }
            #expect(await counter.count == 0)
        }

        // 2. Denying handler -> 0 executions
        do {
            let counter = ExecutionCounter()
            let tool = ApprovalSpyTool(counter: counter)
            let agent = ReActAgent(tools: [tool], maxSteps: 3, approvalHandler: { _ in false })
            let stepIdx = ExecutionCounter()
            _ = try await agent.run(query: "go") { _ in
                let idx = await stepIdx.count
                await stepIdx.increment()
                return script[min(idx, script.count - 1)]
            }
            #expect(await counter.count == 0)
        }

        // 3. Approving handler -> 1 execution
        do {
            let counter = ExecutionCounter()
            let tool = ApprovalSpyTool(counter: counter)
            let agent = ReActAgent(tools: [tool], maxSteps: 3, approvalHandler: { _ in true })
            let stepIdx = ExecutionCounter()
            _ = try await agent.run(query: "go") { _ in
                let idx = await stepIdx.count
                await stepIdx.increment()
                return script[min(idx, script.count - 1)]
            }
            #expect(await counter.count == 1)
        }
    }

    @Test("AI-SYS-01: MultiAgentOrchestrator enforces fail-closed approval gating in executeToolsInParallel")
    func testMultiAgentOrchestratorApprovalGating() async {
        let call = AgentToolCall(id: "c1", toolName: "SensitiveAction", arguments: "data")

        // Nil handler -> denied
        let nilCounter = ExecutionCounter()
        let orchNil = MultiAgentOrchestrator()
        await orchNil.registerTool(ApprovalSpyTool(counter: nilCounter))
        let resNil = await orchNil.executeToolsInParallel([call])
        #expect(resNil.first?.isError == true)
        #expect(await nilCounter.count == 0)

        // Approving handler -> executed once
        let okCounter = ExecutionCounter()
        let orchOK = MultiAgentOrchestrator(approvalHandler: { _ in true })
        await orchOK.registerTool(ApprovalSpyTool(counter: okCounter))
        let resOK = await orchOK.executeToolsInParallel([call])
        #expect(resOK.first?.isError == false)
        #expect(await okCounter.count == 1)
    }

    #if canImport(Observation)
    @Test("AI-SYS-01: AgentDialogueController.respondToApproval resumes pending approval continuation", .timeLimit(.minutes(1)))
    @MainActor
    func testDialogueControllerApprovalContinuation() async {
        let controller = AgentDialogueController()
        defer { controller.clear() }
        let handler = controller.makeApprovalHandler()
        let req = ApprovalRequest(id: "req-1", toolName: "SensitiveAction", arguments: [:], explanation: "Confirm")

        let approvalTask = Task {
            await handler(req)
        }
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: .seconds(5))
        while controller.pendingApproval?.id != "req-1" && clock.now < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        let appeared = controller.pendingApproval?.id == "req-1"
        #expect(appeared, "pendingApproval did not appear before timeout")
        guard appeared else { return }
        controller.respondToApproval(approved: true)
        let approved = await approvalTask.value
        #expect(approved == true)
        #expect(controller.pendingApproval == nil)
    }
    #endif

    @Test("AI-SYS-08: SemanticVectorMemory.clear() resets HNSWIndex and failed embedder leaves no orphan records")
    func testSemanticVectorMemoryClearAndAtomicRecord() async throws {
        struct EmbedFailure: Error {}

        let memory = SemanticVectorMemory { text in
            if text == "FAIL" { throw EmbedFailure() }
            if text == "fresh" { return [1.0, 0.0, 0.0, 0.0] }
            return [1.0, 0.0, 0.0, 0.0]
        }

        for i in 0..<10 {
            try await memory.record(content: "stale-\(i)", role: "user")
        }
        try await memory.clear()

        // Failing embedder must not leave orphan record in memory
        await #expect(throws: EmbedFailure.self) {
            try await memory.record(content: "FAIL", role: "user")
        }
        let afterFail = try await memory.retrieveContext(query: "fresh", limit: 1)
        #expect(afterFail.isEmpty)

        // Fresh record after clear() must be returned at top-1 without stale HNSW ghost IDs
        try await memory.record(content: "fresh", role: "user")
        let recalled = try await memory.retrieveContext(query: "fresh", limit: 1)
        #expect(recalled.count == 1)
        #expect(recalled.first?.content == "fresh")
    }

    @Test("AI-SYS-11: AgentTool.toFunctionDeclaration() produces valid JSON for quotes, backslashes, and newlines")
    func testFunctionDeclarationValidJSON() throws {
        let tool = ApprovalSpyTool(counter: ExecutionCounter())
        let decl = tool.toFunctionDeclaration()
        let paramsStr = try #require(decl["parameters"])
        let data = try #require(paramsStr.data(using: .utf8))
        let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        #expect(parsed?["type"] as? String == "object")
        let props = parsed?["properties"] as? [String: Any]
        let target = props?["target"] as? [String: Any]
        #expect(target?["description"] as? String == "Path with \"quotes\", \\slashes\\, and\nnewlines")
        #expect(target?["enum"] as? [String] == ["prod\"a", "stage\\b"])
    }
}

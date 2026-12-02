# Multi-Agent Coordination & Protocols

Orchestrate teams of specialized autonomous agents over an asynchronous message bus with concurrent parallel tool calling.

## Overview

Complex analytical and reasoning workflows are frequently error-prone when performed by a single monolithic model. Decomposing problems into specialized roles—such as **Planner**, **Analyst**, and **Critic**—drastically improves reasoning accuracy, reduces hallucinations, and permits parallelized tool execution.

`SwiftAgent` provides `MultiAgentOrchestrator` and `AgentMessageBus`, a reactive multi-agent framework built on Swift's structured concurrency primitives (`AsyncStream` and `withTaskGroup`).

## Architectural Topology

```
                         ┌───────────────────────┐
                         │   User / Prompt Task  │
                         └───────────┬───────────┘
                                     │
                                     ▼
                       ┌───────────────────────────┐
                       │      AgentMessageBus      │
                       │       (AsyncStream)       │
                       └─────────────┬─────────────┘
                                     │ Broadcasts
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
┌──────────────────┐       ┌──────────────────┐       ┌──────────────────┐
│     Planner      │       │     Analyst      │       │      Critic      │
│ Decomposes steps │       │ Queries & Models │       │ Validates logic  │
└────────┬─────────┘       └────────┬─────────┘       └────────┬─────────┘
         │                          │                          │
         └──────────────────────────┼──────────────────────────┘
                                    │ Parallel Tool Calls
                                    ▼
                     ┌─────────────────────────────┐
                     │ MultiAgentOrchestrator      │
                     │ withTaskGroup Tool Executor │
                     └──────────────┬──────────────┘
                                    │
               ┌────────────────────┴────────────────────┐
               ▼                                         ▼
      DataFrame Query Tool                      Statistical Model Tool
```

## Parallel Tool Calling

When an agent requests multiple tool executions in a single reasoning step (e.g. computing standard deviations across three columns concurrently), `MultiAgentOrchestrator.executeToolsInParallel(_:)` executes them simultaneously across available CPU cores using `withTaskGroup`.

This reduces total latency from $\sum_{i=1}^M T_i$ to $\max_{i} T_i$.

## Example Usage

```swift
import SwiftAgent
import SwiftDataFrame

// 1. Define a role by conforming to `SpecializedAgent`.
//    Production agents call an LLM in `process`; this one returns a fixed reply.
struct RoleAgent: SpecializedAgent {
    let name: String
    let role: String
    let reply: String

    func process(message: AgentMessage, context: [AgentMessage]) async throws -> AgentMessage? {
        AgentMessage(sender: name, role: role, content: reply)
    }
}

let salesData = try DataFrame(columns: [
    TypedColumn<String>(name: "department", values: ["Sales", "Engineering", "Support"]),
    TypedColumn<Double>(name: "salary", values: [82000, 128000, 61000])
])

// 2. Initialize the orchestrator (it owns an `AgentMessageBus`)
let orchestrator = MultiAgentOrchestrator(maxRounds: 5)

// 3. Register specialized agents and shared tools
await orchestrator.registerAgent(RoleAgent(name: "planner", role: "Planner", reply: "Compute variance per department."))
await orchestrator.registerAgent(RoleAgent(name: "analyst", role: "Analyst", reply: "Engineering has the highest variance."))
await orchestrator.registerAgent(RoleAgent(name: "critic", role: "Critic", reply: "Sample sizes are small; report with caution."))
await orchestrator.registerTool(DataFrameAgentTool(dataframe: salesData))

// 4. Run collaborative execution
let solution = try await orchestrator.run(
    taskPrompt: "Identify top 3 departments by salary variance and critique findings."
)
print("Consensus Answer: \(solution)")
```

## Topics

### Multi-Agent Coordination
- ``MultiAgentOrchestrator``
- ``AgentMessageBus``
- ``AgentMessage``
- ``AgentToolCall``
- ``AgentToolResult``
- ``SpecializedAgent``

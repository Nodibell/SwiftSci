# ``SwiftAgent``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Agentic REPL Execution Sandbox & RAG Summary Engine.

## Overview

`SwiftAgent` provides safe REPL execution environments and RAG context summary generators for LLM tool calling.

### Key Capabilities

- **Autonomous ReAct Agent Reasoning Loop**: `ReActAgent` orchestrating multi-step `Thought -> Action -> Action Input -> Observation -> Final Answer` reasoning trajectories, with native Apple Silicon execution via `LLMModel`.
- **Dynamic Tool Execution**: Sandboxed `DataFrameAgentTool` executing DataFrame transformations and queries, with extensible closure-based `CustomAgentTool`.
- **Command Sandbox**: `SwiftAgentEvaluator` parses a fixed DataFrame command language (`filter`, `select`, `head`, `tail`, `sample`, `rename`, `dropNulls`, `fillNulls`, …) with lineage tracking; it does not evaluate arbitrary Swift code.
- **RAG Context Summaries**: `RAGContextGenerator` creating structured prompt context from DataFrames.
- **Tool Calling Integration**: Seamless integration for local LLM agents (e.g. `SwiftLLM`).

### Example Usage

```swift
import SwiftAgent

let df = try DataFrame(columns: [
    TypedColumn<String>(name: "region", values: ["EU", "US", "APAC"]),
    TypedColumn<Double>(name: "revenue", values: [1.2, 3.4, 2.1])
])
let summary = RAGContextGenerator().generateSummary(df: df, name: "Revenue")
```

## Topics

### Guides & Tutorials
- <doc:AgenticReplAndRAG>
- <doc:MultiAgentCollaboration>

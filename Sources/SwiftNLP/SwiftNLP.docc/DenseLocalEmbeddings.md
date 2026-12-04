# Dense Local Text Embeddings & Zero-Shot Classification

Generate high-dimensional, unit-normalized semantic embeddings 100% offline on Apple Silicon and perform zero-shot classification without model training.

## Overview

Modern Retrieval-Augmented Generation (RAG), semantic vector search, and automated data categorization require fast, high-quality vector representations of text. `SwiftNLP` provides a unified architecture via ``SentenceEmbeddingProvider``, offering two distinct engine implementations:

1. **``AppleSentenceEmbeddingEngine``**: Sentence embeddings from the operating system's `NLEmbedding.sentenceEmbedding(for:)` model (dimension set by the OS model, typically 512) with Accelerate $L_2$ unit normalization.
2. **``LocalEmbeddingEngine``**: Deterministic, lightweight subword N-gram hashing projection producing customizable $D$-dimensional embeddings in microseconds with zero disk weight.

Both engines integrate seamlessly with ``ZeroShotTextClassifier`` for zero-shot text categorization and [`SwiftCluster.VectorStore`](https://nodibell.github.io/SwiftSci/documentation/swiftcluster/vectorstore/) for real-time similarity search.

```mermaid
graph TD
    Text[Raw Text / Document] --> Provider[SentenceEmbeddingProvider]
    Provider --> Apple[AppleSentenceEmbeddingEngine: NLEmbedding sentence model]
    Provider --> Hash[LocalEmbeddingEngine: Subword N-Gram Projection]
    Apple --> SIMDNorm[Accelerate vDSP L2 Unit Normalization]
    Hash --> SIMDNorm
    SIMDNorm --> NormalizedVec[Unit Vector: ||v|| = 1.0]
    NormalizedVec --> VectorStore[(SwiftCluster VectorStore / HNSW)]
    NormalizedVec --> ZeroShot[ZeroShotTextClassifier Softmax Probabilities]
```

---

## 1. Choosing an Embedding Engine

| Feature | `AppleSentenceEmbeddingEngine` | `LocalEmbeddingEngine` |
|:---|:---|:---|
| **Underlying Mechanism** | Apple Natural Language / Core ML | Subword N-Gram Hashing (FNV-1a + Signs) |
| **Embedding Dimension** | Set by the OS model (typically 512-D for English) | Configurable (e.g., 64, 128, 256, 512) |
| **Weights on Disk** | 0 MB (pre-installed system foundation model) | 0 MB (algorithmic hash projection) |
| **Semantic Awareness** | High (contextual, synonym & paraphrase aware) | Lexical / Syntactic (spelling, morphology, keyword) |
| **Relative Cost** | Higher (runs Apple's sentence-embedding model) | Lower (hashing only); neither is covered by SwiftSci's published benchmarks, so measure on your workload |
| **Best Used For** | RAG retrieval, zero-shot classification, semantic search | High-throughput deduplication, fuzzy search, memory-constrained apps |

---

## 2. Using `AppleSentenceEmbeddingEngine`

The ``AppleSentenceEmbeddingEngine`` wraps the operating system's `NLEmbedding` sentence model; its `dimension` comes from that model (typically 512 for English). Which processor the OS runs the model on is not controlled by SwiftSci. All output vectors are automatically normalized to unit length ($\|v\|_2 = 1.0$) using Accelerate SIMD operations (`vDSP_svesqD` and `vDSP_vsmulD`):

```swift
import SwiftNLP

// Initialize native Apple sentence embedder; throws when the model is unavailable on this system
let engine = try AppleSentenceEmbeddingEngine(language: .english)

// Generate a sentence embedding (engine.dimension values)
let embedding = try engine.embed("Retrieval-Augmented Generation with SwiftSci")
print("Vector length: \(embedding.count)") // typically 512

// Batch asynchronous embedding generation
let documents = [
    "Apple Accelerate provides vectorized SIMD routines.",
    "Metal Performance Shaders accelerate tensor operations.",
    "SwiftData provides declarative SQLite persistence."
]
let batchVectors = try await engine.embedBatch(documents)
```

---

## 3. Using `LocalEmbeddingEngine`

For memory-constrained environments or extreme throughput requirements, ``LocalEmbeddingEngine`` computes embeddings via subword character n-gram projections without model weights:

```swift
import SwiftNLP

// Initialize with custom dimensionality (default: 128)
let fastEngine = LocalEmbeddingEngine(dimension: 128)

// Synchronous and asynchronous embedding
let vector = fastEngine.embed("Fast in-memory hashing projection")
let batch = try await fastEngine.embedBatch(["Document A", "Document B"])
```

---

## 4. Measuring Semantic Similarity

Because all embeddings produced by `SentenceEmbeddingProvider` are unit-normalized, the **Cosine Similarity** between two vectors $u$ and $v$ is mathematically identical to their direct **Dot Product**:

$$\text{CosineSimilarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = u \cdot v$$

Calculate cosine similarity at native memory speeds using Apple Accelerate:

```swift
import Accelerate

func cosineSimilarity(_ a: [Double], _ b: [Double]) -> Double {
    guard a.count == b.count, !a.isEmpty else { return 0.0 }
    var dot: Double = 0.0
    vDSP_dotprD(a, 1, b, 1, &dot, vDSP_Length(a.count))
    return dot
}

let engine = try AppleSentenceEmbeddingEngine(language: .english)
let queryVec = try engine.embed("Vector mathematics on Mac")
let docVec = try engine.embed("Apple Accelerate linear algebra")
let similarity = cosineSimilarity(queryVec, docVec)
print("Semantic similarity score: \(similarity)")
```

---

## 5. Zero-Shot Text Classification

Classify arbitrary text documents into dynamic candidate categories on the fly without training a classifier or labeling training sets:

```swift
import SwiftNLP

// Initialize classifier with Apple embeddings
let classifier = ZeroShotTextClassifier(
    embeddingProvider: try AppleSentenceEmbeddingEngine(language: .english),
    hypothesisTemplate: "This text is about {}."
)

// Single-label classification (Softmax distribution)
let result = try await classifier.classify(
    text: "The patient presented with elevated systolic pressure and sinus tachycardia.",
    candidateLabels: ["Cardiology", "Astronomy", "Sports", "Politics"],
    multiLabel: false
)

print("Top label: \(result.predictedLabel) (confidence: \(result.scores[result.predictedLabel] ?? 0))")
for (label, score) in result.scores {
    print("  • \(label): \(String(format: "%.3f", score))")
}
```

### Multi-Label Classification

For documents that can belong to multiple categories simultaneously, set `multiLabel: true` to compute independent sigmoid activations:

<!-- docc-snippet-setup
let classifier = ZeroShotTextClassifier(embeddingProvider: try AppleSentenceEmbeddingEngine(language: .english))
-->
```swift
let multiResult = try await classifier.classify(
    text: "Quarterly corporate earnings and federal interest rate decisions.",
    candidateLabels: ["Finance", "Government", "Culinary", "Gaming"],
    multiLabel: true
)
```

---

## 6. DataFrame Zero-Shot Categorization

Classify entire columns of tabular data directly within a [`SwiftDataFrame`](https://nodibell.github.io/SwiftSci/documentation/swiftdataframe/) using `zeroShotClassify`:

```swift
import SwiftDataFrame
import SwiftNLP

let feedbackDF = try DataFrame(columns: [
    TypedColumn(name: "FeedbackID", values: [1, 2, 3]),
    TypedColumn(name: "ReviewText", values: [
        "The app crashed when opening the PDF export screen.",
        "Monthly subscription pricing is too expensive.",
        "Smooth navigation and beautiful dark mode aesthetics."
    ])
])

// Classify ReviewText column into sentiment and topic categories
let classifiedDF = try await feedbackDF.zeroShotClassify(
    column: "ReviewText",
    candidateLabels: ["Bug Report", "Pricing", "User Interface"],
    targetColumn: "Category"
)

print(classifiedDF.head())
```

---

## Topics

### Embedding Engine Types
- ``SentenceEmbeddingProvider``
- ``AppleSentenceEmbeddingEngine``
- ``LocalEmbeddingEngine``

### Zero-Shot Classification
- ``ZeroShotTextClassifier``
- ``ZeroShotClassificationResult``

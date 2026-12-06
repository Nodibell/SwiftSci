// The benchmark worker measures MLX and Core ML workloads; it needs the MLX trait.
#if canImport(MLX) && os(macOS)
import Foundation
import SwiftOptimize
import SwiftSciBenchmarkSupport

/// Multiclass one-vs-rest ROC/PR input; the payload carries no expected answers.
struct OVRMetricsInput: Decodable {
  let operation: String
  let labels: [Int]
  let probabilities: [[Double]]
  let classes: [Int]?
  let curve_classes: [Int]

  static func decode(_ data: Data, rows: Int) throws -> Self {
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      Set(object.keys) == ["operation", "labels", "probabilities", "classes", "curve_classes"]
    else { throw BenchmarkFailure("Unexpected metric input fields") }
    let input = try JSONDecoder().decode(Self.self, from: data)
    guard input.operation == "multiclass-ovr-metrics", rows >= 2, input.labels.count == rows,
      input.probabilities.count == rows, let width = input.probabilities.first?.count, width >= 2,
      input.probabilities.allSatisfy({ $0.count == width && $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 } }),
      input.classes.map({ $0.count == width && Set($0).count == width && $0 == $0.sorted() }) ?? true,
      Set(input.labels).isSubset(of: input.classes ?? Array(0..<width)),
      !input.curve_classes.isEmpty, Set(input.curve_classes).count == input.curve_classes.count,
      input.curve_classes.allSatisfy({ (0..<width).contains($0) })
    else { throw BenchmarkFailure("Invalid multiclass metric input dimensions or values") }
    return input
  }
}

extension Worker {
  @inline(never) static func executeOVRMetrics(_ input: OVRMetricsInput) throws -> Output {
    let y = input.labels, p = input.probabilities, classes = input.classes
    let columns = classes ?? Array(0..<p[0].count)
    let averages: [MulticlassAveraging] = [.macro, .weighted, .micro]
    var output = columns.map(Double.init)
    output += averages.map { Metrics.rocAUC(yTrue: y, probabilities: p, classes: classes, average: $0) }
    output += averages.map { Metrics.averagePrecision(yTrue: y, probabilities: p, classes: classes, average: $0) }
    for perClass in [Metrics.rocAUCPerClass(yTrue: y, probabilities: p, classes: classes),
                     Metrics.averagePrecisionPerClass(yTrue: y, probabilities: p, classes: classes)] {
      guard perClass.count == columns.count else { throw BenchmarkFailure("Per-class metric count differs") }
      // Undefined (NaN) per-class scores are encoded as (defined 0, value 0) so the output stays finite.
      output += perClass.map { $0.isNaN ? 0 : 1 } + perClass.map { $0.isNaN ? 0 : $0 }
    }
    for index in input.curve_classes {
      let curve = Metrics.rocCurve(yTrue: y, probabilities: p, classIndex: index, classes: classes)
      output.append(Double(curve.count))
      guard !curve.isEmpty else { continue }
      guard curve[0].threshold == .infinity, curve.dropFirst().allSatisfy({ $0.threshold.isFinite }) else {
        throw BenchmarkFailure("ROC curve must start at a single +infinity threshold")
      }
      output += curve.map(\.fpr) + curve.map(\.tpr) + curve.dropFirst().map(\.threshold)
    }
    guard output.allSatisfy(\.isFinite) else { throw BenchmarkFailure("A defined multiclass metric is not finite") }
    return .values(output)
  }
}
#endif // canImport(MLX)

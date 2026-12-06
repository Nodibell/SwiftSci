// The benchmark worker measures MLX and Core ML workloads; it needs the MLX trait.
#if canImport(MLX) && os(macOS)
import CoreML
import CryptoKit
import Darwin
import Foundation
import SwiftML
import SwiftNLP
import SwiftPreprocessing
import SwiftSciBenchmarkSupport
import SwiftWorkflow

// MARK: - Inputs

/// Persisted classification pipeline input; missing feature values are JSON `null`. No expected answers.
struct ClassificationWorkflowInput: Decodable {
  let operation: String
  let route: String
  let feature_names: [String]
  let train_ids: [Int64]
  let train_features: [[Double?]]
  let train_targets: [Int]
  let heldout_ids: [Int64]
  let heldout_features: [[Double?]]
  let max_depth: Int
  let min_samples_split: Int

  static func decode(_ data: Data, rows: Int) throws -> Self {
    let keys: Set<String> = ["operation", "route", "feature_names", "train_ids", "train_features", "train_targets",
                             "heldout_ids", "heldout_features", "max_depth", "min_samples_split"]
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any], Set(object.keys) == keys else {
      throw BenchmarkFailure("Unexpected classification workflow fields")
    }
    let p = try JSONDecoder().decode(Self.self, from: data)
    let width = p.feature_names.count
    let all = p.train_features + p.heldout_features
    guard p.operation == "persisted-classification", ["fit", "artifact", "coreml"].contains(p.route),
      (4...128).contains(rows), p.train_features.count == rows, p.train_targets.count == rows,
      p.train_ids.count == rows, (1...128).contains(p.heldout_features.count),
      p.heldout_ids.count == p.heldout_features.count, (2...8).contains(width), Set(p.feature_names).count == width,
      all.allSatisfy({ $0.count == width && $0.allSatisfy { $0.map { $0.isFinite && abs($0) <= 10000 } ?? true } }),
      (0..<width).allSatisfy({ j in p.train_features.contains { $0[j] != nil } }),
      Set(p.train_targets).count >= 2, p.train_targets.allSatisfy({ $0 >= 0 }),
      Set(p.train_ids + p.heldout_ids).count == rows + p.heldout_ids.count,
      (1...6).contains(p.max_depth), (2...rows).contains(p.min_samples_split)
    else { throw BenchmarkFailure("Invalid classification workflow partitions or values") }
    return p
  }
}

/// Fresh-process estimator persistence input. No expected answers.
struct EstimatorPersistenceInput: Decodable {
  let operation: String
  let estimator: String
  let features: [[Double]]
  let targets: [Double]
  let query: [[Double]]

  static let estimators: Set<String> = ["linear-svc", "hist-gradient-boosting-classifier",
    "hist-gradient-boosting-regressor", "calibrated-classifier", "mlp-classifier", "one-vs-rest-classifier",
    "naive-bayes-classifier", "complement-naive-bayes-classifier"]

  static func decode(_ data: Data, rows: Int) throws -> Self {
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      Set(object.keys) == ["operation", "estimator", "features", "targets", "query"]
    else { throw BenchmarkFailure("Unexpected estimator persistence fields") }
    let p = try JSONDecoder().decode(Self.self, from: data)
    guard p.operation == "persisted-estimator", estimators.contains(p.estimator), (8...256).contains(rows),
      p.features.count == rows, p.targets.count == rows, (1...64).contains(p.query.count),
      let width = p.features.first?.count, (1...16).contains(width),
      (p.features + p.query).allSatisfy({ $0.count == width && $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1000 } }),
      p.targets.allSatisfy(\.isFinite)
    else { throw BenchmarkFailure("Invalid estimator persistence input") }
    return p
  }
}

// MARK: - Fresh-process protocol

struct PersistedModelReloadRequest: Codable {
  let operation: String
  let route: String
  let model_path: String
  let model_sha256: String
  let feature_names: [String]
  let features: [[Double?]]
  let classes: [Int]
  let parent_pid: Int
}

struct PersistedModelReloadResponse: Codable {
  let pid: Int
  let model_sha256: String
  let predictions: [UInt64]
  let probabilities: [UInt64]
  let error: String?
}

private func sha256(_ url: URL) throws -> String {
  SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
}

private func nanFilled(_ rows: [[Double?]]) -> [[Double]] { rows.map { $0.map { $0 ?? .nan } } }

/// Runs `--persisted-model-reload` in a new worker process and returns its validated response.
private func reloadInFreshProcess(_ request: PersistedModelReloadRequest, directory: URL) async throws
  -> PersistedModelReloadResponse
{
  let requestURL = directory.appendingPathComponent("reload-request.json")
  let responseURL = directory.appendingPathComponent("reload-response.json")
  try JSONEncoder().encode(request).write(to: requestURL)
  let process = Process()
  process.executableURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
  process.arguments = ["--persisted-model-reload", requestURL.path, responseURL.path]
  let logURL = directory.appendingPathComponent("reload.log")
  FileManager.default.createFile(atPath: logURL.path, contents: nil)
  let log = try FileHandle(forWritingTo: logURL)
  defer { try? log.close() }
  process.standardOutput = log; process.standardError = log
  try process.run()
  let deadline = Date().addingTimeInterval(60)
  while process.isRunning && Date() < deadline { try await Task.sleep(for: .milliseconds(25)) }
  if process.isRunning {
    kill(process.processIdentifier, SIGKILL)
    process.waitUntilExit()
    throw BenchmarkFailure("Fresh-process reload timed out")
  }
  process.waitUntilExit()
  let response = try JSONDecoder().decode(PersistedModelReloadResponse.self, from: Data(contentsOf: responseURL))
  guard process.terminationStatus == 0, response.error == nil,
    response.pid == Int(process.processIdentifier), response.pid != Int(getpid()),
    response.model_sha256 == request.model_sha256
  else { throw BenchmarkFailure("Fresh-process \(request.route) reload failed: \(response.error ?? "invalid response")") }
  return response
}

// MARK: - Persisted classification pipeline

extension ClassificationWorkflowInput {
  func execute(directory: URL) async throws -> [Double] {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let train = nanFilled(train_features), query = nanFilled(heldout_features)
    let tree = DecisionTreeClassifier(maxDepth: max_depth, minSamplesSplit: min_samples_split, criterion: .gini)
    let pipeline = ClassificationPipeline(transformers: [Imputer(strategy: .mean), StandardScaler()], estimator: tree)
    try await pipeline.fit(features: train, targets: train_targets.map(Double.init))
    guard let imputer = pipeline.transformers.first as? Imputer, let statistics = imputer.statistics,
      let scaler = pipeline.transformers.last as? StandardScaler, pipeline.transformers.count == 2,
      let mean = scaler.mean, let std = scaler.std
    else { throw BenchmarkFailure("Missing fitted pipeline state") }
    let classes = await tree.classes
    let trainLabels = try await pipeline.predict(features: train)
    let labels = try await pipeline.predict(features: query)
    let probabilities = try await pipeline.predictProbability(features: query)
    guard probabilities.count == query.count, probabilities.allSatisfy({ $0.count == classes.count }) else {
      throw BenchmarkFailure("Invalid probability dimensions")
    }
    var output = [Double(train.count), Double(query.count), Double(feature_names.count)]
    output += statistics + mean + std + classes + trainLabels.map(Double.init) + labels.map(Double.init)
    output += probabilities.flatMap { $0 }
    guard let after = pipeline.transformers.first as? Imputer, after.statistics == statistics,
      let afterScaler = pipeline.transformers.last as? StandardScaler, afterScaler.mean == mean,
      afterScaler.std == std, await tree.classes == classes
    else { throw BenchmarkFailure("Prediction mutated fitted state") }
    try JSONEncoder().encode(output).write(to: directory.appendingPathComponent("before-reload.json"))
    if route != "fit" {
      let modelURL = directory.appendingPathComponent(route == "artifact" ? "pipeline.json" : "pipeline.mlmodel")
      if route == "artifact" {
        try await pipeline.save(to: modelURL)
        let artifact = try PipelineArtifact.read(from: modelURL)
        guard artifact.formatVersion == PipelineArtifact.currentFormatVersion, artifact.formatVersion == 1,
          artifact.kind == .classification, artifact.steps.count == 2
        else { throw BenchmarkFailure("Saved PipelineArtifact has an unexpected version, kind or step count") }
      } else {
        try await pipeline.writeCoreML(to: modelURL, featureNames: feature_names, outputName: "label")
      }
      let request = PersistedModelReloadRequest(operation: operation, route: route, model_path: modelURL.path,
        model_sha256: try sha256(modelURL), feature_names: feature_names, features: heldout_features,
        classes: classes.map { Int($0) }, parent_pid: Int(getpid()))
      let response = try await reloadInFreshProcess(request, directory: directory)
      guard response.predictions.count == query.count, response.probabilities.count == query.count * classes.count
      else { throw BenchmarkFailure("Reloaded output shape differs") }
      output += response.predictions.map(Double.init(bitPattern:)) + response.probabilities.map(Double.init(bitPattern:))
    }
    output.append(1)
    try JSONEncoder().encode(output).write(to: directory.appendingPathComponent("actual.json"))
    return output
  }
}

// MARK: - Estimator persistence

private enum PersistedEstimator {
  case classifier(any ClassifierEstimator)
  case regressor(HistGradientBoostingRegressor)

  static func make(_ name: String) throws -> Self {
    switch name {
    case "linear-svc": return .classifier(LinearSVC(C: 1.0, device: .cpu))
    case "hist-gradient-boosting-classifier":
      return .classifier(try HistGradientBoostingClassifier(nEstimators: 20, maxDepth: 3, minSamplesLeaf: 4, randomState: 7))
    case "hist-gradient-boosting-regressor":
      return .regressor(try HistGradientBoostingRegressor(nEstimators: 20, maxDepth: 3, minSamplesLeaf: 4))
    case "calibrated-classifier": return .classifier(CalibratedClassifier(baseEstimator: LinearSVC(C: 1.0, device: .cpu)))
    case "mlp-classifier":
      return .classifier(MLPClassifier(hiddenLayerSizes: [8], maxIter: 30, seed: 7, requestedDevice: .cpu))
    case "one-vs-rest-classifier": return .classifier(OneVsRestClassifier(numClasses: 3))
    case "naive-bayes-classifier": return .classifier(NaiveBayesClassifier(alpha: 1.0))
    case "complement-naive-bayes-classifier": return .classifier(ComplementNaiveBayesClassifier(alpha: 1.0))
    default: throw BenchmarkFailure("Unknown persisted estimator \(name)")
    }
  }

  static func load(_ name: String, from url: URL) throws -> Self {
    switch name {
    case "linear-svc": return .classifier(try LinearSVC.load(from: url))
    case "hist-gradient-boosting-classifier": return .classifier(try HistGradientBoostingClassifier.load(from: url))
    case "hist-gradient-boosting-regressor": return .regressor(try HistGradientBoostingRegressor.load(from: url))
    case "calibrated-classifier": return .classifier(try CalibratedClassifier.load(from: url))
    case "mlp-classifier": return .classifier(try MLPClassifier.load(from: url))
    case "one-vs-rest-classifier": return .classifier(try OneVsRestClassifier.load(from: url))
    case "naive-bayes-classifier": return .classifier(try NaiveBayesClassifier.load(from: url))
    case "complement-naive-bayes-classifier": return .classifier(try ComplementNaiveBayesClassifier.load(from: url))
    default: throw BenchmarkFailure("Unknown persisted estimator \(name)")
    }
  }

  func save(to url: URL) async throws {
    switch self {
    case .regressor(let model): try await model.save(to: url)
    case .classifier(let model):
      switch model {
      case let m as LinearSVC: try await m.save(to: url)
      case let m as HistGradientBoostingClassifier: try await m.save(to: url)
      case let m as CalibratedClassifier: try await m.save(to: url)
      case let m as MLPClassifier: try await m.save(to: url)
      case let m as OneVsRestClassifier: try await m.save(to: url)
      case let m as NaiveBayesClassifier: try await m.save(to: url)
      case let m as ComplementNaiveBayesClassifier: try await m.save(to: url)
      default: throw BenchmarkFailure("Estimator has no save(to:)")
      }
    }
  }

  func fit(_ x: [[Double]], _ y: [Double]) async throws {
    switch self {
    case .classifier(let model): try await model.fit(features: x, targets: y)
    case .regressor(let model): try await model.fit(features: x, targets: y)
    }
  }

  /// Predictions and row-major class probabilities (empty for a regressor).
  func outputs(_ query: [[Double]]) async throws -> ([Double], [Double]) {
    switch self {
    case .classifier(let model):
      let labels = try await model.predict(features: query)
      let probabilities = try await model.predictProbability(features: query)
      return (labels.map(Double.init), probabilities.flatMap { $0 })
    case .regressor(let model):
      return (try await model.predict(features: query), [])
    }
  }
}

extension EstimatorPersistenceInput {
  func execute(directory: URL) async throws -> [Double] {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let model = try PersistedEstimator.make(estimator)
    try await model.fit(features, targets)
    let (predictions, probabilities) = try await model.outputs(query)
    let classifier: Bool
    if case .classifier = model { classifier = true } else { classifier = false }
    let width = classifier ? Set(targets).count : 1
    guard predictions.count == query.count, probabilities.count == (classifier ? query.count * width : 0),
      (predictions + probabilities).allSatisfy(\.isFinite)
    else { throw BenchmarkFailure("Invalid in-process estimator outputs") }
    try JSONEncoder().encode([predictions, probabilities]).write(to: directory.appendingPathComponent("before-reload.json"))
    let modelURL = directory.appendingPathComponent("model.json")
    try await model.save(to: modelURL)
    let (again, againProbabilities) = try await model.outputs(query)
    guard again.map(\.bitPattern) == predictions.map(\.bitPattern),
      againProbabilities.map(\.bitPattern) == probabilities.map(\.bitPattern)
    else { throw BenchmarkFailure("Saving changed in-process predictions") }
    let request = PersistedModelReloadRequest(operation: operation, route: estimator, model_path: modelURL.path,
      model_sha256: try sha256(modelURL), feature_names: [], features: query.map { $0.map(Optional.some) },
      classes: [], parent_pid: Int(getpid()))
    let response = try await reloadInFreshProcess(request, directory: directory)
    guard response.predictions.count == predictions.count, response.probabilities.count == probabilities.count else {
      throw BenchmarkFailure("Reloaded output shape differs")
    }
    let predictionMismatches = zip(response.predictions, predictions).filter { $0 != $1.bitPattern }.count
    let probabilityMismatches = zip(response.probabilities, probabilities).filter { $0 != $1.bitPattern }.count
    let output = [Double(query.count), Double(width), Double(predictionMismatches), Double(probabilityMismatches), 1]
    try JSONEncoder().encode(output).write(to: directory.appendingPathComponent("actual.json"))
    return output
  }
}

// MARK: - Child process

extension Worker {
  static func reloadPersistedModel(requestURL: URL, responseURL: URL) async -> Int32 {
    var checksum = "unknown"
    do {
      let request = try JSONDecoder().decode(PersistedModelReloadRequest.self, from: Data(contentsOf: requestURL))
      checksum = request.model_sha256
      guard request.parent_pid != Int(getpid()), !request.features.isEmpty, request.features.count <= 128 else {
        throw BenchmarkFailure("Invalid fresh-process request")
      }
      _ = try verifiedData(path: request.model_path, sha256: checksum)
      let url = URL(fileURLWithPath: request.model_path)
      let features = nanFilled(request.features)
      let predictions: [Double], probabilities: [Double]
      switch (request.operation, request.route) {
      case ("persisted-classification", "artifact"):
        let pipeline = try ClassificationPipeline.load(from: url)
        predictions = try await pipeline.predict(features: features).map(Double.init)
        probabilities = try await pipeline.predictProbability(features: features).flatMap { $0 }
      case ("persisted-classification", "coreml"):
        (predictions, probabilities) = try coreMLClassify(url: url, names: request.feature_names, features: features,
                                                         classes: request.classes)
      case ("persisted-estimator", let name) where EstimatorPersistenceInput.estimators.contains(name):
        (predictions, probabilities) = try await PersistedEstimator.load(name, from: url).outputs(features)
      default:
        throw BenchmarkFailure("Unknown fresh-process reload route")
      }
      guard predictions.count == features.count, (predictions + probabilities).allSatisfy(\.isFinite) else {
        throw BenchmarkFailure("Invalid reload outputs")
      }
      try JSONEncoder().encode(PersistedModelReloadResponse(pid: Int(getpid()), model_sha256: checksum,
        predictions: predictions.map(\.bitPattern), probabilities: probabilities.map(\.bitPattern), error: nil))
        .write(to: responseURL)
      return 0
    } catch {
      try? JSONEncoder().encode(PersistedModelReloadResponse(pid: Int(getpid()), model_sha256: checksum,
        predictions: [], probabilities: [], error: String(describing: error))).write(to: responseURL)
      return 1
    }
  }

  /// Compiles a pipeline classifier on CPU and returns labels and probabilities in `classes` order.
  private static func coreMLClassify(url: URL, names: [String], features: [[Double]], classes: [Int]) throws
    -> ([Double], [Double])
  {
    let compiled = try MLModel.compileModel(at: url)
    defer { try? FileManager.default.removeItem(at: compiled) }
    let configuration = MLModelConfiguration(); configuration.computeUnits = .cpuOnly
    let model = try MLModel(contentsOf: compiled, configuration: configuration)
    let outputs = model.modelDescription.outputDescriptionsByName
    guard Set(model.modelDescription.inputDescriptionsByName.keys) == Set(names), outputs["label"]?.type == .int64,
      let probabilityName = outputs.first(where: { $0.value.type == .dictionary })?.key, !classes.isEmpty
    else { throw BenchmarkFailure("Reloaded Core ML classifier schema differs") }
    var labels: [Double] = [], probabilities: [Double] = []
    for row in features {
      let provider = try MLDictionaryFeatureProvider(dictionary:
        Dictionary(uniqueKeysWithValues: zip(names, row.map { NSNumber(value: $0) })))
      let result = try model.prediction(from: provider)
      guard let label = result.featureValue(for: "label"), label.type == .int64,
        let dictionary = result.featureValue(for: probabilityName)?.dictionaryValue
      else { throw BenchmarkFailure("Missing Core ML label or probabilities") }
      labels.append(Double(label.int64Value))
      for value in classes {
        guard let probability = dictionary[NSNumber(value: Int64(value))]?.doubleValue else {
          throw BenchmarkFailure("Core ML probabilities omit class \(value)")
        }
        probabilities.append(probability)
      }
    }
    return (labels, probabilities)
  }
}
#endif // canImport(MLX)

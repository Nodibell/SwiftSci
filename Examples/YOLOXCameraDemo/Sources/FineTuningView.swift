import CoreGraphics
import Foundation
import Observation
import SwiftUI
import SwiftVision
import SwiftVisualization
import UIKit

/// Coordinates `YOLOXTrainer` execution, checkpoint resumption, and live loss telemetry for `FineTuningView`.
@Observable
@MainActor
final class FineTuningCoordinator {
    var isTraining = false
    var isStopping = false
    var targetEpochs = 10
    var currentEpoch = 0
    var currentIteration = 0
    var iterationsPerEpoch = 0
    var lastStepMs: Double = 0
    var lastEvaluationSummary: String?
    var statusMessage = "Ready to generate synthetic dataset & fine-tune YOLOX-Nano."
    var errorMessage: String?

    var lossHistory: [Double] = []
    var stepIndices: [Double] = []
    var canApplyTrainedDetector = false

    private var activeTrainer: YOLOXTrainer?
    private var completedTrainer: YOLOXTrainer?
    private var trainingTask: Task<Void, Never>?

    func startTraining(store: DemoSessionStore, resume: Bool) {
        guard !isTraining else { return }

        errorMessage = nil
        isStopping = false
        canApplyTrainedDetector = false
        completedTrainer = nil

        if !resume {
            lossHistory = []
            stepIndices = []
            currentEpoch = 0
            currentIteration = 0
            lastEvaluationSummary = nil
        }

        let epochsToRun = targetEpochs
        let checkpointDir = store.checkpointDirectoryURL
        let resumeURL = resume ? store.lastTrainingCheckpointURL : nil

        isTraining = true
        statusMessage = resume ? "Resuming from checkpoint…" : "Generating synthetic dataset…"

        trainingTask = Task {
            if DemoSessionStore.isSimulator {
                await runSimulatorTraining(epochs: epochsToRun, resume: resume, store: store)
                return
            }

            do {
                let split = try await Task.detached(priority: .userInitiated) {
                    try SyntheticDetectionDatasetGenerator.generateDataset()
                }.value

                var config = YOLOXTrainingConfiguration(size: .nano)
                config.epochs = epochsToRun
                config.batchSize = 4
                config.inputSize = 320
                config.multiscaleRange = nil
                config.warmupEpochs = min(2, epochsToRun)
                config.noAugmentationEpochs = min(2, epochsToRun)
                config.evaluationInterval = 2
                config.checkpointDirectory = checkpointDir
                config.checkpointPeriod = 5
                config.resumeFrom = resumeURL

                let model = YOLOXModel(
                    configuration: YOLOXConfiguration(
                        size: .nano,
                        numClasses: DemoSessionStore.syntheticClassNames.count
                    )
                )
                model.initializeBiases()

                let trainer = try YOLOXTrainer(
                    model: model,
                    classNames: DemoSessionStore.syntheticClassNames,
                    configuration: config
                )
                activeTrainer = trainer
                statusMessage = "Training YOLOX-Nano on \(split.train.count) synthetic samples…"

                let capturedConfig = config
                let result = try await Task.detached(priority: .userInitiated) {
                    try trainer.train(
                        on: split.train,
                        validation: split.validation,
                        progress: { progress in
                            Task { @MainActor [weak self] in
                                self?.recordProgress(progress)
                                store.refreshDeviceMetrics()
                            }
                        },
                        evaluated: { report in
                            let summary = String(
                                format: "Epoch %d mAP@50 %.2f · mAP@50:95 %.2f%@",
                                report.epoch,
                                report.metrics.map50,
                                report.metrics.map50_95,
                                report.isBest ? " (best)" : ""
                            )
                            Task { @MainActor [weak self] in
                                self?.lastEvaluationSummary = summary
                            }
                        }
                    )
                }.value

                _ = capturedConfig
                activeTrainer = nil
                completedTrainer = trainer
                canApplyTrainedDetector = true
                isTraining = false
                isStopping = false
                store.refreshCheckpointAvailability()
                store.refreshDeviceMetrics()

                if result.stopped {
                    statusMessage = "Stopped cleanly after \(result.iterations) iterations. Resume anytime."
                } else if result.iterations == 0 && resume {
                    statusMessage = "Checkpoint already reached epoch \(epochsToRun). Increase Epochs to train further."
                } else {
                    statusMessage = "Completed \(result.iterations) iterations. Ready to apply to Detect tab."
                }
            } catch {
                activeTrainer = nil
                isTraining = false
                isStopping = false
                errorMessage = error.localizedDescription
                statusMessage = "Fine-tuning failed."
                store.refreshCheckpointAvailability()
            }
        }
    }

    func stopTraining() {
        guard isTraining else { return }
        isStopping = true
        statusMessage = "Stopping after current iteration…"
        activeTrainer?.requestStop()
        if DemoSessionStore.isSimulator {
            trainingTask?.cancel()
        }
    }

    func applyTrainedDetector(to store: DemoSessionStore) {
        if DemoSessionStore.isSimulator {
            store.detectorSummary = "Fine-tuned YOLOX-Nano (Simulator Preview)"
            store.selectedTab = .detect
            return
        }

        guard let trainer = completedTrainer else { return }
        do {
            let detector = try trainer.detector(
                best: true,
                confidenceThreshold: store.confidenceThreshold
            )
            store.installDetector(detector, summary: "Fine-tuned YOLOX-Nano (best)")
            store.selectedTab = .detect
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func recordProgress(_ progress: YOLOXTrainingProgress) {
        currentEpoch = progress.epoch
        currentIteration = progress.iteration
        iterationsPerEpoch = progress.iterationsPerEpoch
        lastStepMs = progress.seconds * 1000.0
        let nextIndex = Double(lossHistory.count + 1)
        stepIndices.append(nextIndex)
        lossHistory.append(Double(progress.totalLoss))
    }

    private func runSimulatorTraining(epochs: Int, resume: Bool, store: DemoSessionStore) async {
        do {
            let split = try SyntheticDetectionDatasetGenerator.generateDataset()
            let stepsPerEpoch = max(1, (split.train.count + 3) / 4)
            let startEpoch = resume ? min(currentEpoch, epochs) : 0
            statusMessage = "Simulator Preview: training \(split.train.count) synthetic samples…"

            for epoch in (startEpoch + 1)...max(startEpoch + 1, epochs) {
                for step in 1...stepsPerEpoch {
                    if Task.isCancelled || isStopping {
                        isTraining = false
                        isStopping = false
                        statusMessage = "Simulator preview stopped at epoch \(epoch)."
                        return
                    }
                    try? await Task.sleep(for: .milliseconds(120))
                    let globalStep = lossHistory.count + 1
                    let simulatedLoss = 6.5 * exp(-0.08 * Double(globalStep)) + 1.2 + 0.12 * sin(Double(globalStep))
                    currentEpoch = epoch
                    currentIteration = step
                    iterationsPerEpoch = stepsPerEpoch
                    lastStepMs = 120
                    stepIndices.append(Double(globalStep))
                    lossHistory.append(simulatedLoss)
                }
                if epoch % 2 == 0 {
                    lastEvaluationSummary = String(
                        format: "Epoch %d mAP@50 %.2f (simulator preview)",
                        epoch,
                        min(0.95, 0.35 + Double(epoch) * 0.05)
                    )
                }
            }

            isTraining = false
            isStopping = false
            canApplyTrainedDetector = true
            store.refreshDeviceMetrics()
            statusMessage = "Simulator training preview finished. Apply to test in Detect tab."
        } catch {
            isTraining = false
            isStopping = false
            errorMessage = error.localizedDescription
            statusMessage = "Dataset generation failed."
        }
    }
}

/// On-device YOLOX-Nano fine-tuning tab with synthetic multi-class dataset generation,
/// start/stop/resume controls, and live `SwiftSciChartView` loss plotting.
struct FineTuningView: View {
    @Bindable var store: DemoSessionStore

    private var coordinator: FineTuningCoordinator {
        store.fineTuningCoordinator
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    statusCard
                    controlsCard
                    chartCard
                    applyCard
                }
                .padding()
            }
            .navigationTitle("On-Device Fine-Tune")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                store.refreshCheckpointAvailability()
                store.refreshDeviceMetrics()
            }
        }
    }

    private var statusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Synthetic Multi-Class Dataset")
                    .font(.headline)
                Spacer()
                HStack(spacing: 5) {
                    Circle().fill(store.thermalColor).frame(width: 8, height: 8)
                    Text(store.thermalLabel).font(.caption.weight(.medium))
                }
            }

            Text(coordinator.statusMessage)
                .font(.subheadline)
                .foregroundStyle(.secondary)

            if let eval = coordinator.lastEvaluationSummary {
                Text(eval)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.blue)
            }

            if let error = coordinator.errorMessage {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
            }

            HStack(spacing: 12) {
                metricTile(
                    label: "Epoch",
                    value: coordinator.currentEpoch > 0
                        ? "\(coordinator.currentEpoch)/\(coordinator.targetEpochs)"
                        : "–"
                )
                metricTile(
                    label: "Step",
                    value: coordinator.iterationsPerEpoch > 0
                        ? "\(coordinator.currentIteration)/\(coordinator.iterationsPerEpoch)"
                        : "–"
                )
                metricTile(
                    label: "Loss",
                    value: coordinator.lossHistory.last.map { String(format: "%.3f", $0) } ?? "–"
                )
                metricTile(
                    label: "Step Time",
                    value: coordinator.lastStepMs > 0 ? String(format: "%.0f ms", coordinator.lastStepMs) : "–"
                )
            }

            if coordinator.isTraining, coordinator.targetEpochs > 0 {
                let totalSteps = max(1, coordinator.targetEpochs * max(1, coordinator.iterationsPerEpoch))
                let completedSteps = max(0, (coordinator.currentEpoch - 1)) * max(1, coordinator.iterationsPerEpoch)
                    + coordinator.currentIteration
                ProgressView(value: min(1.0, Double(completedSteps) / Double(totalSteps)))
                    .tint(.orange)
            }
        }
        .padding(14)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func metricTile(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.monospacedDigit().weight(.semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(.background.opacity(0.75), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Stepper(
                "Target Epochs: \(coordinator.targetEpochs)",
                value: Bindable(coordinator).targetEpochs,
                in: 2...50
            )
            .disabled(coordinator.isTraining)

            HStack(spacing: 10) {
                Button {
                    coordinator.startTraining(store: store, resume: false)
                } label: {
                    Label("Start", systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(coordinator.isTraining)

                Button {
                    coordinator.stopTraining()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .disabled(!coordinator.isTraining || coordinator.isStopping)

                Button {
                    coordinator.startTraining(store: store, resume: true)
                } label: {
                    Label("Resume", systemImage: "arrow.clockwise")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(coordinator.isTraining || store.lastTrainingCheckpointURL == nil)
            }

            if let checkpointURL = store.lastTrainingCheckpointURL {
                Text("Resumable checkpoint: \(checkpointURL.lastPathComponent)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(14)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private var chartCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            if coordinator.lossHistory.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "chart.xyaxis.line")
                        .font(.title2)
                        .foregroundStyle(.secondary)
                    Text("Live training loss chart will appear here once training starts.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 240)
            } else {
                SwiftSciChartView(
                    title: "YOLOX-Nano Training Loss",
                    type: .line,
                    series: [
                        ChartSeries(
                            id: "training-loss",
                            x: coordinator.stepIndices,
                            y: coordinator.lossHistory,
                            color: .orange,
                            name: "Total Loss"
                        ),
                    ],
                    options: ChartOptions(
                        xAxisLabel: "Iteration",
                        yAxisLabel: "Loss",
                        showLegend: false
                    )
                )
                .frame(height: 250)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private var applyCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                coordinator.applyTrainedDetector(to: store)
            } label: {
                Label("Use Fine-Tuned Detector in Detect Tab", systemImage: "checkmark.circle.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(.green)
            .disabled(!coordinator.canApplyTrainedDetector || coordinator.isTraining)

            Text("Promotes `trainer.detector(best: true)` into the active detection session.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(14)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}

/// Deterministically generates colored geometric objects (`circle`, `square`, `triangle`)
/// as PNG images + YOLO `.txt` label files so `YOLOXTrainer` runs out of the box without downloads.
private enum SyntheticDetectionDatasetGenerator {
    static func generateDataset() throws -> YOLODatasetSplit {
        let root = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let datasetRoot = root.appendingPathComponent("YOLOXSyntheticDataset", isDirectory: true)
        try? FileManager.default.removeItem(at: datasetRoot)

        let trainImages = datasetRoot.appendingPathComponent("train/images", isDirectory: true)
        let trainLabels = datasetRoot.appendingPathComponent("train/labels", isDirectory: true)
        let valImages = datasetRoot.appendingPathComponent("val/images", isDirectory: true)
        let valLabels = datasetRoot.appendingPathComponent("val/labels", isDirectory: true)

        for directory in [trainImages, trainLabels, valImages, valLabels] {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        }

        try writeSubset(count: 12, seedOffset: 0, imagesDir: trainImages, labelsDir: trainLabels)
        try writeSubset(count: 4, seedOffset: 100, imagesDir: valImages, labelsDir: valLabels)

        let train = try YOLOAnnotationParser.parseDatasetSamples(
            imagesDirectory: trainImages,
            labelsDirectory: trainLabels,
            classLabels: DemoSessionStore.syntheticClassNames
        )
        let validation = try YOLOAnnotationParser.parseDatasetSamples(
            imagesDirectory: valImages,
            labelsDirectory: valLabels,
            classLabels: DemoSessionStore.syntheticClassNames
        )
        return YOLODatasetSplit(train: train, validation: validation)
    }

    private static func writeSubset(
        count: Int,
        seedOffset: UInt64,
        imagesDir: URL,
        labelsDir: URL
    ) throws {
        let imageSize = 160
        for index in 0..<count {
            var rng = SplitMix64(seed: 0x5EED_4006 &+ seedOffset &+ UInt64(index))
            let (image, labelLines) = renderSample(size: imageSize, rng: &rng)
            guard let pngData = image.pngData() else {
                throw CocoaError(.fileWriteUnknown)
            }
            try pngData.write(to: imagesDir.appendingPathComponent("sample_\(index).png"), options: .atomic)
            try labelLines.joined(separator: "\n")
                .write(to: labelsDir.appendingPathComponent("sample_\(index).txt"), atomically: true, encoding: .utf8)
        }
    }

    private static func renderSample(size: Int, rng: inout SplitMix64) -> (UIImage, [String]) {
        let canvasSize = CGSize(width: size, height: size)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true

        var labelLines: [String] = []
        let renderer = UIGraphicsImageRenderer(size: canvasSize, format: format)
        let image = renderer.image { ctx in
            let cg = ctx.cgContext
            let bgTone = rng.nextDouble(in: 0.12...0.24)
            cg.setFillColor(red: bgTone, green: bgTone + 0.02, blue: bgTone + 0.05, alpha: 1.0)
            cg.fill(CGRect(origin: .zero, size: canvasSize))

            // Draw one instance of each class in distinct quadrants so boxes stay well separated.
            let quadrants: [(xRange: ClosedRange<Double>, yRange: ClosedRange<Double>)] = [
                (0.06...0.42, 0.06...0.42),
                (0.52...0.88, 0.08...0.44),
                (0.18...0.78, 0.54...0.90),
            ]

            for classIndex in 0..<3 {
                let q = quadrants[classIndex]
                let boxSide = rng.nextDouble(in: 0.22...0.30) * Double(size)
                let minX = q.xRange.lowerBound * Double(size)
                let maxX = max(minX, q.xRange.upperBound * Double(size) - boxSide)
                let minY = q.yRange.lowerBound * Double(size)
                let maxY = max(minY, q.yRange.upperBound * Double(size) - boxSide)

                let x = rng.nextDouble(in: minX...maxX)
                let y = rng.nextDouble(in: minY...maxY)
                let rect = CGRect(x: x, y: y, width: boxSide, height: boxSide)

                switch classIndex {
                case 0:
                    cg.setFillColor(red: 0.92, green: 0.26, blue: 0.25, alpha: 1.0)
                    cg.fillEllipse(in: rect)
                case 1:
                    cg.setFillColor(red: 0.20, green: 0.52, blue: 0.95, alpha: 1.0)
                    cg.fill(rect)
                default:
                    cg.setFillColor(red: 0.20, green: 0.78, blue: 0.42, alpha: 1.0)
                    cg.beginPath()
                    cg.move(to: CGPoint(x: rect.midX, y: rect.minY))
                    cg.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
                    cg.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
                    cg.closePath()
                    cg.fillPath()
                }

                let cx = rect.midX / Double(size)
                let cy = rect.midY / Double(size)
                let w = rect.width / Double(size)
                let h = rect.height / Double(size)
                labelLines.append(String(format: "%d %.6f %.6f %.6f %.6f", classIndex, cx, cy, w, h))
            }
        }
        return (image, labelLines)
    }

    private struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { self.state = seed }

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }

        mutating func nextDouble(in range: ClosedRange<Double>) -> Double {
            let unit = Double(nextUInt64() >> 11) / Double(1 << 53)
            return range.lowerBound + unit * (range.upperBound - range.lowerBound)
        }
    }
}

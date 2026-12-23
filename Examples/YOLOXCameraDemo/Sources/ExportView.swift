import Foundation
import SwiftUI
import SwiftVision
import UniformTypeIdentifiers

/// Export tab providing one-tap SafeTensors persistence (`YOLOXDetector.save(to:)` + `.fileExporter`),
/// `.mlpackage` bundling (`writeMLPackage`), and on-device Core ML compilation (`exportCompiledCoreML`).
struct ExportView: View {
    @Bindable var store: DemoSessionStore

    @State private var busyAction: ExportAction?
    @State private var safeTensorsRecord: ExportRecord?
    @State private var mlPackageRecord: ExportRecord?
    @State private var compiledRecord: ExportRecord?
    @State private var errorMessage: String?

    @State private var showFileExporter = false
    @State private var exportDocument: SafeTensorsDocument?

    private static let safeTensorsType = UTType(filenameExtension: "safetensors") ?? .data

    private enum ExportAction: String {
        case safeTensors
        case mlPackage
        case compiledCoreML
    }

    private struct ExportRecord {
        let url: URL
        let byteCount: Int64
        let timestamp: Date

        var formattedSize: String {
            ByteCountFormatter.string(fromByteCount: byteCount, countStyle: .file)
        }
    }

    var body: some View {
        NavigationStack {
            List {
                Section("Active Detector") {
                    LabeledContent("Source", value: store.detectorSummary)
                    if let detector = store.activeDetector {
                        LabeledContent("Input Size", value: "\(detector.inputWidth)×\(detector.inputHeight)")
                        LabeledContent("Classes", value: "\(detector.classNames.count)")
                        LabeledContent("Confidence", value: String(format: "%.0f%%", detector.confidenceThreshold * 100))
                    } else if DemoSessionStore.isSimulator {
                        Text("iOS Simulator cannot initialize MLX Metal weights. Run on a physical iPhone 15 Pro+ to save weights and export Core ML models.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }

                Section("SafeTensors Weights") {
                    exportRow(
                        title: "Save Detector (.safetensors)",
                        subtitle: "Calls YOLOXDetector.save(to:) and opens Files exporter.",
                        systemImage: "square.and.arrow.down",
                        action: .safeTensors,
                        record: safeTensorsRecord
                    ) {
                        await exportSafeTensors()
                    }
                }

                Section("Core ML Deployment") {
                    exportRow(
                        title: "Export Core ML .mlpackage",
                        subtitle: "Calls YOLOXDetector.writeMLPackage(to:input: .image).",
                        systemImage: "shippingbox",
                        action: .mlPackage,
                        record: mlPackageRecord
                    ) {
                        await exportMLPackage()
                    }

                    exportRow(
                        title: "Compile On-Device .mlmodelc",
                        subtitle: "Calls YOLOXDetector.exportCompiledCoreML(to:input: .image).",
                        systemImage: "cpu",
                        action: .compiledCoreML,
                        record: compiledRecord
                    ) {
                        await exportCompiledCoreML()
                    }
                }

                if let errorMessage {
                    Section("Last Error") {
                        Text(errorMessage)
                            .font(.footnote)
                            .foregroundStyle(.red)
                    }
                }
            }
            .navigationTitle("Export Model")
            .navigationBarTitleDisplayMode(.inline)
            .fileExporter(
                isPresented: $showFileExporter,
                document: exportDocument,
                contentType: Self.safeTensorsType,
                defaultFilename: "yolox_detector"
            ) { result in
                if case .failure(let error) = result {
                    errorMessage = error.localizedDescription
                }
            }
        }
    }

    @ViewBuilder
    private func exportRow(
        title: String,
        subtitle: String,
        systemImage: String,
        action: ExportAction,
        record: ExportRecord?,
        perform: @escaping () async -> Void
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                Task { await perform() }
            } label: {
                HStack {
                    Label(title, systemImage: systemImage)
                        .font(.body.weight(.medium))
                    Spacer()
                    if busyAction == action {
                        ProgressView()
                    }
                }
            }
            .disabled(busyAction != nil || store.activeDetector == nil)

            Text(subtitle)
                .font(.caption)
                .foregroundStyle(.secondary)

            if let record {
                HStack {
                    Label("Saved (\(record.formattedSize))", systemImage: "checkmark.circle.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.green)
                    Spacer()
                    Text(record.url.lastPathComponent)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func exportSafeTensors() async {
        guard let detector = store.activeDetector else {
            errorMessage = DemoError.noActiveDetector.localizedDescription
            return
        }
        busyAction = .safeTensors
        errorMessage = nil
        defer { busyAction = nil }

        do {
            let exportsDir = try preparedExportsDirectory()
            let destination = exportsDir.appendingPathComponent("yolox_detector.safetensors")
            try? FileManager.default.removeItem(at: destination)
            try await detector.save(to: destination)
            let data = try Data(contentsOf: destination)
            safeTensorsRecord = ExportRecord(url: destination, byteCount: Int64(data.count), timestamp: Date())
            exportDocument = SafeTensorsDocument(data: data)
            showFileExporter = true
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func exportMLPackage() async {
        guard let detector = store.activeDetector else {
            errorMessage = DemoError.noActiveDetector.localizedDescription
            return
        }
        busyAction = .mlPackage
        errorMessage = nil
        defer { busyAction = nil }

        do {
            let exportsDir = try preparedExportsDirectory()
            let destination = exportsDir.appendingPathComponent("YOLOXDetector.mlpackage", isDirectory: true)
            try? FileManager.default.removeItem(at: destination)
            try await Task.detached(priority: .userInitiated) {
                try detector.writeMLPackage(to: destination, input: .image)
            }.value
            let size = Self.directorySize(at: destination)
            mlPackageRecord = ExportRecord(url: destination, byteCount: size, timestamp: Date())
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func exportCompiledCoreML() async {
        guard let detector = store.activeDetector else {
            errorMessage = DemoError.noActiveDetector.localizedDescription
            return
        }
        busyAction = .compiledCoreML
        errorMessage = nil
        defer { busyAction = nil }

        do {
            let exportsDir = try preparedExportsDirectory()
            let destination = exportsDir.appendingPathComponent("YOLOXDetector.mlmodelc", isDirectory: true)
            try? FileManager.default.removeItem(at: destination)
            let compiledURL = try await detector.exportCompiledCoreML(to: destination, input: .image)
            let size = Self.directorySize(at: compiledURL)
            compiledRecord = ExportRecord(url: compiledURL, byteCount: size, timestamp: Date())
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func preparedExportsDirectory() throws -> URL {
        let dir = store.exportsDirectoryURL
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func directorySize(at url: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            if values?.isRegularFile == true, let fileSize = values?.fileSize {
                total += Int64(fileSize)
            }
        }
        return total
    }
}

/// `FileDocument` wrapper for exporting `.safetensors` detector files through SwiftUI `.fileExporter`.
private struct SafeTensorsDocument: FileDocument {
    static var readableContentTypes: [UTType] {
        [UTType(filenameExtension: "safetensors") ?? .data]
    }

    var data: Data

    init(data: Data) {
        self.data = data
    }

    init(configuration: ReadConfiguration) throws {
        self.data = configuration.file.regularFileContents ?? Data()
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }
}

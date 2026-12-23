import Foundation
import Testing
@testable import SwiftDataFrame

@Suite("Security-Scoped File Access Tests")
struct SecurityScopedFileAccessTests {

    private enum SampleError: Error, Equatable {
        case failed
    }

    @Test("Balances start and stop on normal return when access is granted")
    func testBalancedAccessOnSuccess() {
        let url = URL(fileURLWithPath: "/tmp/swiftsci-scoped-read.csv")
        var events: [String] = []

        let result = SecurityScopedFileAccess.withAccess(
            to: url,
            start: { target in
                events.append("start:\(target.lastPathComponent)")
                return true
            },
            stop: { target in
                events.append("stop:\(target.lastPathComponent)")
            }
        ) {
            events.append("body")
            return 42
        }

        #expect(result == 42)
        #expect(events == [
            "start:swiftsci-scoped-read.csv",
            "body",
            "stop:swiftsci-scoped-read.csv",
        ])
    }

    @Test("Balances start and stop when body throws")
    func testBalancedAccessOnThrow() {
        let url = URL(fileURLWithPath: "/tmp/swiftsci-scoped-throw.csv")
        var events: [String] = []

        do {
            let _: Int = try SecurityScopedFileAccess.withAccess(
                to: url,
                start: { target in
                    events.append("start:\(target.lastPathComponent)")
                    return true
                },
                stop: { target in
                    events.append("stop:\(target.lastPathComponent)")
                }
            ) {
                events.append("body")
                throw SampleError.failed
            }
            Issue.record("Expected SampleError.failed to be thrown")
        } catch let error as SampleError {
            #expect(error == .failed)
        } catch {
            Issue.record("Unexpected error: \(error)")
        }

        #expect(events == [
            "start:swiftsci-scoped-throw.csv",
            "body",
            "stop:swiftsci-scoped-throw.csv",
        ])
    }

    @Test("Skips stop when start returns false")
    func testNoStopWhenStartReturnsFalse() {
        let url = URL(fileURLWithPath: "/tmp/swiftsci-non-scoped.csv")
        var startCalls = 0
        var stopCalls = 0

        let value = SecurityScopedFileAccess.withAccess(
            to: url,
            start: { _ in
                startCalls += 1
                return false
            },
            stop: { _ in
                stopCalls += 1
            }
        ) {
            "ok"
        }

        #expect(value == "ok")
        #expect(startCalls == 1)
        #expect(stopCalls == 0)
    }

    @Test("Write mode falls back to parent directory when file URL returns false")
    func testParentDirectoryFallbackForWrite() {
        let dir = URL(fileURLWithPath: "/tmp/swiftsci-folder", isDirectory: true)
        let file = dir.appendingPathComponent("output.parquet")
        var events: [String] = []

        let written = SecurityScopedFileAccess.withAccess(
            to: file,
            includeParentDirectory: true,
            start: { target in
                events.append("start:\(target.lastPathComponent)")
                return target.standardizedFileURL.path == dir.standardizedFileURL.path
            },
            stop: { target in
                events.append("stop:\(target.lastPathComponent)")
            }
        ) {
            events.append("write")
            return true
        }

        #expect(written)
        #expect(events == [
            "start:output.parquet",
            "start:swiftsci-folder",
            "write",
            "stop:swiftsci-folder",
        ])
    }

    @Test("Write mode skips parent directory when file URL itself grants access")
    func testWriteSkipsParentWhenFileGrantsAccess() throws {
        let dir = URL(fileURLWithPath: "/tmp/swiftsci-folder")
        let file = dir.appendingPathComponent("exported.csv")
        var events: [String] = []

        do {
            try SecurityScopedFileAccess.withAccess(
                to: file,
                includeParentDirectory: true,
                start: { target in
                    events.append("start:\(target.lastPathComponent)")
                    return target.standardizedFileURL == file.standardizedFileURL
                },
                stop: { target in
                    events.append("stop:\(target.lastPathComponent)")
                }
            ) {
                events.append("write")
                throw SampleError.failed
            }
            Issue.record("Expected SampleError.failed")
        } catch let error as SampleError {
            #expect(error == .failed)
        }

        #expect(events == [
            "start:exported.csv",
            "write",
            "stop:exported.csv",
        ])
    }

    @Test("Async overload balances start and stop on success and error")
    func testAsyncBalancedAccess() async throws {
        let dir = URL(fileURLWithPath: "/tmp/swiftsci-async-dir", isDirectory: true)
        let file = dir.appendingPathComponent("model.json")
        var events: [String] = []

        let ok = await SecurityScopedFileAccess.withAccess(
            to: file,
            includeParentDirectory: true,
            start: { target in
                events.append("start:\(target.lastPathComponent)")
                return target.standardizedFileURL.path == dir.standardizedFileURL.path
            },
            stop: { target in
                events.append("stop:\(target.lastPathComponent)")
            }
        ) {
            await Task.yield()
            events.append("async-body")
            return 7
        }

        #expect(ok == 7)
        #expect(events == [
            "start:model.json",
            "start:swiftsci-async-dir",
            "async-body",
            "stop:swiftsci-async-dir",
        ])

        events.removeAll()
        do {
            let _: Int = try await SecurityScopedFileAccess.withAccess(
                to: file,
                start: { target in
                    events.append("start:\(target.lastPathComponent)")
                    return true
                },
                stop: { target in
                    events.append("stop:\(target.lastPathComponent)")
                }
            ) {
                await Task.yield()
                throw SampleError.failed
            }
            Issue.record("Expected SampleError.failed")
        } catch let error as SampleError {
            #expect(error == .failed)
        }

        #expect(events == [
            "start:model.json",
            "stop:model.json",
        ])
    }

    @Test("Non-file URLs do not invoke security-scoped hooks")
    func testRemoteURLSkipsSecurityScope() {
        let remote = URL(string: "https://example.com/dataset.csv")!
        var startCalls = 0
        var stopCalls = 0

        let value = SecurityScopedFileAccess.withAccess(
            to: remote,
            start: { _ in
                startCalls += 1
                return true
            },
            stop: { _ in
                stopCalls += 1
            }
        ) {
            "remote-ok"
        }

        #expect(value == "remote-ok")
        #expect(startCalls == 0)
        #expect(stopCalls == 0)
    }

    @Test("Regular temporary file URLs round-trip through CSV, Parquet, Feather, and NPY")
    func testTempURLRoundTrips() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-secscope-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let df = try DataFrame(columns: [
            TypedColumn<String>(name: "city", values: ["Kyiv", "Zurich"]),
            TypedColumn<Double>(name: "temp", values: [12.5, 18.0]),
        ])

        // CSV write + read + stream
        let csvURL = tempDir.appendingPathComponent("sample.csv")
        try await df.writeCSV(to: csvURL)
        let csvLoaded = try await DataFrame(csv: csvURL)
        #expect(csvLoaded.rowCount == 2)
        #expect(csvLoaded.columnNames == ["city", "temp"])

        var streamedRows = 0
        for try await chunk in DataFrame.readCSVStream(contentsOf: csvURL, chunkSize: 1) {
            streamedRows += chunk.rowCount
        }
        #expect(streamedRows == 2)

        // Parquet write + read
        let parquetURL = tempDir.appendingPathComponent("sample.parquet")
        try await df.writeParquet(to: parquetURL)
        let parquetLoaded = try await DataFrame.readParquet(from: parquetURL)
        #expect(parquetLoaded.rowCount == 2)
        #expect(parquetLoaded.columnNames == ["city", "temp"])

        // Feather write + read
        let featherURL = tempDir.appendingPathComponent("sample.feather")
        try await df.writeFeather(to: featherURL)
        let featherLoaded = try await DataFrame.readFeather(from: featherURL)
        #expect(featherLoaded.rowCount == 2)
        #expect(featherLoaded.columnNames == ["city", "temp"])

        // MemoryMappedReader read
        let mmapReader = try MemoryMappedReader(url: csvURL)
        let byteCount = mmapReader.withUnsafeBytes { $0.count }
        #expect(byteCount > 0)

        // SecurityScopedFileAccess helper on missing file propagates error
        let missingURL = tempDir.appendingPathComponent("missing.bin")
        #expect(throws: (any Error).self) {
            _ = try SecurityScopedFileAccess.readData(from: missingURL)
        }

        // NPY minimal v1 file read
        let headerDict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }"
        let unpaddedLen = 10 + headerDict.utf8.count + 1
        let pad = (16 - (unpaddedLen % 16)) % 16
        let paddedHeader = headerDict + String(repeating: " ", count: pad) + "\n"
        var npyData = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00])
        var hdrLen = UInt16(paddedHeader.utf8.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { npyData.append(contentsOf: $0) }
        npyData.append(Data(paddedHeader.utf8))
        for var v in [1.5, 2.5] {
            withUnsafeBytes(of: &v) { npyData.append(contentsOf: $0) }
        }
        let npyURL = tempDir.appendingPathComponent("vec.npy")
        try SecurityScopedFileAccess.writeData(npyData, to: npyURL, options: .atomic)
        let npy = try NPYReader.read(url: npyURL)
        #expect(npy.shape == [2])
        #expect(npy.toDoubles() == [1.5, 2.5])
    }
}

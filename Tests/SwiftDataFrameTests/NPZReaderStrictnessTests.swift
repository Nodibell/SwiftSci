import Foundation
import Testing
@testable import SwiftDataFrame

/// NPZ entries that cannot be read throw instead of disappearing from the result (audit A-033).
@Suite("NPZ reader never skips entries silently")
struct NPZReaderStrictnessTests {
    /// A valid `<f8` NPY payload holding `values` as a 1-D array.
    static func npy(_ values: [Double]) -> Data {
        var data = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00])
        let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (\(values.count),), }\n"
            .padding(toLength: 64, withPad: " ", startingAt: 0)
        data.append(UInt8(header.utf8.count & 0xFF))
        data.append(UInt8(header.utf8.count >> 8))
        data.append(Data(header.utf8))
        for value in values { withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) } }
        return data
    }

    /// One ZIP local file entry, followed by nothing (the reader stops at the end of the data).
    static func entry(name: String, payload: Data, method: UInt16 = 0, declaredSize: Int? = nil) -> Data {
        func le16(_ v: Int) -> [UInt8] { [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF)] }
        func le32(_ v: Int) -> [UInt8] { (0..<4).map { UInt8((v >> ($0 * 8)) & 0xFF) } }
        var data = Data([0x50, 0x4B, 0x03, 0x04])
        data.append(contentsOf: le16(20))                      // version needed
        data.append(contentsOf: le16(0))                       // flags
        data.append(contentsOf: le16(Int(method)))             // compression method
        data.append(contentsOf: le16(0) + le16(0))             // time, date
        data.append(contentsOf: le32(0))                       // CRC (not checked by the reader)
        data.append(contentsOf: le32(declaredSize ?? payload.count))
        data.append(contentsOf: le32(declaredSize ?? payload.count))
        data.append(contentsOf: le16(name.utf8.count))
        data.append(contentsOf: le16(0))                       // extra length
        data.append(Data(name.utf8))
        data.append(payload)
        return data
    }

    @Test("Stored entries still read")
    func storedEntriesRead() throws {
        let archive = Self.entry(name: "a.npy", payload: Self.npy([1, 2])) + Self.entry(name: "b.npy", payload: Self.npy([3]))
        let arrays = try NPZReader.read(data: archive)
        #expect(Set(arrays.keys) == ["a", "b"])
        #expect(arrays["a"]?.toDoubles() == [1, 2])
    }

    @Test("An unsupported compression method throws and names the entry")
    func unsupportedCompressionThrows() {
        let archive = Self.entry(name: "a.npy", payload: Self.npy([1])) + Self.entry(name: "b.npy", payload: Data([1, 2, 3]), method: 12)
        #expect {
            _ = try NPZReader.read(data: archive)
        } throws: { error in
            "\(error)".contains("b.npy") && "\(error)".contains("compression method 12")
        }
    }

    @Test("An entry that is not a readable .npy array throws")
    func unreadableArrayThrows() {
        let archive = Self.entry(name: "bad.npy", payload: Data("not numpy".utf8))
        #expect {
            _ = try NPZReader.read(data: archive)
        } throws: { error in
            "\(error)".contains("bad.npy")
        }
    }

    @Test("A truncated entry throws instead of returning the arrays read so far")
    func truncatedEntryThrows() {
        let full = Self.npy([1, 2, 3])
        let archive = Self.entry(name: "a.npy", payload: Self.npy([9]))
            + Self.entry(name: "cut.npy", payload: full.prefix(20), declaredSize: full.count)
        #expect {
            _ = try NPZReader.read(data: archive)
        } throws: { error in
            "\(error)".contains("cut.npy") && "\(error)".contains("truncated")
        }
    }

    @Test("Directory entries are ignored")
    func directoryEntriesIgnored() throws {
        let archive = Self.entry(name: "folder/", payload: Data()) + Self.entry(name: "a.npy", payload: Self.npy([4]))
        #expect(try NPZReader.read(data: archive).keys.sorted() == ["a"])
    }
}

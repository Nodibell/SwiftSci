import Foundation

/// A SafeTensors file: named tensors plus optional string metadata.
///
/// The format is an 8-byte little-endian header length, a JSON header that describes each
/// tensor's dtype, shape and byte range, then the tensor bytes. Reading memory-maps the file
/// and validates every entry; tensor bytes are not copied.
///
/// ```swift
/// let file = try SafeTensorsFile(contentsOf: url)
/// let weight = try file.tensors["backbone.stem.conv.weight"]?.floats()
/// ```
public struct SafeTensorsFile: Sendable, Equatable {
    /// The tensors, keyed by name.
    public var tensors: [String: SafeTensor]
    /// The free-form `__metadata__` strings of the header.
    public var metadata: [String: String]

    /// The largest header that reading accepts, matching the reference implementation (100 MB).
    public static let maximumHeaderLength: UInt64 = 100_000_000

    /// Creates a file from tensors and metadata, for writing.
    public init(tensors: [String: SafeTensor], metadata: [String: String] = [:]) {
        self.tensors = tensors
        self.metadata = metadata
    }

    /// Reads and validates a file, memory-mapping it when possible.
    ///
    /// - Throws: A file-system error, or a ``SafeTensorsError`` when the file is malformed.
    public init(contentsOf url: URL) throws {
        try self.init(data: SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe))
    }

    /// Parses and validates the bytes of a file. Tensors share `data`'s storage.
    ///
    /// - Throws: A ``SafeTensorsError`` when the bytes are malformed.
    public init(data: Data) throws {
        let bytes = data.count
        guard bytes >= 8 else { throw SafeTensorsError.fileTooSmall(byteCount: bytes) }
        let base = data.startIndex
        let headerLength = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard headerLength <= Self.maximumHeaderLength, headerLength <= UInt64(bytes - 8) else {
            throw SafeTensorsError.invalidHeaderLength(headerLength)
        }
        let dataStart = 8 + Int(headerLength)
        let header: Header
        do {
            header = try JSONDecoder().decode(Header.self, from: data[(base + 8)..<(base + dataStart)])
        } catch let error as SafeTensorsError {
            throw error
        } catch {
            throw SafeTensorsError.invalidHeader(String(describing: error))
        }

        let bufferLength = bytes - dataStart
        var ranges: [(name: String, range: Range<Int>)] = []
        var tensors: [String: SafeTensor] = [:]
        for (name, entry) in header.entries {
            guard let dtype = SafeTensorsDType(rawValue: entry.dtype) else {
                throw SafeTensorsError.unsupportedDType(tensor: name, dtype: entry.dtype)
            }
            let offsets = entry.dataOffsets
            guard offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= bufferLength else {
                throw SafeTensorsError.offsetsOutOfBounds(tensor: name)
            }
            let start = base + dataStart + offsets[0]
            let end = base + dataStart + offsets[1]
            tensors[name] = try SafeTensor(name: name, dtype: dtype, shape: entry.shape, data: data[start..<end])
            ranges.append((name, offsets[0]..<offsets[1]))
        }

        ranges.sort { ($0.range.lowerBound, $0.name) < ($1.range.lowerBound, $1.name) }
        for (previous, next) in zip(ranges, ranges.dropFirst())
        where !previous.range.isEmpty && !next.range.isEmpty && previous.range.overlaps(next.range) {
            throw SafeTensorsError.overlappingTensors(previous.name, next.name)
        }

        self.tensors = tensors
        self.metadata = header.metadata
    }

    /// Encodes the file: tensors in name order, the header padded with spaces to 8 bytes.
    ///
    /// The output is deterministic, so the same tensors always produce the same bytes.
    public func serialized() throws -> Data {
        let names = tensors.keys.sorted()
        var entries: [(String, HeaderEntry)] = []
        var offset = 0
        for name in names {
            let tensor = tensors[name]!
            entries.append((name, HeaderEntry(
                dtype: tensor.dtype.rawValue, shape: tensor.shape, dataOffsets: [offset, offset + tensor.data.count])))
            offset += tensor.data.count
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var headerData = try encoder.encode(Header(entries: entries, metadata: metadata))
        let padding = (8 - headerData.count % 8) % 8
        headerData.append(contentsOf: repeatElement(UInt8(ascii: " "), count: padding))

        var output = Data(capacity: 8 + headerData.count + offset)
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { output.append(contentsOf: $0) }
        output.append(headerData)
        for name in names { output.append(tensors[name]!.data) }
        return output
    }

    /// Writes ``serialized()`` to `url` atomically.
    public func write(to url: URL) throws {
        try SecurityScopedFileAccess.writeData(serialized(), to: url, options: .atomic)
    }
}

// MARK: - Header coding

private struct HeaderEntry: Codable {
    let dtype: String
    let shape: [Int]
    let dataOffsets: [Int]

    enum CodingKeys: String, CodingKey {
        case dtype, shape
        case dataOffsets = "data_offsets"
    }
}

private struct Header: Codable {
    var entries: [(String, HeaderEntry)]
    var metadata: [String: String]

    struct Key: CodingKey {
        let stringValue: String
        init(stringValue: String) { self.stringValue = stringValue }
        var intValue: Int? { nil }
        init?(intValue: Int) { nil }
    }

    static let metadataKey = "__metadata__"

    init(entries: [(String, HeaderEntry)], metadata: [String: String]) {
        self.entries = entries
        self.metadata = metadata
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: Key.self)
        var entries: [(String, HeaderEntry)] = []
        var metadata: [String: String] = [:]
        for key in container.allKeys {
            if key.stringValue == Self.metadataKey {
                // The reference implementation accepts `"__metadata__": null`, and some writers emit it.
                if try !container.decodeNil(forKey: key) {
                    metadata = try container.decode([String: String].self, forKey: key)
                }
            } else {
                entries.append((key.stringValue, try container.decode(HeaderEntry.self, forKey: key)))
            }
        }
        self.entries = entries
        self.metadata = metadata
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: Key.self)
        if !metadata.isEmpty {
            try container.encode(metadata, forKey: Key(stringValue: Self.metadataKey))
        }
        for (name, entry) in entries {
            try container.encode(entry, forKey: Key(stringValue: name))
        }
    }
}

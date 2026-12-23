import Foundation

/// Coordinates sandbox security-scoped resource access for file URLs within `SwiftSafeTensors`.
internal enum SecurityScopedFileAccess {
    static func readData(from url: URL, options: Data.ReadingOptions = []) throws -> Data {
        try withAccess(to: url, includeParentDirectory: false) {
            try Data(contentsOf: url, options: options)
        }
    }

    static func writeData(_ data: Data, to url: URL, options: Data.WritingOptions = []) throws {
        try withAccess(to: url, includeParentDirectory: true) {
            try data.write(to: url, options: options)
        }
    }

    private static func withAccess<T>(
        to url: URL,
        includeParentDirectory: Bool,
        _ body: () throws -> T
    ) rethrows -> T {
        guard url.isFileURL else {
            return try body()
        }
        let didAccessURL = startAccessing(url)
        defer {
            if didAccessURL {
                stopAccessing(url)
            }
        }
        var parentURL: URL?
        var didAccessParent = false
        if includeParentDirectory && !didAccessURL {
            let parent = url.deletingLastPathComponent()
            if parent.isFileURL && parent.standardizedFileURL != url.standardizedFileURL {
                didAccessParent = startAccessing(parent)
                if didAccessParent {
                    parentURL = parent
                }
            }
        }
        defer {
            if didAccessParent, let parentURL {
                stopAccessing(parentURL)
            }
        }
        return try body()
    }

    private static func startAccessing(_ url: URL) -> Bool {
        #if os(macOS) || os(iOS) || os(visionOS) || os(tvOS) || os(watchOS)
        return url.startAccessingSecurityScopedResource()
        #else
        return false
        #endif
    }

    private static func stopAccessing(_ url: URL) {
        #if os(macOS) || os(iOS) || os(visionOS) || os(tvOS) || os(watchOS)
        url.stopAccessingSecurityScopedResource()
        #endif
    }
}

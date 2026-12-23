import Foundation

/// Coordinates sandbox security-scoped resource access for file and directory URLs within `SwiftLLM`.
internal enum SecurityScopedFileAccess {
    static func withAccess<T>(
        to url: URL,
        _ body: () throws -> T
    ) rethrows -> T {
        try runScoped(to: url, includeParentDirectory: false, body)
    }

    static func withWriteAccess<T>(
        to url: URL,
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        guard url.isFileURL else {
            return try await body()
        }
        let didAccessURL = startAccessing(url)
        defer {
            if didAccessURL {
                stopAccessing(url)
            }
        }
        var parentURL: URL?
        var didAccessParent = false
        if !didAccessURL {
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
        return try await body()
    }

    static func readData(from url: URL, options: Data.ReadingOptions = []) throws -> Data {
        try withAccess(to: url) {
            try Data(contentsOf: url, options: options)
        }
    }

    private static func runScoped<T>(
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

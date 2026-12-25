import Foundation

/// Coordinates sandbox security-scoped resource access for file and directory URLs.
package enum SecurityScopedFileAccess {
    /// Executes `body` while holding security-scoped access to `url` when granted by the OS.
    package static func withAccess<T>(
        to url: URL,
        _ body: () throws -> T
    ) rethrows -> T {
        try withAccess(
            to: url,
            includeParentDirectory: false,
            start: startAccessing,
            stop: stopAccessing,
            body
        )
    }

    /// Executes `body` while holding security-scoped access to `url` when non-`nil`.
    package static func withOptionalAccess<T>(
        to url: URL?,
        _ body: () throws -> T
    ) rethrows -> T {
        guard let url else { return try body() }
        return try withAccess(to: url, body)
    }

    /// Executes `body` while holding security-scoped access to `url` or, if needed for writing, its parent directory.
    package static func withWriteAccess<T>(
        to url: URL,
        _ body: () throws -> T
    ) rethrows -> T {
        try withAccess(
            to: url,
            includeParentDirectory: true,
            start: startAccessing,
            stop: stopAccessing,
            body
        )
    }

    /// Asynchronous variant of ``withAccess(to:_:)`` preserving the caller's actor isolation.
    package static func withAccess<T>(
        to url: URL,
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        try await withAccess(
            to: url,
            includeParentDirectory: false,
            isolation: isolation,
            start: startAccessing,
            stop: stopAccessing,
            body
        )
    }

    /// Asynchronous variant of ``withOptionalAccess(to:_:)`` preserving the caller's actor isolation.
    package static func withOptionalAccess<T>(
        to url: URL?,
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        guard let url else { return try await body() }
        return try await withAccess(to: url, isolation: isolation, body)
    }

    /// Asynchronous variant of ``withWriteAccess(to:_:)`` preserving the caller's actor isolation.
    package static func withWriteAccess<T>(
        to url: URL,
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        try await withAccess(
            to: url,
            includeParentDirectory: true,
            isolation: isolation,
            start: startAccessing,
            stop: stopAccessing,
            body
        )
    }

    /// Reads file bytes from `url` while holding security-scoped access.
    package static func readData(from url: URL, options: Data.ReadingOptions = []) throws -> Data {
        try withAccess(to: url) {
            try Data(contentsOf: url, options: options)
        }
    }

    /// Reads a UTF-8 (or specified encoding) string from `url` while holding security-scoped access.
    package static func readString(from url: URL, encoding: String.Encoding = .utf8) throws -> String {
        try withAccess(to: url) {
            try String(contentsOf: url, encoding: encoding)
        }
    }

    /// Writes `data` to `url` while holding security-scoped access (with parent-directory fallback for new files).
    package static func writeData(_ data: Data, to url: URL, options: Data.WritingOptions = []) throws {
        try withWriteAccess(to: url) {
            try data.write(to: url, options: options)
        }
    }

    /// Core synchronous scope helper parameterized by `start`/`stop` hooks for deterministic testing.
    package static func withAccess<T>(
        to url: URL,
        includeParentDirectory: Bool = false,
        start: (URL) -> Bool,
        stop: (URL) -> Void,
        _ body: () throws -> T
    ) rethrows -> T {
        guard url.isFileURL else {
            return try body()
        }
        let didAccessURL = start(url)
        defer {
            if didAccessURL {
                stop(url)
            }
        }
        var parentURL: URL?
        var didAccessParent = false
        if includeParentDirectory && !didAccessURL {
            let parent = url.deletingLastPathComponent()
            if parent.isFileURL && parent.standardizedFileURL != url.standardizedFileURL {
                didAccessParent = start(parent)
                if didAccessParent {
                    parentURL = parent
                }
            }
        }
        defer {
            if didAccessParent, let parentURL {
                stop(parentURL)
            }
        }
        return try body()
    }

    /// Core asynchronous scope helper parameterized by `start`/`stop` hooks for deterministic testing.
    package static func withAccess<T>(
        to url: URL,
        includeParentDirectory: Bool = false,
        isolation: isolated (any Actor)? = #isolation,
        start: (URL) -> Bool,
        stop: (URL) -> Void,
        _ body: () async throws -> T
    ) async rethrows -> T {
        guard url.isFileURL else {
            return try await body()
        }
        let didAccessURL = start(url)
        defer {
            if didAccessURL {
                stop(url)
            }
        }
        var parentURL: URL?
        var didAccessParent = false
        if includeParentDirectory && !didAccessURL {
            let parent = url.deletingLastPathComponent()
            if parent.isFileURL && parent.standardizedFileURL != url.standardizedFileURL {
                didAccessParent = start(parent)
                if didAccessParent {
                    parentURL = parent
                }
            }
        }
        defer {
            if didAccessParent, let parentURL {
                stop(parentURL)
            }
        }
        return try await body()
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

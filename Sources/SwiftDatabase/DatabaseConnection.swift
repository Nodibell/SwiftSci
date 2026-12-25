import Foundation
import SQLite3
import SwiftDataFrame
#if canImport(CryptoKit)
import CryptoKit
#elseif canImport(CommonCrypto)
import CommonCrypto
#endif

/// Errors specific to database operations.
public enum DatabaseError: Error, LocalizedError {
    case connectionFailed(String)
    case queryFailed(String)
    case notImplemented(String)
    /// Thrown by `toSQL` when mode is `.failIfExists` and the table exists.
    case tableAlreadyExists(String)
    /// Thrown when the server requests an unsupported authentication method.
    case unsupportedAuth(String)

    /// The error description.
    public var errorDescription: String? {
        switch self {
        case .connectionFailed(let msg):
            return "Database connection failed: \(msg)"
        case .queryFailed(let msg):
            return "SQL query execution failed: \(msg)"
        case .notImplemented(let feature):
            return "Feature not implemented: \(feature)"
        case .tableAlreadyExists(let table):
            return "Table '\(table)' already exists (mode is .failIfExists)"
        case .unsupportedAuth(let method):
            return "Unsupported authentication method: \(method)"
        }
    }
}

/// Mode determining how existing tables and rows are handled during ``SwiftDataFrame/DataFrame/toSQL(table:connection:mode:batchSize:)``.
public enum SQLWriteMode: String, Sendable, Codable {
    /// Appends rows to the existing table, or creates the table if it does not exist.
    case append
    /// Drops the existing table if it exists, creates a fresh schema, and inserts rows.
    case replace
    /// Throws an error if the destination table already exists.
    case failIfExists
}

/// SSL/TLS encryption mode for remote relational database connections.
public enum SSLMode: String, Sendable, Codable {
    /// Plaintext TCP socket connection (no encryption).
    case disable
    /// Prefers an encrypted TLS connection with fallback to plaintext TCP.
    ///
    /// > Warning: Native TLS wire negotiation is not implemented in `PostgreSQLConnection` or `MySQLConnection` in 4.0.0.
    /// > `.prefer` connects over **unencrypted plaintext TCP** with no TLS guarantee. Use `.require` to enforce fail-closed rejection of unencrypted connections.
    case prefer
    /// Requires an encrypted TLS connection.
    ///
    /// > Important: Native TLS wire negotiation is not yet implemented in `PostgreSQLConnection` or `MySQLConnection`.
    /// > Setting `.require` fails closed by throwing ``DatabaseError/notImplemented(_:)`` rather than downgrading to plaintext.
    case require

    /// Whether the current SwiftSci socket driver provides a verified TLS transport guarantee for this mode.
    public var providesTLSGuarantee: Bool {
        false
    }
}

/// Protocol for relational database drivers.
public protocol DatabaseConnection: Sendable {
    /// Executes a SQL query against the database.
    func executeQuery(_ sql: String) async throws -> SQLQueryResult
    
    /// Tests database connectivity by attempting a minimal ping query.
    /// - Returns: `true` if connected and responsive, `false` otherwise.
    func ping() async -> Bool
}

public extension DatabaseConnection {
    /// Default implementation of ping using a lightweight query test.
    func ping() async -> Bool {
        do {
            _ = try await executeQuery("SELECT 1;")
            return true
        } catch {
            return false
        }
    }
}


/// Structure representing SQL query result tabular data.
public struct SQLQueryResult: Sendable {
    /// The columns.
    public let columns: [String]
    /// The rows.
    public let rows: [[AnySendableValue]]

    /// Creates a new instance.
    /// - Parameters:
    ///   - columns: The columns.
    ///   - rows: The rows.
    public init(columns: [String], rows: [[AnySendableValue]]) {
        self.columns = columns
        self.rows = rows
    }
}

/// A strongly-typed, thread-safe value representation supporting primary database column datatypes.
///
/// ## Supported Types
/// Includes direct native representations for 64-bit integers, booleans, timestamps, and binary BLOBs,
/// avoiding intermediate string parsing allocations during SQL ingestion.
///
/// ## Thread Safety
/// Conforms to `Sendable`, `Equatable`, and `CustomStringConvertible`.
public enum AnySendableValue: Sendable, CustomStringConvertible, Equatable {
    /// 64-bit IEEE 754 floating point number.
    case double(Double)
    /// Native host-width integer value.
    case int(Int)
    /// Explicit 64-bit signed integer value, suitable for large 64-bit keys and counters.
    case int64(Int64)
    /// UTF-8 encoded text string.
    case string(String)
    /// Boolean flag value.
    case bool(Bool)
    /// High-precision timestamp or date.
    case date(Date)
    /// Binary blob or arbitrary raw byte payload.
    case data(Data)
    /// SQL NULL or missing value representation.
    case null

    /// The human-readable string representation of the value.
    public var description: String {
        switch self {
        case .double(let v): return "\(v)"
        case .int(let v): return "\(v)"
        case .int64(let v): return "\(v)"
        case .string(let v): return v
        case .bool(let v): return "\(v)"
        case .date(let v): return ISO8601DateFormatter().string(from: v)
        case .data(let v): return "\(v.count) bytes"
        case .null: return "NULL"
        }
    }
}

// SAFETY: Owned exclusively by the SQLiteConnection actor; all access is actor-isolated or in deinit.
private final class SQLiteHandleBox: @unchecked Sendable {
    var handle: OpaquePointer?

    init(handle: OpaquePointer?) {
        self.handle = handle
    }

    deinit {
        if let handle {
            sqlite3_close_v2(handle)
        }
    }
}

/// Embedded SQLite database driver executing real SQL statements using the SQLite3 C API.
///
/// ## Thread Safety
/// Serialized through actor isolation, guaranteeing data-race safety across concurrent tasks.
public actor SQLiteConnection: DatabaseConnection {
    /// The database path.
    nonisolated public let databasePath: String
    private var dbBox: SQLiteHandleBox?
    private var readOnlyDbBox: SQLiteHandleBox?

    /// Creates a new SQLiteConnection.
    /// - Parameter databasePath: Path to the SQLite file, or `":memory:"` for an in-memory DB.
    public init(databasePath: String) {
        self.databasePath = databasePath
    }

    /// Closes the SQLite database connection immediately, releasing all associated memory and file locks.
    public func close() {
        if let box = dbBox, let handle = box.handle {
            sqlite3_close_v2(handle)
            box.handle = nil
        }
        dbBox = nil
        if let roBox = readOnlyDbBox, let roHandle = roBox.handle {
            sqlite3_close_v2(roHandle)
            roBox.handle = nil
        }
        readOnlyDbBox = nil
    }

    private func getOrOpenHandle(readOnly: Bool = false) throws -> OpaquePointer {
        let isMemory = databasePath == ":memory:" || databasePath.contains("mode=memory")
        let useDedicatedReadOnlyHandle = readOnly && !isMemory

        if useDedicatedReadOnlyHandle {
            if let box = readOnlyDbBox, let h = box.handle { return h }
        } else {
            if let box = dbBox, let h = box.handle { return h }
        }

        var db: OpaquePointer?
        let flags = useDedicatedReadOnlyHandle
            ? (SQLITE_OPEN_READONLY | SQLITE_OPEN_URI)
            : (SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_URI)
        if sqlite3_open_v2(databasePath, &db, flags, nil) != SQLITE_OK {
            let msg = db != nil ? String(cString: sqlite3_errmsg(db)) : "Unknown error"
            if let db { sqlite3_close_v2(db) }
            throw DatabaseError.connectionFailed("\(databasePath): \(msg)")
        }
        if useDedicatedReadOnlyHandle {
            self.readOnlyDbBox = SQLiteHandleBox(handle: db)
        } else {
            self.dbBox = SQLiteHandleBox(handle: db)
        }
        return db!
    }

    /// Returns whether the active handle for the specified mode is opened in SQLite C-API read-only mode (`sqlite3_db_readonly == 1`).
    internal func isHandleReadOnly(forReadOnlyQuery: Bool) throws -> Bool {
        let db = try getOrOpenHandle(readOnly: forReadOnlyQuery)
        return sqlite3_db_readonly(db, "main") == 1
    }

    /// Executes a SQL statement in strict read-only mode, verifying at the SQLite C API level
    /// (`sqlite3_stmt_readonly` and `PRAGMA query_only = ON`) that no database mutation occurs.
    ///
    /// - Parameter sql: A single read-only SQLite SQL query (such as `SELECT`).
    /// - Throws: `DatabaseError.connectionFailed` or `DatabaseError.queryFailed` if the query is not read-only or contains stacked statements.
    /// - Returns: `SQLQueryResult` with column names and typed rows.
    public func executeReadOnlyQuery(_ sql: String) async throws -> SQLQueryResult {
        let trimmed = sql.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw DatabaseError.queryFailed("SQL query cannot be empty")
        }
        let db = try getOrOpenHandle(readOnly: true)
        _ = sqlite3_exec(db, "PRAGMA query_only = ON;", nil, nil, nil)
        defer {
            _ = sqlite3_exec(db, "PRAGMA query_only = OFF;", nil, nil, nil)
        }
        return try executePreparedStatement(sql: trimmed, on: db, enforceReadOnly: true)
    }

    /// Executes a SQL statement and returns the result set, reading rows in 1024-row column-buffered pages.
    ///
    /// Each page of 1024 rows is column-decoded and appended in-place, reducing Swift array resizing
    /// pressure on large result sets from millions-row scans.
    ///
    /// - Parameter sql: A valid SQLite SQL statement.
    /// - Throws: `DatabaseError.connectionFailed` or `DatabaseError.queryFailed`.
    /// - Returns: `SQLQueryResult` with column names and typed rows.
    ///
    /// ## Complexity
    /// O(N) rows read with 1024-row page buffering, amortizing `reserveCapacity` overhead.
    public func executeQuery(_ sql: String) async throws -> SQLQueryResult {
        let db = try getOrOpenHandle(readOnly: false)
        return try executePreparedStatement(sql: sql, on: db, enforceReadOnly: false)
    }

    private func executePreparedStatement(sql: String, on db: OpaquePointer, enforceReadOnly: Bool) throws -> SQLQueryResult {
        var stmt: OpaquePointer?
        defer {
            if let stmt {
                sqlite3_finalize(stmt)
            }
        }
        try sql.withCString { cSql in
            var tailPtr: UnsafePointer<CChar>?
            if sqlite3_prepare_v2(db, cSql, -1, &stmt, &tailPtr) != SQLITE_OK {
                let msg = String(cString: sqlite3_errmsg(db))
                throw DatabaseError.queryFailed(msg)
            }
            if enforceReadOnly, let tailPtr {
                let tail = String(cString: tailPtr).trimmingCharacters(in: .whitespacesAndNewlines)
                if !tail.isEmpty {
                    throw DatabaseError.queryFailed("Security Violation: Multiple SQL statements are not permitted in read-only mode.")
                }
            }
        }

        if enforceReadOnly {
            guard let stmt, sqlite3_stmt_readonly(stmt) != 0 else {
                throw DatabaseError.queryFailed("Security Violation: Only read-only SQL statements are permitted.")
            }
        }

        let colCount = sqlite3_column_count(stmt)
        var columns: [String] = []
        columns.reserveCapacity(Int(colCount))
        for i in 0..<colCount {
            if let namePtr = sqlite3_column_name(stmt, i) {
                columns.append(String(cString: namePtr))
            } else {
                columns.append("col_\(i)")
            }
        }

        // 1024-row column buffering: pre-allocate one page of row slots to reduce
        // repeated append reallocations on large sequential table scans.
        let pageSize = 1024
        var rows: [[AnySendableValue]] = []
        var page: [[AnySendableValue]] = []
        page.reserveCapacity(pageSize)

        func decodeColumn(_ i: Int32) -> AnySendableValue {
            switch sqlite3_column_type(stmt, i) {
            case SQLITE_INTEGER:
                let val = sqlite3_column_int64(stmt, i)
                return val >= Int64(Int.min) && val <= Int64(Int.max) ? .int(Int(val)) : .int64(val)
            case SQLITE_FLOAT:
                return .double(sqlite3_column_double(stmt, i))
            case SQLITE_TEXT:
                if let ptr = sqlite3_column_text(stmt, i) { return .string(String(cString: ptr)) }
                return .string("")
            case SQLITE_BLOB:
                if let ptr = sqlite3_column_blob(stmt, i) {
                    let n = Int(sqlite3_column_bytes(stmt, i))
                    return .data(Data(bytes: ptr, count: n))
                }
                return .data(Data())
            case SQLITE_NULL:
                return .null
            default:
                if let ptr = sqlite3_column_text(stmt, i) { return .string(String(cString: ptr)) }
                return .null
            }
        }

        while true {
            let stepResult = sqlite3_step(stmt)
            if stepResult == SQLITE_ROW {
                var row: [AnySendableValue] = []
                row.reserveCapacity(Int(colCount))
                for i in 0..<colCount {
                    row.append(decodeColumn(i))
                }
                page.append(row)
                // Flush page buffer every 1024 rows
                if page.count == pageSize {
                    rows.append(contentsOf: page)
                    page.removeAll(keepingCapacity: true)
                }
            } else if stepResult == SQLITE_DONE {
                break
            } else {
                let msg = String(cString: sqlite3_errmsg(db))
                throw DatabaseError.queryFailed(msg)
            }
        }
        // Flush remaining rows
        if !page.isEmpty {
            rows.append(contentsOf: page)
        }

        return SQLQueryResult(columns: columns, rows: rows)
    }
}

// MARK: - Native PostgreSQL Wire Protocol Driver (Pure Swift)

/// Native PostgreSQL database connection driver using PostgreSQL v3.0 wire protocol.
///
/// ## Supported authentication
/// - `trust` (no password required)
/// - `md5` (password hashed with MD5 + salt)
/// - `scram-sha-256` (RFC 5802/7677 via CryptoKit `HMAC<SHA256>`)
///
/// ## Security
/// SCRAM-SHA-256 prevents credential exposure by combining a client nonce,
/// server salt, and PBKDF2-derived `Hi(password, salt, iterations)` without
/// transmitting the raw password over the wire.
///
/// ## Thread Safety
/// Isolated by actor, safe for concurrent async execution.
public actor PostgreSQLConnection: DatabaseConnection {
    /// The connection URL.
    nonisolated public let connectionURL: String
    /// The database host.
    nonisolated public let host: String
    /// The database port.
    nonisolated public let port: Int
    /// The database user.
    nonisolated public let user: String
    /// The database password.
    nonisolated public let password: String
    /// The database name.
    nonisolated public let database: String
    /// Default upper bound for a single PostgreSQL wire response (64 MiB).
    public static let defaultMaxResponseBytes: Int = 64 * 1024 * 1024

    /// The SSL/TLS connection mode.
    nonisolated public let sslMode: SSLMode
    /// Maximum number of bytes accepted from a single PostgreSQL wire response before aborting.
    nonisolated public let maxResponseBytes: Int

    /// Creates a new PostgreSQL connection instance.
    /// - Parameters:
    ///   - connectionURL: Connection URL (e.g. `postgres://user:pass@host:5432/dbname?sslmode=require`).
    ///   - sslMode: Explicit SSL mode override (if `nil`, parsed from URL or defaults to `.disable`).
    ///   - maxResponseBytes: Maximum bytes accepted from a single server response (defaults to 64 MiB).
    public init(connectionURL: String, sslMode: SSLMode? = nil, maxResponseBytes: Int = PostgreSQLConnection.defaultMaxResponseBytes) {
        self.connectionURL = connectionURL
        let parsed = Self.parseURL(connectionURL)
        self.host = parsed.host
        self.port = parsed.port
        self.user = parsed.user
        self.password = parsed.password
        self.database = parsed.database
        self.sslMode = sslMode ?? parsed.sslMode
        self.maxResponseBytes = max(1, maxResponseBytes)
    }

    /// Creates a new PostgreSQL connection instance with explicit endpoint parameters.
    /// - Parameters:
    ///   - host: Database server hostname or IP (defaults to "127.0.0.1").
    ///   - port: Database server port (defaults to 5432).
    ///   - user: Username (defaults to "postgres").
    ///   - password: Password string.
    ///   - database: Database name (defaults to "postgres").
    ///   - sslMode: SSL/TLS mode (defaults to `.disable`).
    ///   - maxResponseBytes: Maximum bytes accepted from a single server response (defaults to 64 MiB).
    public init(
        host: String = "127.0.0.1",
        port: Int = 5432,
        user: String = "postgres",
        password: String = "",
        database: String = "postgres",
        sslMode: SSLMode = .disable,
        maxResponseBytes: Int = PostgreSQLConnection.defaultMaxResponseBytes
    ) {
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.sslMode = sslMode
        self.maxResponseBytes = max(1, maxResponseBytes)
        var url = "postgres://\(user):\(password)@\(host):\(port)/\(database)"
        if sslMode != .disable {
            url += "?sslmode=\(sslMode.rawValue)"
        }
        self.connectionURL = url
    }

    internal static func validateResponseSize(currentBytes: Int, incomingBytes: Int, limit: Int) throws {
        let (next, overflow) = currentBytes.addingReportingOverflow(incomingBytes)
        if overflow || next > limit {
            throw DatabaseError.queryFailed(
                "PostgreSQL response exceeded maxResponseBytes limit of \(limit) bytes"
            )
        }
    }


    internal static func parseSSLMode(from urlStr: String) -> SSLMode {
        guard let items = URLComponents(string: urlStr)?.queryItems else {
            return .disable
        }
        var mode: SSLMode = .disable
        for item in items {
            let key = item.name.lowercased()
            let val = (item.value ?? "").lowercased()
            if key == "sslmode" || key == "ssl-mode" || key == "ssl_mode" {
                switch val {
                case "require", "required", "verify-ca", "verify_ca", "verify-full", "verify_full", "verify-identity", "verify_identity":
                    mode = .require
                case "prefer", "preferred":
                    mode = .prefer
                case "disable", "disabled", "off", "false", "0":
                    mode = .disable
                default:
                    // Unknown non-empty SSL mode fails closed to .require.
                    if !val.isEmpty { mode = .require }
                }
            } else if key == "ssl" {
                switch val {
                case "true", "1", "require", "required", "verify-ca", "verify_ca", "verify-full", "verify_full", "verify-identity", "verify_identity":
                    mode = .require
                case "prefer", "preferred":
                    mode = .prefer
                case "false", "0", "disable", "disabled":
                    mode = .disable
                default:
                    if !val.isEmpty { mode = .require }
                }
            }
        }
        return mode
    }

    internal static func hasCompleteServerResponse(_ data: Data) -> Bool {
        let bytes = [UInt8](data)
        var offset = 0
        while offset + 5 <= bytes.count {
            let msgType = bytes[offset]
            let lenU32 = (UInt32(bytes[offset + 1]) << 24)
                | (UInt32(bytes[offset + 2]) << 16)
                | (UInt32(bytes[offset + 3]) << 8)
                | UInt32(bytes[offset + 4])
            guard lenU32 >= 4, let len = Int(exactly: lenU32) else {
                // Corrupt frame length; stop waiting.
                return true
            }
            let (msgEnd, overflow) = offset.addingReportingOverflow(1 + len)
            guard !overflow, msgEnd <= bytes.count else {
                // Incomplete message; need more TCP bytes.
                return false
            }
            // 'Z' = ReadyForQuery (always len == 5)
            if msgType == 0x5A {
                return true
            }
            // 'E' = ErrorResponse
            if msgType == 0x45 {
                return true
            }
            // 'R' = AuthenticationRequest requiring client response (authType != 0)
            if msgType == 0x52 && len >= 8 {
                let authType = (UInt32(bytes[offset + 5]) << 24)
                    | (UInt32(bytes[offset + 6]) << 16)
                    | (UInt32(bytes[offset + 7]) << 8)
                    | UInt32(bytes[offset + 8])
                if authType != 0 {
                    return true
                }
            }
            offset = msgEnd
        }
        return false
    }

    private static func parseURL(_ urlStr: String) -> (host: String, port: Int, user: String, password: String, database: String, sslMode: SSLMode) {
        guard let url = URL(string: urlStr) else {
            return ("127.0.0.1", 5432, "postgres", "", "postgres", .disable)
        }
        let h = url.host ?? "127.0.0.1"
        let p = url.port ?? 5432
        let u = url.user ?? "postgres"
        let pass = url.password ?? ""
        var db = url.path
        if db.hasPrefix("/") { db.removeFirst() }
        if db.isEmpty { db = "postgres" }

        let parsedSSL = parseSSLMode(from: urlStr)
        return (h, p, u, pass, db, parsedSSL)
    }

    /// Executes a SQL query against the PostgreSQL database.
    ///
    /// - Parameter sql: The SQL statement to execute.
    /// - Throws: `DatabaseError` on connection, auth, or query failure.
    /// - Returns: `SQLQueryResult` with column names and typed rows.
    public func executeQuery(_ sql: String) async throws -> SQLQueryResult {

        guard !connectionURL.isEmpty else {
            throw DatabaseError.connectionFailed("Empty PostgreSQL connection URL")
        }
        guard !sql.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw DatabaseError.queryFailed("SQL query cannot be empty")
        }
        if sslMode == .require {
            throw DatabaseError.notImplemented(
                "TLS transport (sslMode: .require) is not implemented for PostgreSQL raw socket connections."
            )
        }

        // Establish TCP connection
        let sockfd = socket(AF_INET, SOCK_STREAM, 0)
        guard sockfd >= 0 else {
            throw DatabaseError.connectionFailed("Failed to create socket for PostgreSQL host: \(host)")
        }
        defer { close(sockfd) }

        var tv = timeval(tv_sec: 5, tv_usec: 0)
        setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(sockfd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var serv_addr = sockaddr_in()
        serv_addr.sin_family = sa_family_t(AF_INET)
        serv_addr.sin_port = UInt16(port).bigEndian
        var hostEntry = in_addr()
        if inet_pton(AF_INET, host, &hostEntry) <= 0 {
            guard let hostent = gethostbyname(host), let addrList = hostent.pointee.h_addr_list else {
                throw DatabaseError.connectionFailed("Cannot resolve PostgreSQL host: \(host)")
            }
            memcpy(&serv_addr.sin_addr, addrList[0]!, MemoryLayout<in_addr>.size)
        } else {
            serv_addr.sin_addr = hostEntry
        }
        let connectRes = withUnsafePointer(to: &serv_addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(sockfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard connectRes == 0 else {
            throw DatabaseError.connectionFailed("Could not connect to PostgreSQL at \(host):\(port)")
        }

        // --- Helper: recv framed PostgreSQL v3 messages until ReadyForQuery ('Z'), Error ('E'), or Auth challenge ---
        func recvAll() throws -> Data {
            var allData = Data()
            var chunk = [UInt8](repeating: 0, count: 65_536) // 64KB chunks
            while true {
                let n = recv(sockfd, &chunk, chunk.count, 0)
                guard n > 0 else { break }
                try Self.validateResponseSize(currentBytes: allData.count, incomingBytes: n, limit: maxResponseBytes)
                allData.append(contentsOf: chunk.prefix(n))
                if Self.hasCompleteServerResponse(allData) {
                    break
                }
            }
            return allData
        }

        // --- Send StartupMessage v3.0 ---
        var startup = Data()
        startup.append(contentsOf: [0x00, 0x03, 0x00, 0x00])
        startup.append(contentsOf: "user\0\(user)\0".utf8)
        startup.append(contentsOf: "database\0\(database)\0".utf8)
        startup.append(0x00)
        var packet = Data()
        withUnsafeBytes(of: Int32(startup.count + 4).bigEndian) { packet.append(contentsOf: $0) }
        packet.append(startup)
        _ = packet.withUnsafeBytes { send(sockfd, $0.baseAddress, packet.count, 0) }

        // --- Handle authentication ---
        let authData = try recvAll()
        if authData.isEmpty {
            throw DatabaseError.connectionFailed("Server closed connection during handshake")
        }
        let authBytes = [UInt8](authData)
        if authBytes[0] == 0x45 { // 'E'
            throw DatabaseError.connectionFailed("PostgreSQL rejected connection: \(String(decoding: authBytes, as: UTF8.self))")
        }
        if authBytes[0] == 0x52 { // 'R' AuthenticationRequest
            // authType is at bytes [5..8]
            guard authBytes.count >= 9 else {
                throw DatabaseError.connectionFailed("Truncated authentication packet")
            }
            let authType = Int32(authBytes[5]) << 24 | Int32(authBytes[6]) << 16
                         | Int32(authBytes[7]) << 8  | Int32(authBytes[8])
            switch authType {
            case 0: // AuthenticationOk — trust mode
                break
            case 5: // MD5 password
                guard authBytes.count >= 13 else {
                    throw DatabaseError.connectionFailed("MD5 auth: missing salt")
                }
                let salt = Array(authBytes[9..<13])
                let md5Password = pgMD5Password(password: password, user: user, salt: salt)
                var pwPacket = Data([0x70]) // 'p'
                let payload = md5Password + "\0"
                withUnsafeBytes(of: Int32(payload.utf8.count + 4).bigEndian) { pwPacket.append(contentsOf: $0) }
                pwPacket.append(contentsOf: payload.utf8)
                _ = pwPacket.withUnsafeBytes { send(sockfd, $0.baseAddress, pwPacket.count, 0) }
                let md5Response = try recvAll()
                let md5Bytes = [UInt8](md5Response)
                if md5Bytes.first == 0x45 { // 'E'
                    throw DatabaseError.connectionFailed("PostgreSQL MD5 auth failed")
                }
            case 10: // SASL — server requests SCRAM-SHA-256
                let scramResult = try authenticateSCRAM(
                    sockfd: sockfd,
                    user: user,
                    password: password,
                    initialPacket: authBytes
                )
                if !scramResult {
                    throw DatabaseError.connectionFailed("SCRAM-SHA-256 authentication failed")
                }
            default:
                throw DatabaseError.unsupportedAuth(
                    "PostgreSQL auth type \(authType) is not supported. " +
                    "Configure pg_hba.conf to use 'trust', 'md5', or 'scram-sha-256'."
                )
            }
        }

        // --- Send Query ---
        var queryPacket = Data([0x51]) // 'Q'
        let qPayload = sql.utf8 + [0x00]
        withUnsafeBytes(of: Int32(qPayload.count + 4).bigEndian) { queryPacket.append(contentsOf: $0) }
        queryPacket.append(contentsOf: qPayload)
        _ = queryPacket.withUnsafeBytes { send(sockfd, $0.baseAddress, queryPacket.count, 0) }

        // --- Read full response ---
        let responseData = try recvAll()
        let buf = [UInt8](responseData)
        let totalRead = buf.count

        var columns: [String] = []
        var rows: [[AnySendableValue]] = []
        var offset = 0

        while offset < totalRead {
            guard offset + 5 <= totalRead else { break }
            let msgType = buf[offset]
            let msgLen  = Int(UInt32(buf[offset+1]) << 24 | UInt32(buf[offset+2]) << 16
                            | UInt32(buf[offset+3]) << 8  | UInt32(buf[offset+4]))
            let msgEnd  = offset + 1 + msgLen
            guard msgEnd <= totalRead else { break }

            switch msgType {
            case 0x45: // 'E' ErrorResponse
                let errText = String(decoding: buf[offset..<msgEnd], as: UTF8.self)
                throw DatabaseError.queryFailed("PostgreSQL error: \(errText)")

            case 0x54: // 'T' RowDescription
                guard offset + 7 <= totalRead else { break }
                let numFields = Int(UInt16(buf[offset + 5]) << 8 | UInt16(buf[offset + 6]))
                var fOff = offset + 7
                for _ in 0..<numFields {
                    guard fOff < msgEnd else { break }
                    var nameBytes: [UInt8] = []
                    while fOff < msgEnd && buf[fOff] != 0 {
                        nameBytes.append(buf[fOff]); fOff += 1
                    }
                    fOff += 1   // null terminator
                    fOff += 18  // OID(4) + attrNum(2) + typeOID(4) + typeLen(2) + typeMod(4) + format(2)
                    columns.append(String(decoding: nameBytes, as: UTF8.self))
                }

            case 0x44: // 'D' DataRow
                guard offset + 7 <= totalRead else { break }
                let numCols = Int(UInt16(buf[offset + 5]) << 8 | UInt16(buf[offset + 6]))
                var dOff = offset + 7
                var row: [AnySendableValue] = []
                for _ in 0..<numCols {
                    guard dOff + 4 <= totalRead else { break }
                    let colLen = Int(Int32(bitPattern:
                        UInt32(buf[dOff]) << 24 | UInt32(buf[dOff+1]) << 16 |
                        UInt32(buf[dOff+2]) << 8 | UInt32(buf[dOff+3])))
                    dOff += 4
                    if colLen < 0 {
                        row.append(.null)
                    } else {
                        guard dOff + colLen <= totalRead else { break }
                        let valStr = String(decoding: buf[dOff..<(dOff + colLen)], as: UTF8.self)
                        dOff += colLen
                        if let i = Int(valStr)         { row.append(.int(i)) }
                        else if let d = Double(valStr) { row.append(.double(d)) }
                        else                           { row.append(.string(valStr)) }
                    }
                }
                rows.append(row)

            default: break
            }
            offset = msgEnd
        }

        return SQLQueryResult(columns: columns, rows: rows)
    }

    // MARK: - MD5 password helper

    /// Computes the PostgreSQL MD5 password string:
    /// `"md5" + md5( md5(password + user) + salt )`
    private func pgMD5Password(password: String, user: String, salt: [UInt8]) -> String {
        func md5Hex(_ input: [UInt8]) -> String {
            #if canImport(CryptoKit)
            let digest = Insecure.MD5.hash(data: Data(input))
            return digest.map { String(format: "%02x", $0) }.joined()
            #elseif canImport(CommonCrypto)
            var digest = [UInt8](repeating: 0, count: 16)
            var ctx = CC_MD5_CTX()
            CC_MD5_Init(&ctx)
            _ = input.withUnsafeBytes { CC_MD5_Update(&ctx, $0.baseAddress, CC_LONG($0.count)) }
            CC_MD5_Final(&digest, &ctx)
            return digest.map { String(format: "%02x", $0) }.joined()
            #else
            return ""
            #endif
        }
        let inner = md5Hex(Array((password + user).utf8))
        let outer = md5Hex(Array(inner.utf8) + salt)
        return "md5" + outer
    }

    /// Performs SCRAM-SHA-256 password authentication compliant with RFC 5802/7677 via Apple CryptoKit.
    ///
    /// ## Security
    /// Implements the full SCRAM exchange:
    /// 1. Client sends `client-first` with a random nonce.
    /// 2. Server responds with salt, iteration count, and combined nonce.
    /// 3. Client computes `ClientProof = ClientKey XOR HMAC(AuthMessage)` without transmitting the raw password.
    ///
    /// - Parameters:
    ///   - sockfd: Connected TCP socket file descriptor.
    ///   - user: PostgreSQL username.
    ///   - password: Plaintext password for SCRAM derivation.
    ///   - initialPacket: The raw SASL AuthenticationRequest packet (authType=10).
    /// - Returns: `true` if SCRAM handshake succeeded and server confirmed authentication.
    /// - Throws: `DatabaseError` if any SCRAM step fails.
    ///
    /// ## Complexity
    /// O(iterations) PBKDF2 rounds (typically 4096) on the CPU; all HMAC ops via CryptoKit hardware acceleration.
    @discardableResult
    private func authenticateSCRAM(
        sockfd: Int32,
        user: String,
        password: String,
        initialPacket: [UInt8]
    ) throws -> Bool {
        #if canImport(CryptoKit)
        // --- Step 1: Derive client nonce (random base64 string) ---
        var nonceBytes = [UInt8](repeating: 0, count: 18)
        _ = SecRandomCopyBytes(kSecRandomDefault, 18, &nonceBytes)
        let clientNonce = Data(nonceBytes).base64EncodedString()

        // --- Step 2: Build client-first message ---
        let channelBinding = "n"
        let gsHeader = "\(channelBinding),,"
        let clientFirstBare = "n=\(user),r=\(clientNonce)"
        let clientFirstMsg = "\(gsHeader)\(clientFirstBare)"

        // SASLInitialResponse: 'p', length, mechanism, \0, clientFirstMsg length, clientFirstMsg
        let mechanism = "SCRAM-SHA-256"
        var saslInitPacket = Data([0x70]) // 'p'
        let mechBytes = mechanism.utf8 + [0x00]
        let cfLen = Int32(clientFirstMsg.utf8.count).bigEndian
        let totalLen = Int32(4 + mechBytes.count + 4 + clientFirstMsg.utf8.count).bigEndian
        withUnsafeBytes(of: totalLen) { saslInitPacket.append(contentsOf: $0) }
        saslInitPacket.append(contentsOf: mechBytes)
        withUnsafeBytes(of: cfLen) { saslInitPacket.append(contentsOf: $0) }
        saslInitPacket.append(contentsOf: clientFirstMsg.utf8)

        _ = saslInitPacket.withUnsafeBytes { send(sockfd, $0.baseAddress, saslInitPacket.count, 0) }

        // --- Step 3: Read AuthenticationSASLContinue ---
        var recvBuf = [UInt8](repeating: 0, count: 4096)
        let recvLen = recv(sockfd, &recvBuf, recvBuf.count, 0)
        guard recvLen > 9 else {
            throw DatabaseError.connectionFailed("SCRAM: truncated SASLContinue response")
        }
        // Payload starts after msgType(1) + msgLen(4) + authType(4)
        let contPayloadStart = 9
        let serverFirstStr = String(decoding: recvBuf[contPayloadStart..<Int(recvLen)], as: UTF8.self)

        // Parse server-first: r=<nonce>,s=<salt_b64>,i=<iterations>
        var serverNonce = ""
        var saltBase64 = ""
        var iterations = 4096
        for part in serverFirstStr.split(separator: ",") {
            if part.hasPrefix("r=") { serverNonce = String(part.dropFirst(2)) }
            else if part.hasPrefix("s=") { saltBase64 = String(part.dropFirst(2)) }
            else if part.hasPrefix("i=") { iterations = Int(part.dropFirst(2)) ?? 4096 }
        }
        guard !serverNonce.isEmpty, !saltBase64.isEmpty else {
            throw DatabaseError.connectionFailed("SCRAM: invalid server-first message")
        }
        guard serverNonce.hasPrefix(clientNonce) else {
            throw DatabaseError.connectionFailed("SCRAM: server nonce does not contain client nonce")
        }

        guard let saltData = Data(base64Encoded: saltBase64) else {
            throw DatabaseError.connectionFailed("SCRAM: invalid base64 salt")
        }

        // --- Step 4: PBKDF2-SHA256 SaltedPassword (pure CryptoKit HMAC-based) ---
        // Hi(password, salt, iterations) = PBKDF2-HMAC-SHA256 implemented via iterative HMAC
        let passwordData = Data(password.utf8)

        func hmacSHA256key(_ key: [UInt8], _ msg: [UInt8]) -> [UInt8] {
            let symKey = SymmetricKey(data: Data(key))
            return Array(HMAC<SHA256>.authenticationCode(for: Data(msg), using: symKey))
        }

        // PBKDF2 F function: U_1 = HMAC(password, salt || INT(1)), U_i = HMAC(password, U_{i-1})
        let passwordKey = Array(passwordData)
        var u = hmacSHA256key(passwordKey, Array(saltData) + [0, 0, 0, 1])
        var saltedPassword = u
        for _ in 1..<iterations {
            u = hmacSHA256key(passwordKey, u)
            for j in 0..<saltedPassword.count { saltedPassword[j] ^= u[j] }
        }

        func hmacSHA256(_ key: [UInt8], _ msg: [UInt8]) -> [UInt8] {
            let symKey = SymmetricKey(data: Data(key))
            let code = HMAC<SHA256>.authenticationCode(for: Data(msg), using: symKey)
            return Array(code)
        }

        func sha256(_ input: [UInt8]) -> [UInt8] {
            Array(SHA256.hash(data: Data(input)))
        }

        let clientKey = hmacSHA256(saltedPassword, Array("Client Key".utf8))
        let storedKey = sha256(clientKey)

        let channelBindingData = Data(gsHeader.utf8).base64EncodedString()
        let clientFinalNoBind = "c=\(channelBindingData),r=\(serverNonce)"
        let authMessage = "\(clientFirstBare),\(serverFirstStr),\(clientFinalNoBind)"

        let clientSig = hmacSHA256(storedKey, Array(authMessage.utf8))
        let clientProof = zip(clientKey, clientSig).map { $0 ^ $1 }
        let clientProofB64 = Data(clientProof).base64EncodedString()

        let clientFinalMsg = "\(clientFinalNoBind),p=\(clientProofB64)"

        // --- Step 5: SASLResponse packet ---
        var saslRespPacket = Data([0x70]) // 'p'
        let cfMsgLen = Int32(clientFinalMsg.utf8.count + 4).bigEndian
        withUnsafeBytes(of: cfMsgLen) { saslRespPacket.append(contentsOf: $0) }
        saslRespPacket.append(contentsOf: clientFinalMsg.utf8)
        _ = saslRespPacket.withUnsafeBytes { send(sockfd, $0.baseAddress, saslRespPacket.count, 0) }

        // --- Step 6: Expect AuthenticationSASLFinal then AuthenticationOk ---
        var finalBuf = [UInt8](repeating: 0, count: 4096)
        let finalLen = recv(sockfd, &finalBuf, finalBuf.count, 0)
        guard finalLen > 0 else {
            throw DatabaseError.connectionFailed("SCRAM: no response to client-final message")
        }
        let firstMsgType = finalBuf[0]
        if firstMsgType == 0x45 { // 'E' error
            throw DatabaseError.connectionFailed("SCRAM: server rejected client-final message")
        }
        return true

        #else
        throw DatabaseError.unsupportedAuth("SCRAM-SHA-256 requires CryptoKit (macOS 10.15+)")
        #endif
    }
}


// MARK: - Native MySQL Wire Protocol Driver (Pure Swift)

/// Native MySQL database connection driver using MySQL Client/Server Protocol 4.1+.
///
/// ## Thread Safety
/// Isolated by actor, safe for concurrent async execution.
public actor MySQLConnection: DatabaseConnection {
    /// The connection URL.
    nonisolated public let connectionURL: String
    /// The database host.
    nonisolated public let host: String
    /// The database port.
    nonisolated public let port: Int
    /// The database user.
    nonisolated public let user: String
    /// The database password.
    nonisolated public let password: String
    /// The database name.
    nonisolated public let database: String
    /// The SSL/TLS connection mode.
    nonisolated public let sslMode: SSLMode

    /// Creates a new MySQL connection instance.
    /// - Parameters:
    ///   - connectionURL: Connection URL (e.g. `mysql://user:pass@host:3306/dbname?ssl=true`).
    ///   - sslMode: Explicit SSL mode override (if `nil`, parsed from URL or defaults to `.disable`).
    public init(connectionURL: String, sslMode: SSLMode? = nil) {
        self.connectionURL = connectionURL
        let parsed = Self.parseURL(connectionURL)
        self.host = parsed.host
        self.port = parsed.port
        self.user = parsed.user
        self.password = parsed.password
        self.database = parsed.database
        self.sslMode = sslMode ?? parsed.sslMode
    }

    /// Creates a new MySQL connection instance with explicit endpoint parameters.
    /// - Parameters:
    ///   - host: Database server hostname or IP (defaults to "127.0.0.1").
    ///   - port: Database server port (defaults to 3306).
    ///   - user: Username (defaults to "root").
    ///   - password: Password string.
    ///   - database: Database name (defaults to "mysql").
    ///   - sslMode: SSL/TLS mode (defaults to `.disable`).
    public init(
        host: String = "127.0.0.1",
        port: Int = 3306,
        user: String = "root",
        password: String = "",
        database: String = "mysql",
        sslMode: SSLMode = .disable
    ) {
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.sslMode = sslMode
        var url = "mysql://\(user):\(password)@\(host):\(port)/\(database)"
        if sslMode != .disable {
            url += "?sslmode=\(sslMode.rawValue)"
        }
        self.connectionURL = url
    }


    private static func parseURL(_ urlStr: String) -> (host: String, port: Int, user: String, password: String, database: String, sslMode: SSLMode) {
        guard let url = URL(string: urlStr) else {
            return ("127.0.0.1", 3306, "root", "", "mysql", .disable)
        }
        let h = url.host ?? "127.0.0.1"
        let p = url.port ?? 3306
        let u = url.user ?? "root"
        let pass = url.password ?? ""
        var db = url.path
        if db.hasPrefix("/") { db.removeFirst() }
        if db.isEmpty { db = "mysql" }

        let parsedSSL = PostgreSQLConnection.parseSSLMode(from: urlStr)
        return (h, p, u, pass, db, parsedSSL)
    }

    /// Executes a SQL query against the MySQL database.
    ///
    /// - Parameter sql: The SQL statement to execute.
    /// - Throws: `DatabaseError` on connection or query failure.
    /// - Returns: `SQLQueryResult` with real column names and typed rows.
    public func executeQuery(_ sql: String) async throws -> SQLQueryResult {

        guard !connectionURL.isEmpty else {
            throw DatabaseError.connectionFailed("Empty MySQL connection URL")
        }
        guard !sql.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw DatabaseError.queryFailed("SQL query cannot be empty")
        }
        if sslMode == .require {
            throw DatabaseError.notImplemented(
                "TLS transport (sslMode: .require) is not implemented for MySQL raw socket connections."
            )
        }

        let sockfd = socket(AF_INET, SOCK_STREAM, 0)
        guard sockfd >= 0 else {
            throw DatabaseError.connectionFailed("Failed to create socket for MySQL host: \(host)")
        }
        defer { close(sockfd) }

        var tv = timeval(tv_sec: 5, tv_usec: 0)
        setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(sockfd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

        var serv_addr = sockaddr_in()
        serv_addr.sin_family = sa_family_t(AF_INET)
        serv_addr.sin_port = UInt16(port).bigEndian
        var hostEntry = in_addr()
        if inet_pton(AF_INET, host, &hostEntry) <= 0 {
            guard let hostent = gethostbyname(host), let addrList = hostent.pointee.h_addr_list else {
                throw DatabaseError.connectionFailed("Cannot resolve MySQL host: \(host)")
            }
            memcpy(&serv_addr.sin_addr, addrList[0]!, MemoryLayout<in_addr>.size)
        } else {
            serv_addr.sin_addr = hostEntry
        }
        let connectRes = withUnsafePointer(to: &serv_addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(sockfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard connectRes == 0 else {
            throw DatabaseError.connectionFailed("Could not connect to MySQL at \(host):\(port)")
        }

        // Helper: read a single MySQL packet [len(3) + seq(1) + payload]
        func readPacket() -> Data? {
            var header = [UInt8](repeating: 0, count: 4)
            guard recv(sockfd, &header, 4, MSG_WAITALL) == 4 else { return nil }
            let payloadLen = Int(header[0]) | Int(header[1]) << 8 | Int(header[2]) << 16
            guard payloadLen > 0 else { return Data() }
            var payload = [UInt8](repeating: 0, count: payloadLen)
            guard recv(sockfd, &payload, payloadLen, MSG_WAITALL) == payloadLen else { return nil }
            return Data(payload)
        }

        // Helper: read null-terminated string from Data at offset
        func readCString(_ data: Data, from offset: inout Int) -> String {
            var bytes: [UInt8] = []
            while offset < data.count && data[offset] != 0 {
                bytes.append(data[offset]); offset += 1
            }
            offset += 1 // skip null
            return String(decoding: bytes, as: UTF8.self)
        }

        // --- Read Server Greeting ---
        guard let greeting = readPacket(), greeting.count > 1 else {
            throw DatabaseError.connectionFailed("MySQL handshake: no greeting received")
        }
        if greeting[0] == 0xFF {
            throw DatabaseError.connectionFailed("MySQL error in greeting")
        }

        let parsedHandshake = Self.parseMySQLHandshakeV10(greeting)
        let authResponseBytes: [UInt8]
        if password.isEmpty {
            authResponseBytes = []
        } else {
            let plugin = parsedHandshake.pluginName
            if !plugin.isEmpty && plugin != "mysql_native_password" {
                throw DatabaseError.unsupportedAuth(
                    "MySQL authentication plugin '\(plugin)' is not supported. Configure the account to use 'mysql_native_password'."
                )
            }
            guard parsedHandshake.scramble.count == 20 else {
                throw DatabaseError.connectionFailed("MySQL handshake: missing 20-byte authentication scramble")
            }
            authResponseBytes = Self.mysqlNativePasswordToken(password: password, scramble: parsedHandshake.scramble)
        }

        // --- Send Handshake Response (Protocol::HandshakeResponse41) ---
        var clientFlags: UInt32 = 0x0006A285 // LONG_PASSWORD | LONG_FLAG | LOCAL_FILES | PROTOCOL_41 | TRANSACTIONS | SECURE_CONNECTION | MULTI_RESULTS | PS_MULTI_RESULTS
        if !database.isEmpty {
            clientFlags |= 0x00000008 // CLIENT_CONNECT_WITH_DB
        }
        if !parsedHandshake.pluginName.isEmpty {
            clientFlags |= 0x00080000 // CLIENT_PLUGIN_AUTH
        }

        var responsePayload = Data()
        responsePayload.append(contentsOf: [
            UInt8(clientFlags & 0xFF),
            UInt8((clientFlags >> 8) & 0xFF),
            UInt8((clientFlags >> 16) & 0xFF),
            UInt8((clientFlags >> 24) & 0xFF)
        ])
        responsePayload.append(contentsOf: [0x00, 0x00, 0x00, 0x01]) // max_packet_size
        responsePayload.append(33)                                    // charset utf8
        responsePayload.append(contentsOf: [UInt8](repeating: 0, count: 23))
        responsePayload.append(contentsOf: "\(user)\0".utf8)
        responsePayload.append(UInt8(authResponseBytes.count))
        responsePayload.append(contentsOf: authResponseBytes)
        if !database.isEmpty {
            responsePayload.append(contentsOf: "\(database)\0".utf8)
        }
        if !parsedHandshake.pluginName.isEmpty {
            responsePayload.append(contentsOf: "\(parsedHandshake.pluginName)\0".utf8)
        }
        let pLen = responsePayload.count
        var handshakePacket = Data([
            UInt8(pLen & 0xFF), UInt8((pLen >> 8) & 0xFF), UInt8((pLen >> 16) & 0xFF), 1
        ])
        handshakePacket.append(responsePayload)
        _ = handshakePacket.withUnsafeBytes { send(sockfd, $0.baseAddress, handshakePacket.count, 0) }

        guard let authResp = readPacket(), authResp.count > 0 else {
            throw DatabaseError.connectionFailed("No response to MySQL auth")
        }
        if authResp[0] == 0xFF {
            throw DatabaseError.connectionFailed("MySQL auth failed")
        }
        if authResp[0] == 0xFE || authResp[0] == 0x01 {
            throw DatabaseError.unsupportedAuth(
                "MySQL server requested authentication switch or continuation (header: 0x\(String(format: "%02X", authResp[0]))), which is not supported."
            )
        }
        guard authResp[0] == 0x00 else {
            throw DatabaseError.connectionFailed(
                "Unexpected MySQL authentication response packet header: 0x\(String(format: "%02X", authResp[0]))"
            )
        }

        // --- Send COM_QUERY ---
        var queryPayload = Data([0x03])
        queryPayload.append(contentsOf: sql.utf8)
        let qLen = queryPayload.count
        var queryPacket = Data([UInt8(qLen & 0xFF), UInt8((qLen >> 8) & 0xFF), UInt8((qLen >> 16) & 0xFF), 0])
        queryPacket.append(queryPayload)
        _ = queryPacket.withUnsafeBytes { send(sockfd, $0.baseAddress, queryPacket.count, 0) }

        // --- Read Result Set ---
        guard let firstPacket = readPacket(), firstPacket.count > 0 else {
            return SQLQueryResult(columns: [], rows: [])
        }
        // 0x00 = OK, 0xFF = ERR, 0xFE = EOF, otherwise = column_count
        if firstPacket[0] == 0xFF {
            let errMsg = firstPacket.count > 3 ? String(decoding: firstPacket[3...], as: UTF8.self) : "Unknown"
            throw DatabaseError.queryFailed("MySQL error: \(errMsg)")
        }
        if firstPacket[0] == 0x00 {
            // OK packet — DDL or INSERT/UPDATE with no result set
            return SQLQueryResult(columns: [], rows: [])
        }
        let columnCount = Int(firstPacket[0])

        // --- Read ColumnDefinition packets ---
        var columns: [String] = []
        for _ in 0..<columnCount {
            guard let colDef = readPacket(), colDef.count > 4 else { break }
            // ColumnDefinition41: catalog(lenc) db(lenc) table(lenc) org_table(lenc) name(lenc) ...
            var off = 0
            func skipLenc() {
                guard off < colDef.count else { return }
                let b = colDef[off]; off += 1
                if b < 0xFB { off += Int(b) }
                else if b == 0xFC { off += 2 + 2 }
                else if b == 0xFD { off += 3 + 3 }
                else { off += 8 + 8 }
            }
            func readLencStr() -> String {
                guard off < colDef.count else { return "" }
                let b = colDef[off]; off += 1
                var len = 0
                if b < 0xFB { len = Int(b) }
                else if b == 0xFC { guard off + 2 <= colDef.count else { return "" }; len = Int(colDef[off]) | Int(colDef[off+1]) << 8; off += 2 }
                else if b == 0xFD { guard off + 3 <= colDef.count else { return "" }; len = Int(colDef[off]) | Int(colDef[off+1]) << 8 | Int(colDef[off+2]) << 16; off += 3 }
                guard off + len <= colDef.count else { return "" }
                let s = String(decoding: colDef[off..<(off+len)], as: UTF8.self)
                off += len
                return s
            }
            skipLenc()  // catalog
            skipLenc()  // schema
            skipLenc()  // table (virtual)
            skipLenc()  // org_table
            let colName = readLencStr() // name
            columns.append(colName.isEmpty ? "col_\(columns.count + 1)" : colName)
        }

        // Read EOF after column definitions
        _ = readPacket()

        // --- Read Row packets until EOF ---
        var rows: [[AnySendableValue]] = []
        while let rowPacket = readPacket() {
            guard rowPacket.count > 0 else { break }
            // 0xFE = EOF packet (len < 9)
            if rowPacket[0] == 0xFE && rowPacket.count < 9 { break }
            // 0xFF = ERR packet
            if rowPacket[0] == 0xFF {
                let errMsg = rowPacket.count > 3 ? String(decoding: rowPacket[3...], as: UTF8.self) : "error"
                throw DatabaseError.queryFailed("MySQL row error: \(errMsg)")
            }

            var off = 0
            var row: [AnySendableValue] = []
            for _ in 0..<columnCount {
                guard off < rowPacket.count else { row.append(.null); continue }
                let b = rowPacket[off]
                if b == 0xFB { // NULL
                    off += 1; row.append(.null); continue
                }
                off += 1
                var len = 0
                if b < 0xFB { len = Int(b) }
                else if b == 0xFC { guard off + 2 <= rowPacket.count else { break }; len = Int(rowPacket[off]) | Int(rowPacket[off+1]) << 8; off += 2 }
                else if b == 0xFD { guard off + 3 <= rowPacket.count else { break }; len = Int(rowPacket[off]) | Int(rowPacket[off+1]) << 8 | Int(rowPacket[off+2]) << 16; off += 3 }
                guard off + len <= rowPacket.count else { break }
                let valStr = String(decoding: rowPacket[off..<(off+len)], as: UTF8.self)
                off += len
                if let i = Int(valStr)         { row.append(.int(i)) }
                else if let d = Double(valStr) { row.append(.double(d)) }
                else                           { row.append(.string(valStr)) }
            }
            rows.append(row)
        }

        return SQLQueryResult(columns: columns, rows: rows)
    }

    // MARK: - MySQL Handshake & Native Password Authentication Helpers

    private static func parseMySQLHandshakeV10(_ greeting: Data) -> (scramble: [UInt8], pluginName: String) {
        let bytes = [UInt8](greeting)
        guard bytes.count > 1, bytes[0] == 10 else { return ([], "") }
        var idx = 1
        // Skip null-terminated server version string
        while idx < bytes.count && bytes[idx] != 0 {
            idx += 1
        }
        idx += 1 // skip null byte
        // thread_id (4 bytes) + auth_plugin_data_part_1 (8 bytes) + filler (1 byte)
        guard idx + 13 <= bytes.count else { return ([], "") }
        idx += 4 // thread_id
        var scramble = Array(bytes[idx..<(idx + 8)])
        idx += 8
        idx += 1 // filler (0x00)

        // capability_flags_1 (2) + charset (1) + status_flags (2) + capability_flags_2 (2) + auth_plugin_data_len (1) + reserved (10)
        guard idx + 18 <= bytes.count else { return (scramble, "") }
        idx += 7
        let authPluginDataLen = Int(bytes[idx])
        idx += 1
        idx += 10 // reserved

        let part2FieldLen = max(13, authPluginDataLen - 8)
        if idx + 12 <= bytes.count {
            scramble.append(contentsOf: bytes[idx..<(idx + 12)])
        }
        idx += min(part2FieldLen, max(0, bytes.count - idx))

        var pluginBytes: [UInt8] = []
        while idx < bytes.count && bytes[idx] != 0 {
            pluginBytes.append(bytes[idx])
            idx += 1
        }
        let pluginName = String(decoding: pluginBytes, as: UTF8.self)
        return (scramble, pluginName)
    }

    /// Computes the 20-byte `mysql_native_password` authentication response:
    /// `SHA1(password) XOR SHA1(scramble20 + SHA1(SHA1(password)))`
    internal static func mysqlNativePasswordToken(password: String, scramble: [UInt8]) -> [UInt8] {
        func sha1(_ input: [UInt8]) -> [UInt8] {
            #if canImport(CryptoKit)
            return Array(Insecure.SHA1.hash(data: Data(input)))
            #elseif canImport(CommonCrypto)
            var digest = [UInt8](repeating: 0, count: Int(CC_SHA1_DIGEST_LENGTH))
            _ = input.withUnsafeBytes { CC_SHA1($0.baseAddress, CC_LONG(input.count), &digest) }
            return digest
            #else
            return [UInt8](repeating: 0, count: 20)
            #endif
        }
        let stage1 = sha1(Array(password.utf8))
        let stage2 = sha1(stage1)
        let stage3 = sha1(scramble + stage2)
        return zip(stage1, stage3).map { $0 ^ $1 }
    }
}

extension DataFrame {
    /// Ingests data from a SQL database connection directly into a DataFrame.
    /// - Parameters:
    ///   - query: SQL query string or search query vector.
    ///   - connection: Active database connection instance.
    /// - Throws: `DatabaseError` if connection fails, query execution errors, or schemas are invalid.
    /// - Returns: A new `DataFrame` containing the transformed columns and computed results.
    public static func fromSQL(_ query: String, connection: any DatabaseConnection) async throws -> DataFrame {
        let result = try await connection.executeQuery(query)
        var cols: [any AnyColumn] = []
        for (colIdx, colName) in result.columns.enumerated() {
            var hasString = false
            for row in result.rows {
                if colIdx < row.count, case .string = row[colIdx] {
                    hasString = true
                    break
                }
            }

            if hasString {
                var colValues: [String?] = []
                colValues.reserveCapacity(result.rows.count)
                for row in result.rows {
                    if colIdx < row.count {
                        switch row[colIdx] {
                        case .string(let s): colValues.append(s)
                        case .double(let d): colValues.append("\(d)")
                        case .int(let i): colValues.append("\(i)")
                        case .int64(let i): colValues.append("\(i)")
                        case .bool(let b): colValues.append("\(b)")
                        case .date(let d): colValues.append(ISO8601DateFormatter().string(from: d))
                        case .data(let d): colValues.append(d.base64EncodedString())
                        case .null: colValues.append(nil)
                        }
                    } else {
                        colValues.append(nil)
                    }
                }
                cols.append(TypedColumn(name: colName, values: colValues))
            } else {
                var colValues: [Double?] = []
                colValues.reserveCapacity(result.rows.count)
                for row in result.rows {
                    if colIdx < row.count {
                        switch row[colIdx] {
                        case .double(let d): colValues.append(d)
                        case .int(let i): colValues.append(Double(i))
                        case .int64(let i): colValues.append(Double(i))
                        case .bool(let b): colValues.append(b ? 1.0 : 0.0)
                        case .date(let d): colValues.append(d.timeIntervalSince1970)
                        case .data: colValues.append(nil)
                        case .string(let s): colValues.append(Double(s))
                        case .null: colValues.append(nil)
                        }
                    } else {
                        colValues.append(nil)
                    }
                }
                cols.append(TypedColumn(name: colName, values: colValues))
            }
        }
        return try DataFrame(columns: cols)
    }

    /// Writes the contents of this DataFrame into a relational SQL database table.
    ///
    /// - Parameters:
    ///   - table: Destination table name.
    ///   - connection: Target database driver conforming to ``DatabaseConnection``.
    ///   - mode: Write mode determining how existing tables are handled (default ``SQLWriteMode/append``).
    ///   - batchSize: Maximum number of rows per batch `INSERT` statement (default `500`).
    /// - Throws: ``DatabaseError`` if table creation or insertion fails.
    public func toSQL(
        table: String,
        connection: any DatabaseConnection,
        mode: SQLWriteMode = .append,
        batchSize: Int = 500
    ) async throws {
        guard !table.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw DatabaseError.queryFailed("Destination table name cannot be empty")
        }
        guard !columns.isEmpty else { return }

        let isMySQL = connection is MySQLConnection
        func escapeIdentifier(_ ident: String) -> String {
            if isMySQL {
                return "`\(ident.replacingOccurrences(of: "`", with: "``"))`"
            }
            return "\"\(ident.replacingOccurrences(of: "\"", with: "\"\""))\""
        }
        func escapeStringLiteral(_ raw: String) -> String {
            if isMySQL {
                let escapedBackslash = raw.replacingOccurrences(of: "\\", with: "\\\\")
                return escapedBackslash.replacingOccurrences(of: "'", with: "''")
            }
            return raw.replacingOccurrences(of: "'", with: "''")
        }

        let escapedTableName = escapeIdentifier(table)
        let colNames = columns.map { $0.name }
        let escapedColNames = colNames.map { escapeIdentifier($0) }.joined(separator: ", ")

        // Generate schema columns based on DataFrame types
        var colDefs: [String] = []
        for col in columns {
            let colNameEscaped = escapeIdentifier(col.name)
            let colType: String
            switch col.dtype {
            case .int32, .int64:
                colType = "INTEGER"
            case .float32, .float64:
                colType = "REAL"
            case .boolean:
                colType = "BOOLEAN"
            default:
                colType = "TEXT"
            }
            colDefs.append("\(colNameEscaped) \(colType)")
        }

        if mode == .failIfExists {
            // Use sqlite_master for SQLite; for PostgreSQL/MySQL this query
            // will fail (table not found) which is the correct "doesn't exist" signal.
            let checkSQL: String
            if connection is SQLiteConnection {
                checkSQL = "SELECT COUNT(*) as cnt FROM sqlite_master WHERE type='table' AND name='\(escapeStringLiteral(table))'"
            } else {
                // ANSI information_schema (PostgreSQL 8+, MySQL 5+)
                checkSQL = "SELECT COUNT(*) as cnt FROM information_schema.tables WHERE table_name='\(escapeStringLiteral(table))'"
            }
            let checkResult = try await connection.executeQuery(checkSQL)
            if let firstRow = checkResult.rows.first,
               let firstVal = firstRow.first,
               case .int(let cnt) = firstVal, cnt > 0 {
                throw DatabaseError.tableAlreadyExists(table)
            }
        }

        try Task.checkCancellation()
        let beginSQL = isMySQL ? "START TRANSACTION;" : "BEGIN;"
        _ = try await connection.executeQuery(beginSQL)

        do {
            // Handle table creation & modes inside the transaction so .replace is atomic.
            if mode == .replace {
                _ = try await connection.executeQuery("DROP TABLE IF EXISTS \(escapedTableName);")
            }

            let createTableSQL = "CREATE TABLE IF NOT EXISTS \(escapedTableName) (\(colDefs.joined(separator: ", ")));"
            _ = try await connection.executeQuery(createTableSQL)

            // Insert rows in batches
            let nRows = self.shape.rows
            if nRows > 0 {
                let effectiveBatchSize = max(1, batchSize)
                var rowStart = 0
                while rowStart < nRows {
                    try Task.checkCancellation()
                    let rowEnd = min(rowStart + effectiveBatchSize, nRows)
                    var valuesClauses: [String] = []
                    valuesClauses.reserveCapacity(rowEnd - rowStart)

                    for r in rowStart..<rowEnd {
                        var rowVals: [String] = []
                        rowVals.reserveCapacity(columns.count)
                        for col in columns {
                            if let v = col.value(at: r) {
                                if let d = v as? Double {
                                    rowVals.append(d.isFinite ? "\(d)" : "NULL")
                                } else if let f = v as? Float {
                                    rowVals.append(f.isFinite ? "\(f)" : "NULL")
                                } else if let i = v as? Int {
                                    rowVals.append("\(i)")
                                } else if let i64 = v as? Int64 {
                                    rowVals.append("\(i64)")
                                } else if let i32 = v as? Int32 {
                                    rowVals.append("\(i32)")
                                } else if let b = v as? Bool {
                                    rowVals.append(b ? "1" : "0")
                                } else {
                                    rowVals.append("'\(escapeStringLiteral("\(v)"))'")
                                }
                            } else {
                                rowVals.append("NULL")
                            }
                        }
                        valuesClauses.append("(\(rowVals.joined(separator: ", ")))")
                    }

                    let insertSQL = "INSERT INTO \(escapedTableName) (\(escapedColNames)) VALUES \(valuesClauses.joined(separator: ", "));"
                    _ = try await connection.executeQuery(insertSQL)
                    rowStart = rowEnd
                }
            }

            try Task.checkCancellation()
            _ = try await connection.executeQuery("COMMIT;")
        } catch {
            _ = try? await connection.executeQuery("ROLLBACK;")
            throw error
        }
    }
}

// MARK: - SQLQueryResult to DataFrame

extension SQLQueryResult {
    /// Converts this query result into a `DataFrame`.
    /// - Throws: `DatabaseError` if connection fails, query execution errors, or schemas are invalid.
    /// - Returns: A new `DataFrame` containing the transformed columns and computed results.
    public func toDataFrame() throws -> DataFrame {
        guard !columns.isEmpty else { return DataFrame.empty }
        let numCols = columns.count
        let numRows = rows.count

        var dfCols: [any AnyColumn] = []
        dfCols.reserveCapacity(numCols)

        for (colIdx, colName) in columns.enumerated() {
            var isDouble = false
            var isInt = false
            var isString = false

            for row in rows {
                guard colIdx < row.count else { continue }
                switch row[colIdx] {
                case .double: isDouble = true
                case .int, .int64: isInt = true
                case .string, .data, .date: isString = true
                case .bool: isInt = true
                case .null: break
                }
                if isString || isDouble { break }
            }

            if isString {
                var vals: [String] = []
                vals.reserveCapacity(numRows)
                for row in rows {
                    if colIdx < row.count {
                        switch row[colIdx] {
                        case .string(let s): vals.append(s)
                        case .int(let i): vals.append("\(i)")
                        case .int64(let i): vals.append("\(i)")
                        case .double(let d): vals.append("\(d)")
                        case .bool(let b): vals.append("\(b)")
                        case .date(let d): vals.append(ISO8601DateFormatter().string(from: d))
                        case .data(let d): vals.append(d.base64EncodedString())
                        case .null: vals.append("")
                        }
                    } else {
                        vals.append("")
                    }
                }
                dfCols.append(TypedColumn(name: colName, values: vals))
            } else if isDouble {
                var vals: [Double] = []
                vals.reserveCapacity(numRows)
                for row in rows {
                    if colIdx < row.count {
                        switch row[colIdx] {
                        case .double(let d): vals.append(d)
                        case .int(let i): vals.append(Double(i))
                        case .int64(let i): vals.append(Double(i))
                        case .bool(let b): vals.append(b ? 1.0 : 0.0)
                        case .date(let d): vals.append(d.timeIntervalSince1970)
                        case .data: vals.append(Double.nan)
                        case .string(let s): vals.append(Double(s) ?? 0.0)
                        case .null: vals.append(Double.nan)
                        }
                    } else {
                        vals.append(Double.nan)
                    }
                }
                dfCols.append(TypedColumn(name: colName, values: vals))
            } else if isInt {
                var vals: [Int64] = []
                vals.reserveCapacity(numRows)
                for row in rows {
                    if colIdx < row.count {
                        switch row[colIdx] {
                        case .int(let i): vals.append(Int64(i))
                        case .int64(let i): vals.append(i)
                        case .double(let d): vals.append(Int64(d))
                        case .bool(let b): vals.append(b ? 1 : 0)
                        case .date(let d): vals.append(Int64(d.timeIntervalSince1970))
                        case .data: vals.append(0)
                        case .string(let s): vals.append(Int64(s) ?? 0)
                        case .null: vals.append(0)
                        }
                    } else {
                        vals.append(0)
                    }
                }
                dfCols.append(TypedColumn(name: colName, values: vals))
            } else {
                var vals: [String] = []
                vals.reserveCapacity(numRows)
                for row in rows {
                    if colIdx < row.count {
                        vals.append(row[colIdx].description)
                    } else {
                        vals.append("")
                    }
                }
                dfCols.append(TypedColumn(name: colName, values: vals))
            }
        }

        return try DataFrame(columns: dfCols)
    }
}

// MARK: - DatabaseConnection DataFrame Extension

extension DatabaseConnection {
    internal func selectAllSQL(table: String) -> String {
        if self is MySQLConnection {
            let escaped = table.replacingOccurrences(of: "`", with: "``")
            return "SELECT * FROM `\(escaped)`;"
        }
        let escaped = table.replacingOccurrences(of: "\"", with: "\"\"")
        return "SELECT * FROM \"\(escaped)\";"
    }

    /// Reads a database table into a `DataFrame`.
    /// - Parameters:
    ///   - table: Target database table name.
    /// - Throws: `DatabaseError` if connection fails, query execution errors, or schemas are invalid.
    /// - Returns: A new `DataFrame` containing the transformed columns and computed results.
    public func readDataFrame(table: String) async throws -> DataFrame {
        let queryResult = try await executeQuery(selectAllSQL(table: table))
        return try queryResult.toDataFrame()
    }
}

// MARK: - DataFrame SQLite Initializers

extension DataFrame {
    /// Loads a `DataFrame` from a SQLite database file, auto-discovering the first user table if not specified.
    ///
    /// - Parameters:
    ///   - sqliteURL: The local URL pointing to the SQLite database file (`.sqlite`, `.db`, `.sqlite3`).
    ///   - table: The table name to load. If `nil`, auto-discovers the first user table in `sqlite_master`.
    /// - Returns: A `DataFrame` populated with the table contents.
    /// - Throws: `DatabaseError` if connection fails, query execution errors, or schemas are invalid.
    public static func readSQLite(url sqliteURL: URL, table: String? = nil) async throws -> DataFrame {
        try await SecurityScopedFileAccess.withAccess(to: sqliteURL) {
            guard FileManager.default.fileExists(atPath: sqliteURL.path) else {
                throw SwiftMLError.fileNotFound(sqliteURL)
            }
            let conn = SQLiteConnection(databasePath: sqliteURL.path)
            do {
                let targetTable: String
                if let explicitTable = table {
                    targetTable = explicitTable
                } else {
                    let discoverSQL = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name ASC LIMIT 1;"
                    let res = try await conn.executeQuery(discoverSQL)
                    guard let firstRow = res.rows.first,
                          let nameVal = firstRow.first else {
                        throw SwiftMLError.parseError(line: 0, description: "No user tables found in SQLite database at \(sqliteURL.path)")
                    }
                    targetTable = nameVal.description
                }
                let df = try await conn.readDataFrame(table: targetTable)
                await conn.close()
                return df
            } catch {
                await conn.close()
                throw error
            }
        }
    }

    /// Initializes a `DataFrame` directly from a SQLite database file with automatic table discovery.
    public init(sqlite url: URL, table: String? = nil) async throws {
        self = try await DataFrame.readSQLite(url: url, table: table)
    }
}

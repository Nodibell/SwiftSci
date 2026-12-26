import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftDatabase

@Suite("SwiftDatabase Wave 1B Audit Regression Tests (AI-SYS-05, 06, 07)")
struct DatabaseAuditWave1BTests {

    @Test("AI-SYS-05: PostgreSQL and MySQL URL parsing maps verify-ca/verify-full/verify_identity/required/ssl=1 to .require")
    func testFailClosedSSLURLParsing() {
        let requireURLs = [
            "postgres://u:p@localhost:5432/db?sslmode=verify-ca",
            "postgres://u:p@localhost:5432/db?sslmode=verify-full",
            "postgres://u:p@localhost:5432/db?sslmode=verify_ca",
            "postgres://u:p@localhost:5432/db?sslmode=required",
            "postgres://u:p@localhost:5432/db?ssl=1",
            "mysql://u:p@localhost:3306/db?ssl-mode=VERIFY_IDENTITY",
            "mysql://u:p@localhost:3306/db?ssl-mode=REQUIRED",
            "mysql://u:p@localhost:3306/db?ssl=true",
        ]
        for url in requireURLs {
            #expect(PostgreSQLConnection.parseSSLMode(from: url) == .require, "Expected .require for \(url)")
        }

        let pg = PostgreSQLConnection(connectionURL: "postgres://u:p@localhost:5432/db?sslmode=verify-full")
        #expect(pg.sslMode == .require)

        let my = MySQLConnection(connectionURL: "mysql://u:p@localhost:3306/db?ssl-mode=VERIFY_IDENTITY")
        #expect(my.sslMode == .require)
    }

    @Test("AI-SYS-06: PostgreSQL v3 message framing does not truncate on 'Z' bytes inside DataRow payloads")
    func testPostgresV3FramingIgnoresZInPayload() {
        // Build a valid PG DataRow ('D') containing "Zurich" and "2026-01-01T00:00:00Z" (both contain 0x5A = 'Z')
        var dataRowPayload = Data()
        let colCount = UInt16(1).bigEndian
        withUnsafeBytes(of: colCount) { dataRowPayload.append(contentsOf: $0) }
        let valBytes = Data("Zurich 2026-01-01T00:00:00Z".utf8)
        let valLen = UInt32(valBytes.count).bigEndian
        withUnsafeBytes(of: valLen) { dataRowPayload.append(contentsOf: $0) }
        dataRowPayload.append(valBytes)

        var chunk1 = Data([0x44]) // 'D' DataRow
        let rowFrameLen = UInt32(4 + dataRowPayload.count).bigEndian
        withUnsafeBytes(of: rowFrameLen) { chunk1.append(contentsOf: $0) }
        chunk1.append(dataRowPayload)

        // Chunk 1 contains 'Z' (0x5A) inside payload, but NO ReadyForQuery message yet!
        #expect(chunk1.contains(0x5A))
        #expect(PostgreSQLConnection.hasCompleteServerResponse(chunk1) == false)

        // Append ReadyForQuery ('Z', len=5, status='I')
        var full = chunk1
        full.append(contentsOf: [0x5A, 0x00, 0x00, 0x00, 0x05, 0x49])
        #expect(PostgreSQLConnection.hasCompleteServerResponse(full) == true)
    }

    private actor FailingBatchConnection: DatabaseConnection {
        private let inner: SQLiteConnection
        private var insertCount = 0
        private let failOnInsert: Int

        init(inner: SQLiteConnection, failOnInsert: Int) {
            self.inner = inner
            self.failOnInsert = failOnInsert
        }

        func executeQuery(_ sql: String) async throws -> SQLQueryResult {
            if sql.uppercased().hasPrefix("INSERT ") {
                insertCount += 1
                if insertCount == failOnInsert {
                    throw DatabaseError.queryFailed("Simulated mid-batch failure")
                }
            }
            return try await inner.executeQuery(sql)
        }
    }

    @Test("AI-SYS-07: DataFrame.toSQL serializes non-finite floats as NULL and rolls back atomically on mid-batch failure")
    func testToSQLNonFiniteAndAtomicReplaceRollback() async throws {
        let sqlite = SQLiteConnection(databasePath: ":memory:")

        // 1. Non-finite Double and Float serialize as NULL without SQL errors
        let dfNonFinite = try DataFrame(columns: [
            TypedColumn<Double>(name: "d", values: [1.5, .infinity, -.infinity, .nan]),
            TypedColumn<Float>(name: "f", values: [2.5, .infinity, -.infinity, .nan]),
        ])
        try await dfNonFinite.toSQL(table: "metrics", connection: sqlite, mode: .replace)
        let res = try await sqlite.executeQuery("SELECT d, f FROM metrics;")
        #expect(res.rows.count == 4)
        #expect(res.rows[0][0] == .double(1.5))
        #expect(res.rows[1][0] == .null)
        #expect(res.rows[2][0] == .null)
        #expect(res.rows[3][0] == .null)
        #expect(res.rows[1][1] == .null)

        // 2. Mid-batch failure during .replace rolls back and preserves prior 4 rows
        let failingConn = FailingBatchConnection(inner: sqlite, failOnInsert: 2)
        let replacement = try DataFrame(columns: [
            TypedColumn<Double>(name: "d", values: [10.0, 20.0, 30.0, 40.0]),
            TypedColumn<Float>(name: "f", values: [1.0, 2.0, 3.0, 4.0]),
        ])
        await #expect(throws: DatabaseError.self) {
            try await replacement.toSQL(table: "metrics", connection: failingConn, mode: .replace, batchSize: 2)
        }

        // Original table must remain intact after rollback
        let afterRollback = try await sqlite.executeQuery("SELECT d FROM metrics;")
        #expect(afterRollback.rows.count == 4)
        #expect(afterRollback.rows[0][0] == .double(1.5))
    }
}

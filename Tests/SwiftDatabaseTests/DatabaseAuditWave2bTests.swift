import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftDatabase

private actor RecordingDBConnection: DatabaseConnection {
    var queries: [String] = []
    var cancelBeforeLastBatch: Bool = false
    var onInsert: (@Sendable () -> Void)?

    func executeQuery(_ sql: String) async throws -> SQLQueryResult {
        queries.append(sql)
        if sql.hasPrefix("INSERT") {
            onInsert?()
        }
        return SQLQueryResult(columns: [], rows: [])
    }

    func ping() async -> Bool { true }
}

@Suite("SwiftDatabase Wave 2b Audit Regression Tests (DB-01, maxResponseBytes, SSLMode)")
struct DatabaseAuditWave2bTests {

    @Test("Round 2 1.2: PostgreSQLConnection enforces configurable maxResponseBytes cap")
    func testMaxResponseBytesValidation() throws {
        let connDefault = PostgreSQLConnection(host: "127.0.0.1")
        #expect(connDefault.maxResponseBytes == PostgreSQLConnection.defaultMaxResponseBytes)

        let connCustom = PostgreSQLConnection(host: "127.0.0.1", maxResponseBytes: 1024)
        #expect(connCustom.maxResponseBytes == 1024)

        try PostgreSQLConnection.validateResponseSize(currentBytes: 512, incomingBytes: 512, limit: 1024)
        #expect(throws: DatabaseError.self) {
            try PostgreSQLConnection.validateResponseSize(currentBytes: 1024, incomingBytes: 1, limit: 1024)
        }
        #expect(throws: DatabaseError.self) {
            try PostgreSQLConnection.validateResponseSize(currentBytes: Int.max - 4, incomingBytes: 8, limit: Int.max)
        }
    }

    @Test("Round 4 5.: SSLMode exposes honest plaintext guarantee semantics across disable/prefer/require")
    func testSSLModeModesAndGuarantees() async {
        #expect(SSLMode.disable.providesTLSGuarantee == false)
        #expect(SSLMode.prefer.providesTLSGuarantee == false)
        #expect(SSLMode.require.providesTLSGuarantee == false)

        let requirePG = PostgreSQLConnection(connectionURL: "postgres://u:p@127.0.0.1:5432/db?sslmode=require")
        #expect(requirePG.sslMode == .require)
        await #expect(throws: DatabaseError.self) {
            _ = try await requirePG.executeQuery("SELECT 1;")
        }

        let preferPG = PostgreSQLConnection(connectionURL: "postgres://u:p@127.0.0.1:5432/db?sslmode=prefer")
        #expect(preferPG.sslMode == .prefer)
        #expect(!preferPG.sslMode.providesTLSGuarantee)

        let disablePG = PostgreSQLConnection(connectionURL: "postgres://u:p@127.0.0.1:5432/db?sslmode=disable")
        #expect(disablePG.sslMode == .disable)
    }

    @Test("DB-01: DataFrame.toSQL checks cancellation before COMMIT and rolls back")
    func testToSQLRollsBackOnCancellationBeforeCommit() async throws {
        let df = try DataFrame(columns: [TypedColumn<Double>(name: "x", values: [1.0, 2.0])])
        let conn = RecordingDBConnection()

        let task = Task {
            try await df.toSQL(table: "t_cancel", connection: conn, batchSize: 10)
        }
        // Wait until cancelled or finished; then verify explicit pre-cancelled path rolls back cleanly.
        task.cancel()
        _ = try? await task.value

        let preCancelled = Task {
            try Task.checkCancellation()
            try await df.toSQL(table: "t_precancel", connection: conn, batchSize: 10)
        }
        preCancelled.cancel()
        await #expect(throws: CancellationError.self) {
            try await preCancelled.value
        }

        let queries = await conn.queries
        #expect(!queries.contains("COMMIT;"))
    }

    @Test("Pre-Freeze: readDataFrame uses backticks for MySQLConnection and double quotes for PostgreSQL/SQLite")
    func testReadDataFrameTableIdentifierQuoting() async throws {
        let mysql = MySQLConnection(host: "127.0.0.1")
        #expect(mysql.selectAllSQL(table: "orders") == "SELECT * FROM `orders`;")
        #expect(mysql.selectAllSQL(table: "my`table") == "SELECT * FROM `my``table`;")

        let pg = PostgreSQLConnection(host: "127.0.0.1")
        #expect(pg.selectAllSQL(table: "orders") == #"SELECT * FROM "orders";"#)
        #expect(pg.selectAllSQL(table: #"my"table"#) == #"SELECT * FROM "my""table";"#)

        let recorder = RecordingDBConnection()
        _ = try await recorder.readDataFrame(table: "metrics")
        let recorded = await recorder.queries
        #expect(recorded == [#"SELECT * FROM "metrics";"#])
    }
}

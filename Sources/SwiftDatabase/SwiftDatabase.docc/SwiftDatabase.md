# ``SwiftDatabase``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Relational Database Connectors to DataFrames.

## Overview

`SwiftDatabase` connects directly to relational SQL engines, decoding query results column by column into SwiftDataFrames.

### Key Capabilities

- **Supported Drivers**: Full native pure-Swift implementations for SQLite (`SQLiteConnection`), PostgreSQL v3.0 wire protocol with SCRAM-SHA-256 / MD5 authentication (`PostgreSQLConnection`), and MySQL Client/Server Protocol 4.1+ (`MySQLConnection`). Native TLS is not implemented for either: `sslMode: .require` throws rather than connecting in plain text.
- **Direct Querying**: Ingest SQL queries directly into strongly-typed `DataFrame` instances with zero intermediate CSV conversion.
- **Memory Efficiency**: Columnar stream parsing with 1024-row chunk buffering to eliminate allocation bottlenecks.
- **Connectivity Verification**: Built-in async `ping()` verification across all database driver types.

### Platform Support, Authentication & TLS Note (`A-012`)

- **SQLite (`SQLiteConnection`)**: Runs locally on macOS 26, iOS 26, iPadOS 26, and visionOS 26 (visionOS builds in CI CPU-only and has **not been tested on a physical Vision Pro device**).
- **PostgreSQL & MySQL TLS (`A-012`)**: Native TLS is not yet implemented for `PostgreSQLConnection` or `MySQLConnection`; `sslMode: .require` fails closed by throwing rather than falling back to plaintext. Use `.disable` only over trusted networks or an SSH tunnel.
- **MySQL Authentication (`MySQLConnection`)**: Currently supports `mysql_native_password` and does **not** yet implement `caching_sha2_password` (the default authentication plugin in MySQL 8.0+). Configure accounts connecting through `MySQLConnection` with `mysql_native_password` (and route traffic over a trusted network or SSH tunnel while native TLS is unimplemented).

### Example Usage

```swift
import SwiftDatabase
import SwiftDataFrame

// SQLite (in-memory or file-backed)
let sqlite = SQLiteConnection(databasePath: "/path/sales.db")
let df = try await DataFrame.fromSQL("SELECT id, amount, customer FROM orders WHERE amount > 100", connection: sqlite)

// PostgreSQL or MySQL via native wire protocol actors.
// Native TLS (`.require`) is not implemented yet; use a trusted network path such as an SSH tunnel.
let pg = PostgreSQLConnection(host: "127.0.0.1", user: "analyst", database: "analytics", sslMode: .disable)
let isAlive = await pg.ping()
```

## Topics

### Guides & Tutorials
- <doc:DatabaseConnectors>
- <doc:HighThroughputIngestion>
- <doc:TypeSystem>
- <doc:SecurityAndPerformance>

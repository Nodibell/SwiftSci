import Foundation
import SwiftDataFrame

/// Internal JSON persistence and version-validation helpers for `SwiftForecast` models.
internal enum ForecastPersistence {
    static let currentFormatVersion = 1

    static func save<State: Encodable>(_ state: State, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    static func load<State: Decodable>(_ type: State.Type, from url: URL) throws -> State {
        let data = try SecurityScopedFileAccess.readData(from: url)
        return try JSONDecoder().decode(State.self, from: data)
    }

    static func validateFormatVersion(_ version: Int, modelName: String) throws {
        guard version == currentFormatVersion else {
            throw ForecastError.unsupportedFormat(
                "\(modelName) persisted state format version \(version) is unsupported (expected \(currentFormatVersion))."
            )
        }
    }
}

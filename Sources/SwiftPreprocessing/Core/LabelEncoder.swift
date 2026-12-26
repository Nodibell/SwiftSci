import Foundation

/// Encodes categorical values into integer labels [0, C-1].
public struct LabelEncoder: Sendable {
    /// The classes.
    public private(set) var classes: [String] = []
    
    /// Creates a new instance.
    public init() {}
    
    /// Fits the LabelEncoder on the input categories.
    /// - Parameters:
    ///   - categories: Discrete category levels or categorical column names.
    public mutating func fit(_ categories: [String]) {
        let uniqueSorted = Array(Set(categories)).sorted()
        self.classes = uniqueSorted
    }
    
    /// Transforms category strings into integer labels.
    /// - Parameters:
    ///   - categories: Discrete category levels or categorical column names.
    /// - Throws: `PreprocessingError` or `SwiftMLError` if columns are missing, types are invalid, or arrays are empty.
    /// - Returns: Array of computed integer labels or indices.
    public func transform(_ categories: [String]) throws -> [Int] {
        guard !classes.isEmpty else {
            throw PreprocessingError.fitNotCalled
        }
        
        var labels = [Int]()
        labels.reserveCapacity(categories.count)
        
        // Use a dictionary for fast lookup of classes
        let lookup = Dictionary(uniqueKeysWithValues: classes.enumerated().map { ($0.element, $0.offset) })
        
        for category in categories {
            guard let idx = lookup[category] else {
                throw PreprocessingError.unknownCategory(category)
            }
            labels.append(idx)
        }
        
        return labels
    }
    
    /// Reverses the transform mapping back to the original string labels.
    /// - Parameters:
    ///   - labels: Array of discrete class labels.
    /// - Throws: `PreprocessingError` or `SwiftMLError` if columns are missing, types are invalid, or arrays are empty.
    /// - Returns: Array of feature names, column identifiers, or tokens.
    public func inverseTransform(_ labels: [Int]) throws -> [String] {
        guard !classes.isEmpty else {
            throw PreprocessingError.fitNotCalled
        }
        
        var categories = [String]()
        categories.reserveCapacity(labels.count)
        
        for label in labels {
            guard label >= 0 && label < classes.count else {
                throw PreprocessingError.unknownCategory(String(label))
            }
            categories.append(classes[label])
        }
        
        return categories
    }

    /// Reverses the transform mapping back to the original string label for a single class index.
    /// - Parameter label: Integer class label.
    /// - Returns: Reconstructed string category name.
    public func inverseTransform(_ label: Int) -> String {
        guard label >= 0 && label < classes.count else { return "" }
        return classes[label]
    }

    /// Reverses the transform mapping back to the original string label for a floating-point class index.
    /// - Parameter label: Double class label representation.
    /// - Returns: Reconstructed string category name.
    public func inverseTransform(_ label: Double) -> String {
        inverseTransform(Int(label))
    }
    
    /// Fits to categories, then transforms it.
    /// - Parameters:
    ///   - categories: Discrete category levels or categorical column names.
    /// - Throws: `PreprocessingError` or `SwiftMLError` if columns are missing, types are invalid, or arrays are empty.
    /// - Returns: Array of computed integer labels or indices.
    public mutating func fitTransform(_ categories: [String]) throws -> [Int] {
        fit(categories)
        return try transform(categories)
    }
}

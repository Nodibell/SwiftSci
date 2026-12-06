import Foundation
@_exported import SwiftDataFrame
@_exported import SwiftStats

/// Exporters that generate interactive Plotly HTML chart documents (Plotly.js is loaded from `cdn.plot.ly`).
public enum ChartExporter {
    
    /// Generates HTML file with an interactive Correlation Heatmap.
    /// - Parameters:
    ///   - df: Input DataFrame instance.
    ///   - title: Descriptive title for the generated visualization.
    /// - Throws: `StatsError.insufficientData` when a column pair has fewer than 2 finite paired observations,
    ///   `StatsError.divisionByZero` for constant columns, or `SwiftMLError` if tabular columns cannot be extracted or formatted.
    /// - Returns: A complete HTML document with the chart data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotCorrelationHeatmap(df: DataFrame, title: String = "Correlation Heatmap") throws -> String {
        let numericCols = df.columns.compactMap { $0 as? TypedColumn<Double> }
        let names = numericCols.map { $0.name }
        guard !names.isEmpty else { return "<div>No numeric columns found.</div>" }
        
        var matrix = [[Double]]()
        for c1 in numericCols {
            var row = [Double]()
            for c2 in numericCols {
                var v1: [Double] = []
                var v2: [Double] = []
                for (a, b) in zip(c1.values, c2.values) {
                    if let a, let b, a.isFinite, b.isFinite {
                        v1.append(a)
                        v2.append(b)
                    }
                }
                guard v1.count >= 2 else {
                    throw StatsError.insufficientData(minimum: 2, got: v1.count)
                }
                let corr = try Stats.pearsonCorrelation(v1, v2)
                row.append(corr)
            }
            matrix.append(row)
        }
        
        let zJSON = "[" + matrix.map { "[" + $0.map { String(format: "%.3f", $0) }.joined(separator: ",") + "]" }.joined(separator: ",") + "]"
        let xJSON = jsonStrings(names)
        let yJSON = xJSON
        let safeTitle = escapeHTML(title)
        let titleJSON = jsonString(title)
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:600px;"></div>
          <script>
            var data = [{
              z: \(zJSON),
              x: \(xJSON),
              y: \(yJSON),
              type: 'heatmap',
              colorscale: 'Viridis'
            }];
            var layout = { title: \(titleJSON) };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }
    
    /// Generates HTML file with an interactive ROC Curve.
    ///
    /// ## Security & Sanitization
    /// All titles and user strings are properly escaped via HTML entities and `JSONEncoder` serialization,
    /// preventing Cross-Site Scripting (XSS) and JavaScript syntax breakages.
    /// - Parameters:
    ///   - yTrue: Ground-truth labels: `1` is the positive class and every other value is negative.
    ///   - yScores: Array of positive-class probability estimates or decision margins.
    ///   - title: Descriptive title for the generated visualization.
    /// - Returns: A complete HTML document with the chart data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotROCCurve(yTrue: [Int], yScores: [Double], title: String = "ROC Curve") -> String {
        var fpr: [Double] = [0.0, 1.0]
        var tpr: [Double] = [0.0, 1.0]
        var auc = 0.5

        if !yTrue.isEmpty && yTrue.count == yScores.count {
            let paired = zip(yScores, yTrue).sorted { $0.0 > $1.0 }
            let totalPositives = Double(yTrue.filter { $0 == 1 }.count)
            let totalNegatives = Double(yTrue.count) - totalPositives

            if totalPositives > 0 && totalNegatives > 0 {
                var computedFPR: [Double] = [0.0]
                var computedTPR: [Double] = [0.0]
                var tp = 0.0
                var fp = 0.0

                var idx = 0
                while idx < paired.count {
                    let thresholdScore = paired[idx].0
                    while idx < paired.count && paired[idx].0 == thresholdScore {
                        if paired[idx].1 == 1 {
                            tp += 1.0
                        } else {
                            fp += 1.0
                        }
                        idx += 1
                    }
                    computedTPR.append(tp / totalPositives)
                    computedFPR.append(fp / totalNegatives)
                }

                // Trapezoidal rule for AUC
                var computedAUC = 0.0
                for i in 1..<computedFPR.count {
                    let dx = computedFPR[i] - computedFPR[i - 1]
                    let avgY = (computedTPR[i] + computedTPR[i - 1]) / 2.0
                    computedAUC += dx * avgY
                }

                fpr = computedFPR
                tpr = computedTPR
                auc = computedAUC
            }
        }

        let displayTitle = String(format: "%@ (AUC = %.4f)", title, auc)
        let safeDisplayTitle = escapeHTML(displayTitle)
        let displayTitleJSON = jsonString(displayTitle)
        let xJSON = "[" + fpr.map { String($0) }.joined(separator: ",") + "]"
        let yJSON = "[" + tpr.map { String($0) }.joined(separator: ",") + "]"
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeDisplayTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:500px;"></div>
          <script>
            var data = [{
              x: \(xJSON),
              y: \(yJSON),
              mode: 'lines+markers',
              name: 'Model ROC',
              line: {color: '#1f77b4', width: 3}
            }, {
              x: [0, 1],
              y: [0, 1],
              mode: 'lines',
              name: 'Random Chance',
              line: {dash: 'dash', color: '#7f7f7f'}
            }];
            var layout = { title: \(displayTitleJSON), xaxis: {title: 'False Positive Rate'}, yaxis: {title: 'True Positive Rate'} };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }
    
    /// Generates HTML file with Feature Importances horizontal bar chart.
    ///
    /// ## Security & Sanitization
    /// Feature names and chart titles are safely encoded via `JSONEncoder` and HTML entity escaping.
    /// - Parameters:
    ///   - featureNames: Ordered list of feature column names.
    ///   - importances: Array of empirical feature importance scores.
    ///   - title: Descriptive title for the generated visualization.
    /// - Returns: A complete HTML document with the chart data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotFeatureImportances(featureNames: [String], importances: [Double], title: String = "Feature Importances") -> String {
        let xJSON = "[" + importances.map { String(format: "%.4f", $0) }.joined(separator: ",") + "]"
        let yJSON = jsonStrings(featureNames)
        let safeTitle = escapeHTML(title)
        let titleJSON = jsonString(title)
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:500px;"></div>
          <script>
            var data = [{
              type: 'bar',
              x: \(xJSON),
              y: \(yJSON),
              orientation: 'h',
              marker: {color: '#2ca02c'}
            }];
            var layout = { title: \(titleJSON), xaxis: {title: 'Importance Score'} };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }
    
    /// Generates HTML file with Confusion Matrix heatmap.
    ///
    /// ## Security & Sanitization
    /// Labels and chart titles are safely encoded via `JSONEncoder` and HTML entity escaping.
    /// - Parameters:
    ///   - matrix: 2D numerical matrix of values.
    ///   - labels: Array of discrete class labels.
    ///   - title: Descriptive title for the generated visualization.
    /// - Returns: A complete HTML document with the chart data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotConfusionMatrix(matrix: [[Int]], labels: [String], title: String = "Confusion Matrix") -> String {
        let zJSON = "[" + matrix.map { "[" + $0.map { String($0) }.joined(separator: ",") + "]" }.joined(separator: ",") + "]"
        let labelsJSON = jsonStrings(labels)
        let safeTitle = escapeHTML(title)
        let titleJSON = jsonString(title)
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:500px;"></div>
          <script>
            var data = [{
              z: \(zJSON),
              x: \(labelsJSON),
              y: \(labelsJSON),
              type: 'heatmap',
              colorscale: 'Blues'
            }];
            var layout = { title: \(titleJSON), xaxis: {title: 'Predicted'}, yaxis: {title: 'Actual'} };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }

    /// Generates HTML file with an interactive Class Distribution bar chart.
    ///
    /// ## Security & Sanitization
    /// Class names, values, and titles are safely escaped and JSON-encoded.
    /// - Parameters:
    ///   - counts: Dictionary mapping class labels to their respective frequency counts.
    ///   - title: Descriptive title for the generated visualization.
    /// - Returns: A complete HTML document with the chart data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotClassDistribution(counts: [String: Int], title: String = "Class Distribution") -> String {
        let sorted = counts.sorted { $0.key < $1.key }
        let labels = sorted.map { $0.key }
        let values = sorted.map { $0.value }
        let total = max(1, values.reduce(0, +))
        let percentages = values.map { String(format: "%.1f%%", Double($0) / Double(total) * 100.0) }
        
        let xJSON = jsonStrings(labels)
        let yJSON = "[" + values.map { String($0) }.joined(separator: ",") + "]"
        let textJSON = jsonStrings(percentages)
        let safeTitle = escapeHTML(title)
        let titleJSON = jsonString(title)
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:500px;"></div>
          <script>
            var data = [{
              x: \(xJSON),
              y: \(yJSON),
              text: \(textJSON),
              textposition: 'auto',
              type: 'bar',
              marker: {
                color: '#4a90e2',
                line: { color: '#205493', width: 1.5 }
              }
            }];
            var layout = {
              title: \(titleJSON),
              xaxis: { title: 'Class' },
              yaxis: { title: 'Sample Count' }
            };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }

    /// Generates HTML file with an interactive Class Distribution bar chart from a DataFrame column.
    public static func plotClassDistribution(df: DataFrame, targetColumn: String, title: String = "Class Distribution") -> String {
        guard let col = df[targetColumn] else {
            return "<div>Column \(escapeHTML(targetColumn)) not found.</div>"
        }
        let strings = col.toStrings()
        var counts: [String: Int] = [:]
        for s in strings {
            counts[s, default: 0] += 1
        }
        return plotClassDistribution(counts: counts, title: title)
    }

    /// Generates HTML file with interactive Box Plots for numerical columns.
    ///
    /// - Parameters:
    ///   - series: Dictionary mapping column/group names to arrays of numerical values.
    ///   - title: Descriptive title for the generated visualization.
    /// - Returns: A complete HTML document with the box plot data inlined; it loads Plotly.js from `cdn.plot.ly`, so viewing it needs network access.
    public static func plotBoxPlot(series: [String: [Double]], title: String = "Box Plot Distribution") -> String {
        let sortedKeys = series.keys.sorted()
        var tracesJSON: [String] = []
        
        for name in sortedKeys {
            guard let vals = series[name], !vals.isEmpty else { continue }
            let yJSON = "[" + vals.map { String(format: "%.4f", $0) }.joined(separator: ",") + "]"
            let nameJSON = jsonString(name)
            tracesJSON.append("""
            {
              y: \(yJSON),
              type: 'box',
              name: \(nameJSON),
              boxpoints: 'outliers'
            }
            """)
        }
        
        let allTraces = "[" + tracesJSON.joined(separator: ",\n") + "]"
        let safeTitle = escapeHTML(title)
        let titleJSON = jsonString(title)
        
        return """
        <!DOCTYPE html>
        <html>
        <head>
          <title>\(safeTitle)</title>
          <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
        </head>
        <body>
          <div id="chart" style="width:100%;height:550px;"></div>
          <script>
            var data = \(allTraces);
            var layout = {
              title: \(titleJSON),
              yaxis: { title: 'Value' }
            };
            Plotly.newPlot('chart', data, layout);
          </script>
        </body>
        </html>
        """
    }

    /// Generates HTML file with interactive Box Plots for selected numerical columns in a DataFrame.
    public static func plotBoxPlot(df: DataFrame, columns: [String]? = nil, title: String = "Box Plot Distribution") -> String {
        let colNames = columns ?? df.columnNames.filter { colName in
            df[colName]?.dtype.isNumeric == true
        }
        var series: [String: [Double]] = [:]
        for name in colNames {
            if let col = df[name], let doubles = col.toDoubles(), !doubles.isEmpty {
                series[name] = doubles
            }
        }
        return plotBoxPlot(series: series, title: title)
    }

    // MARK: - Sanitization Helpers

    private static func escapeHTML(_ string: String) -> String {
        string
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#39;")
    }

    private static func jsonString(_ string: String) -> String {
        guard let data = try? JSONEncoder().encode(string),
              let str = String(data: data, encoding: .utf8) else {
            return "\"\(string)\""
        }
        return str
    }

    private static func jsonStrings(_ strings: [String]) -> String {
        guard let data = try? JSONEncoder().encode(strings),
              let str = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return str
    }
}

// MARK: - DataFrame Visualization Extensions

extension DataFrame {
    /// Generates interactive HTML Class Distribution bar chart for the specified categorical/label column.
    public func plotClassDistribution(targetColumn: String, title: String = "Class Distribution") -> String {
        ChartExporter.plotClassDistribution(df: self, targetColumn: targetColumn, title: title)
    }
    
    /// Generates interactive HTML Box Plot for numeric columns.
    public func plotBoxPlot(columns: [String]? = nil, title: String = "Box Plot Distribution") -> String {
        ChartExporter.plotBoxPlot(df: self, columns: columns, title: title)
    }
}

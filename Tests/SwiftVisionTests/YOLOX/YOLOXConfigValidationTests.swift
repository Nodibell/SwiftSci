#if canImport(MLX)
import Foundation
import Testing
@testable import SwiftVision

@Suite("YOLOX Training Configuration Validation (YOLOX-02)")
struct YOLOXConfigValidationTests {

    @Test("Default configuration validates cleanly")
    func defaultConfigValid() throws {
        let config = YOLOXTrainingConfiguration()
        try config.validate()
        let nano = YOLOXTrainingConfiguration(size: .nano)
        try nano.validate()
    }

    @Test("Invalid numeric hyperparameters throw VisionError.invalidInput")
    func invalidNumericParamsRejected() throws {
        var cases: [(String, (inout YOLOXTrainingConfiguration) -> Void)] = [
            ("lr=0", { $0.learningRatePerImage = 0 }),
            ("lr=nan", { $0.learningRatePerImage = .nan }),
            ("minLrRatio>1", { $0.minimumLearningRateRatio = 1.5 }),
            ("minLrRatio<0", { $0.minimumLearningRateRatio = -0.1 }),
            ("momentum=1", { $0.momentum = 1.0 }),
            ("momentum=-0.1", { $0.momentum = -0.1 }),
            ("weightDecay<0", { $0.weightDecay = -1e-4 }),
            ("weightDecay=inf", { $0.weightDecay = .infinity }),
            ("emaDecay=1", { $0.emaDecay = 1.0 }),
            ("emaDecay=nan", { $0.emaDecay = .nan }),
            ("mosaicProb>1", { $0.mosaicProbability = 1.1 }),
            ("mixupProb=nan", { $0.mixupProbability = .nan }),
            ("hsvProb<0", { $0.hsvProbability = -0.01 }),
            ("flipProb=inf", { $0.flipProbability = .infinity }),
            ("degrees<0", { $0.degrees = -1.0 }),
            ("translate=nan", { $0.translate = .nan }),
            ("shear=-0.5", { $0.shear = -0.5 }),
            ("mosaicScale<=0", { $0.mosaicScale = 0.0...1.5 }),
            ("mixupScale<=0", { $0.mixupScale = -0.2...1.0 }),
            ("inputSize%32", { $0.inputSize = 300 }),
            ("epochs=0", { $0.epochs = 0 }),
            ("batchSize=0", { $0.batchSize = 0 }),
        ]

        for (label, mutate) in cases {
            var config = YOLOXTrainingConfiguration()
            mutate(&config)
            #expect(throws: VisionError.self, "Expected \(label) to throw VisionError") {
                try config.validate()
            }
        }
    }

    @Test("YOLOXTrainer.init rejects mutated invalid configuration")
    func trainerInitRejectsInvalidConfig() {
        var config = YOLOXTrainingConfiguration()
        config.mosaicProbability = 1.5
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        #expect(throws: VisionError.self) {
            try YOLOXTrainer(model: model, classNames: ["a", "b"], configuration: config)
        }
    }
}
#endif // canImport(MLX)

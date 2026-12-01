# Computer Vision & Image Datasets

Load image datasets, perform image augmentation, and train U-Net neural network architectures for image segmentation.

## Overview

Native computer vision tools with batch loading and U-Net metrics.

### 1. Loading Image Datasets

```swift
import SwiftVision

// Folder layout: <root>/<class>/<image>
let imageDir = URL(fileURLWithPath: "flowers/")
let dataset = try ImageDataset.loadFolder(at: imageDir, targetSize: CGSize(width: 224, height: 224))
print("Loaded \(dataset.images.count) images across \(dataset.classes.count) classes: \(dataset.classes)")
```

### 2. U-Net Segmentation Metrics

```swift
// Binary masks (1 = foreground) from a U-Net prediction and its ground truth
let pred: [[Double]] = [[0, 1, 1], [0, 1, 0]]
let target: [[Double]] = [[0, 1, 1], [1, 1, 0]]

let dice = VisionMetrics.diceCoefficient(predicted: pred, groundTruth: target)   // 0.857
let iou = VisionMetrics.iouScore(predicted: pred, groundTruth: target)           // 0.75
print("Dice Coefficient: \(dice), IoU: \(iou)")
```

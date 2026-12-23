# YOLOXCameraDemo

An iOS 26 iPhone & iPad SwiftUI demo app showcasing on-device YOLOX object detection, resumable fine-tuning with live training charts, and Core ML deployment using **SwiftSci** (`SwiftVision` + `SwiftVisualization`).

> **License Note**: This example imports only MIT/Apache-2.0 modules (`SwiftVision` and `SwiftVisualization`). It does **not** import `SwiftYOLO` (AGPL-3.0).

## Features

1. **Detect Tab (`DetectionView.swift` & `CameraCaptureService.swift`)**
   - Live `AVCaptureSession` camera feed (`kCVPixelFormatType_32BGRA`, `alwaysDiscardsLateVideoFrames = true`) passed directly to `YOLOXDetector.detect(pixelBuffer:orientation: .right)` with zero disk I/O.
   - Crisp bounding-box, class-label, and confidence overlay (`Canvas`), live FPS / inference latency (`ms`) / `ProcessInfo.thermalState` HUD, and confidence threshold slider.
   - Security-scoped `.fileImporter` to load saved `.safetensors` detector checkpoints via `YOLOXDetector.load(from:)`.
   - Built-in **Synthetic Frame** mode so iOS Simulator users (or devices without camera access) can test detection overlays end-to-end.

2. **Fine-Tune Tab (`FineTuningView.swift`)**
   - Generates a deterministic multi-class synthetic detection dataset (`circle`, `square`, `triangle`) in the app's cache directory—no external dataset downloads required.
   - Trains `YOLOXModel` (`size: .nano`) on-device via `YOLOXTrainer` with `checkpointDirectory` in `Documents/YOLOXCheckpoints`.
   - Supports **Start**, **Stop** (`requestStop()`), and **Resume** (`resumeFrom: last.training.safetensors`).
   - Renders a live `SwiftSciChartView` (`.line`) of training loss over iterations and lets you promote `trainer.detector(best: true)` directly to the **Detect** tab.

3. **Export Tab (`ExportView.swift`)**
   - **Save Detector (`.safetensors`)** via `YOLOXDetector.save(to:)` (`Persistable`) + SwiftUI `.fileExporter`.
   - **Export Core ML `.mlpackage`** via `YOLOXDetector.writeMLPackage(to:input: .image)`.
   - **Compile On-Device `.mlmodelc`** via `YOLOXDetector.exportCompiledCoreML(to:input: .image)` with output bundle size readouts.

## Generate & Run

1. Install [XcodeGen](https://github.com/yonaskolb/XcodeGen) if needed (`brew install xcodegen`).
2. Generate the Xcode project:

   ```bash
   cd Examples/YOLOXCameraDemo
   xcodegen generate
   open YOLOXCameraDemo.xcodeproj
   ```

3. In Xcode, select the **YOLOXCameraDemo** target, choose your **Team** under *Signing & Capabilities*, and run on an **iPhone 15 Pro or newer** (iOS 26+) or **iOS Simulator**.

> **Note on iOS Simulator**: Apple's MLX Metal backend cannot initialize on the iOS Simulator, so Simulator runs use a synthetic detection/training preview mode for UI verification. Run on a physical iPhone 15 Pro+ for live MLX Metal inference, fine-tuning, and Core ML export.

## CLI Build Verification

```bash
cd Examples/YOLOXCameraDemo
xcodegen generate
xcodebuild -project YOLOXCameraDemo.xcodeproj -scheme YOLOXCameraDemo \
  -destination 'generic/platform=iOS' -derivedDataPath /tmp/YOLOXCameraDemoDD \
  CODE_SIGNING_ALLOWED=NO build
```
